import logging
import os
from pathlib import Path
from typing import Optional, TypedDict
from urllib.parse import unquote

import libviewer as lv
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from async_lru import alru_cache
from datasets import Features, Value
from datasets.table import CastError, cast_table_to_schema

from libcommon.constants import CONFIG_PARQUET_METADATA_KIND
from libcommon.parquet_compression import raise_if_brotli_compressed
from libcommon.prometheus import StepProfiler
from libcommon.simple_cache import get_previous_step_or_raise
from libcommon.storage import StrPath

# For partial Parquet export we have paths like "en/partial-train/0000.parquet".
# "-" is not allowed is split names so we use it in the prefix to avoid collisions.
# We also use this prefix for the DuckDB index file name
PARTIAL_PREFIX = "partial-"

# For paths like "en/train-part0/0000.parquet", "en/train-part1/0000.parquet" up to "en/train-part9/9999.parquet".
# Note that "-" is forbidden for split names so it doesn't create directory names collisions.
PART_SUFFIX = "-part{}"


class EmptyParquetMetadataError(Exception):
    pass


class ParquetResponseFormatError(Exception):
    pass


class FileSystemError(Exception):
    pass


class TooBigRows(Exception):
    pass


def too_big_rows(reason: str) -> TooBigRows:
    return TooBigRows(
        f"{reason}\n\n"
        f"Make sure that\n\n"
        "1. the Parquet files contain a page index to enable random access without loading entire row groups"
        "2. otherwise use smaller row-group sizes when serializing the Parquet files\n"
    )


class SchemaMismatchError(Exception):
    pass


# a parquet file is corrupt, or uses a feature that the reader does not support
UnreadableParquetError = lv.UnreadableParquetError


class ParquetFileMetadataItem(TypedDict):
    dataset: str
    config: str
    split: str
    url: str
    filename: str
    size: int
    num_rows: int
    parquet_metadata_subpath: str


def get_split_parquet_files(
    parquet_files: list[ParquetFileMetadataItem], config: str, split: str
) -> list[ParquetFileMetadataItem]:
    """The parquet files of one split, sorted by filename. Raises EmptyParquetMetadataError if the split has none."""
    split_parquet_files = sorted(
        (f for f in parquet_files if f["config"] == config and f["split"] == split), key=lambda f: f["filename"]
    )
    if not split_parquet_files:
        raise EmptyParquetMetadataError("No parquet files found.")
    return split_parquet_files


def parquet_export_is_partial(parquet_file_url: str) -> bool:
    """
    Check if the Parquet export is the full dataset or if it's partial.
    The check is based on the split directory name from the URL.
    If it starts with "partial-" then it is a partially exported split.

    Args:
        parquet_file_url (`str`): URL of a Parquet file from the Parquet export
            It must be placed in a directory name after the split,
            e.g. "train" or "partial-train" for a partial split export.

            You can also pass the URL of any file in the directory since
            this function only checks the name of the parent directory.
            For example, it also works for DuckDB index files in the same
            directory as the Parquet files.

    Returns:
        `bool`: True is the Parquet export is partial,
            or False if it's the full dataset.
    """
    split_directory_name_for_parquet_export = extract_split_directory_from_parquet_url(parquet_file_url)
    return split_directory_name_for_parquet_export.startswith(PARTIAL_PREFIX)


def extract_split_directory_from_parquet_url(parquet_url: str) -> str:
    """
    Extracts the split name from a parquet file URL
    stored in the `refs/convert/parquet` branch of a
    dataset repository on the Hub

    Args:
        parquet_url (`str`): The URL to extract the split name from.

    Returns:
        `str`: The extracted split name.
    """
    split_name = parquet_url.rsplit("/", 2)[1]
    return split_name


def get_num_parquet_files_to_process(
    parquet_files: list[ParquetFileMetadataItem],
    parquet_metadata_directory: StrPath,
    max_size_bytes: int,
) -> tuple[int, int, int]:
    """
    For splits bigger than `max_size_bytes` computes the number of parquet files for future processing steps
    (for example, duckdb index, statistics), as well as number of bytes and number of rows in these files.
    Ensures that there is at least 1 parquet file to index.

    Returns:
        tuple of number of files, number of bytes and number of rows to process

    Raises:
        [~`libcommon.exceptions.ParquetBrotliCompressionNotSupportedError`]:
            If one of the files to process uses the BROTLI compression codec.
    """
    num_parquet_files_to_process, num_bytes, num_rows = 0, 0, 0
    for parquet_file_id, parquet_file in enumerate(parquet_files):
        parquet_metadata_path = os.path.join(parquet_metadata_directory, parquet_file["parquet_metadata_subpath"])
        parquet_metadata = pq.read_metadata(parquet_metadata_path)
        raise_if_brotli_compressed(parquet_metadata)
        num_parquet_files_to_process += 1
        num_rows += parquet_metadata.num_rows
        for row_group_id in range(parquet_metadata.num_row_groups):
            num_bytes += parquet_metadata.row_group(row_group_id).total_byte_size
        if num_bytes > max_size_bytes:
            break
    return num_parquet_files_to_process, num_bytes, num_rows


def is_list_pa_type(arrow_schema: pa.Schema, feature_name: str) -> bool:
    # Check if (Sequence) feature is internally a List, because it can also be Struct in datasets<4, see
    # https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Features
    feature_arrow_type = arrow_schema.field(feature_name).type
    is_list: bool = pa.types.is_list(feature_arrow_type) or pa.types.is_large_list(feature_arrow_type)
    return is_list


def _uuid_to_storage_type(arrow_type: pa.DataType) -> pa.DataType:
    if isinstance(arrow_type, pa.UuidType):
        return arrow_type.storage_type
    if pa.types.is_struct(arrow_type):
        return pa.struct([field.with_type(_uuid_to_storage_type(field.type)) for field in arrow_type])
    if pa.types.is_list(arrow_type):
        return pa.list_(arrow_type.value_field.with_type(_uuid_to_storage_type(arrow_type.value_type)))
    if pa.types.is_large_list(arrow_type):
        return pa.large_list(arrow_type.value_field.with_type(_uuid_to_storage_type(arrow_type.value_type)))
    if pa.types.is_fixed_size_list(arrow_type):
        return pa.list_(
            arrow_type.value_field.with_type(_uuid_to_storage_type(arrow_type.value_type)), arrow_type.list_size
        )
    return arrow_type


def features_from_arrow_schema(arrow_schema: pa.Schema) -> Features:
    # datasets has no feature for the arrow.uuid extension type, that pyarrow>=26 reads from the UUID logical type
    return Features.from_arrow_schema(
        pa.schema(
            [field.with_type(_uuid_to_storage_type(field.type)) for field in arrow_schema],
            metadata=arrow_schema.metadata,
        )
    )


def truncate_binary_columns(table: pa.Table, max_binary_length: int, features: Features) -> tuple[pa.Table, list[str]]:
    # truncate binary columns in the Arrow table to the specified maximum length
    # return a new Arrow table and the list of truncated columns
    if max_binary_length < 0:
        return table, []

    columns: dict[str, pa.Array] = {}
    truncated_column_names: list[str] = []
    for field_idx, field in enumerate(table.schema):  # noqa: F402
        if features[field.name] == Value("binary") and table[field_idx].nbytes > max_binary_length:
            truncated_array = pc.binary_slice(table[field_idx], 0, max_binary_length // len(table))
            columns[field.name] = truncated_array
            truncated_column_names.append(field.name)
        else:
            columns[field.name] = table[field_idx]

    return pa.table(columns), truncated_column_names


class RowsIndex:
    def __init__(
        self,
        dataset: str,
        config: str,
        split: str,
        parquet_metadata_directory: StrPath,
        max_scan_size: Optional[int] = None,
        hf_token: Optional[str] = None,
        hf_endpoint: Optional[str] = None,
        data_store: Optional[str] = None,
    ):
        self.dataset = dataset
        self.config = config
        self.split = split
        self.max_scan_size = max_scan_size
        self.parquet_metadata_directory = Path(parquet_metadata_directory)

        self._init_dataset_info()
        self._init_viewer_index(hf_token=hf_token, hf_endpoint=hf_endpoint, data_store=data_store)

    def _init_dataset_info(self) -> None:
        # get the list of parquet files and features
        with StepProfiler(method="rows_index._get_dataset_metadata", step="all"):
            response = get_previous_step_or_raise(
                kind=CONFIG_PARQUET_METADATA_KIND, dataset=self.dataset, config=self.config, split=None
            )

        # set the revision of the dataset
        self.revision = response["dataset_git_revision"]

        parquet_files = get_split_parquet_files(
            response["content"]["parquet_files_metadata"], config=self.config, split=self.split
        )
        self.parquet_files = parquet_files

        # calculate the total number of rows, required for the `first_rows` response
        self.num_rows_total = sum(f["num_rows"] for f in self.parquet_files)
        # required for `rows` endpoint's response
        self.partial = parquet_export_is_partial(self.parquet_files[0]["url"])

        # retrieve the features from the mongo response
        features = response["content"].get("features")
        if features:
            self.features = Features.from_dict(features)
        else:
            # config-parquet version<6 didn't have features
            first_metadata_file = self.parquet_metadata_directory / parquet_files[0]["parquet_metadata_subpath"]
            arrow_schema = pq.read_schema(first_metadata_file)
            self.features = features_from_arrow_schema(arrow_schema)

    def _init_viewer_index(
        self, hf_token: Optional[str], hf_endpoint: Optional[str], data_store: Optional[str]
    ) -> None:
        logging.info(f"Create libviewer.Dataset for dataset={self.dataset}, config={self.config}, split={self.split}")

        # construct the required parquet_files list for libviewer.Dataset

        files = [
            {
                "path": f["url"].split("/resolve/", 1)[1].split("/", 1)[1],
                "size": f["size"],
                "num_rows": f["num_rows"],
                "metadata_path": f["parquet_metadata_subpath"],
            }
            for f in self.parquet_files
        ]
        revision = unquote(self.parquet_files[0]["url"].split("/resolve/", 1)[1].split("/", 1)[0])

        self.viewer_index = lv.Dataset(
            name=self.dataset,
            files=files,
            revision=revision,
            hf_token=hf_token,
            hf_endpoint=hf_endpoint,
            data_store=data_store,
            metadata_store=f"file://{self.parquet_metadata_directory}",
        )

    async def scan_size(self, offset: int, length: int) -> int:
        """The number of bytes that query() decodes for these rows, from the parquet metadata, before reading them.

        Raises:
            [~`libcommon.parquet_utils.TooBigRows`]:
              if the size is above max_scan_size, as query() would.
        """
        size: int = await self.viewer_index.scan_size(offset=offset, limit=length)
        if self.max_scan_size is not None and size > self.max_scan_size:
            raise too_big_rows(
                f"Scan size limit exceeded: attempted to read {size} bytes, limit is {self.max_scan_size} bytes"
            )
        return size

    async def fit_scan(self, offset: int, length: int) -> tuple[int, int]:
        """How many rows, among `length` rows from `offset`, query() can read at once, and the size of that scan.

        The size of a scan is estimated from the parquet metadata, before reading any row: it is cheap. Some datasets
        have very long rows (e.g. full-resolution page images), and a page of their rows is over max_scan_size even
        with small row groups and a page index: then it's better to read the first rows of the page than to fail.

        Args:
            offset (`int`): The first row to read.
            length (`int`): The number of rows to read, as long as they fit.

        Raises:
            [~`libcommon.parquet_utils.TooBigRows`]:
              if one row alone is above max_scan_size: no number of rows fits.

        Returns:
            `tuple[int, int]`: The number of rows that fit, at most `length` (the first rows of the requested range),
              and the size of the scan of those rows.
        """
        max_scan_size = self.max_scan_size
        size: int = await self.viewer_index.scan_size(offset=offset, limit=length)
        if max_scan_size is None or size <= max_scan_size:
            return length, size
        # one row is the smallest scan that query() does: see if it fits at all, before searching for more rows
        one_row_size: int = await self.viewer_index.scan_size(offset=offset, limit=1)
        if one_row_size > max_scan_size:
            raise too_big_rows(
                f"Scan size limit exceeded: the rows of {self.dataset}/{self.config}/{self.split} are so long that"
                f" reading one row alone decodes {one_row_size} bytes, limit is {max_scan_size} bytes."
            )
        # the more rows are read, the more bytes are decoded: search the most rows that fit, in [1, length[
        low, high, size = 1, length, one_row_size  # low fits, high does not fit
        while low + 1 < high:
            mid = (low + high) // 2
            mid_size: int = await self.viewer_index.scan_size(offset=offset, limit=mid)
            if mid_size <= max_scan_size:
                low, size = mid, mid_size
            else:
                high = mid
        logging.info(f"Reading {low} rows of {size} bytes instead of {length} rows from {offset} of {self.dataset}.")
        return low, size

    # note that this cache size is global for the class, not per instance
    @alru_cache(maxsize=1)
    async def query(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
        """Query the parquet files

        Note that this implementation will always read at least one row group, to get the list of columns and always
        have the same schema, even if the requested rows are invalid (out of range).

        Args:
            offset (`int`): The first row to read.
            length (`int`): The number of rows to read.

        Returns:
            `pa.Table`: The requested rows.
            `list[str]`: List of truncated columns.
        """
        return await self.query_libviewer_index(offset=offset, length=length)

    async def query_libviewer_index(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
        """Query the parquet files using libviewer.

        This is the new implementation using libviewer doing row-group and page pruning.
        """
        logging.info(
            f"Query libviewer.Dataset for dataset={self.dataset}, config={self.config},"
            f" split={self.split}, offset={offset}, length={length}, with page pruning"
        )
        # IndexError is not ideal but .query() raises it for invalid offsets
        if offset < 0:
            raise IndexError("Offset must be non-negative")
        if length < 0:
            raise IndexError("Length must be non-negative")

        try:
            batches, _files_to_index = await self.viewer_index.scan(
                offset=offset, limit=length, scan_size_limit=self.max_scan_size
            )
        except lv.ScanSizeExceededError as e:
            raise too_big_rows(str(e)) from e

        if len(batches) > 0:
            try:
                parts = [
                    cast_table_to_schema(pa.Table.from_batches([batch]), self.features.arrow_schema)
                    for batch in batches
                ]
            except CastError as e:
                raise SchemaMismatchError(
                    f"The schema of the parquet files does not match the expected schema: {e}"
                ) from e
            table = pa.concat_tables(parts)
        else:
            table = pa.Table.from_batches([], schema=self.features.arrow_schema)

        # FIXME(kszucs): binary truncation is implemented but disabled for now
        # since we can't iterate on small batches in sync_scan() and truncate batches per batches yet
        return truncate_binary_columns(table, max_binary_length=-1, features=self.features)
