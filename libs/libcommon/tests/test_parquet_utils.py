# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import os
import shutil
from collections.abc import Generator
from http import HTTPStatus
from pathlib import Path
from typing import Any, Union

import libviewer as lv
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, Image, List, Value, concatenate_datasets
from datasets.table import embed_table_storage
from fsspec import AbstractFileSystem

from libcommon.exceptions import ParquetBrotliCompressionNotSupportedError
from libcommon.parquet_utils import (
    EmptyParquetMetadataError,
    ParquetFileMetadataItem,
    RowsIndex,
    SchemaMismatchError,
    TooBigRows,
    UnreadableParquetError,
    extract_split_directory_from_parquet_url,
    features_from_arrow_schema,
    get_num_parquet_files_to_process,
    get_split_parquet_files,
    parquet_export_is_partial,
)
from libcommon.resources import CacheMongoResource
from libcommon.simple_cache import upsert_response
from libcommon.storage import StrPath

REVISION_NAME = "revision"
CACHED_ASSETS_FOLDER = "cached-assets"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def cache_mongo_resource_autouse(cache_mongo_resource: CacheMongoResource) -> CacheMongoResource:
    return cache_mongo_resource


@pytest.fixture
def ds() -> Dataset:
    return Dataset.from_dict({"text": ["Hello there", "General Kenobi"]})


@pytest.fixture
def ds_empty() -> Dataset:
    return Dataset.from_dict({"text": ["Hello there", "General Kenobi"]}).select([])


@pytest.fixture
def ds_fs(ds: Dataset, tmpfs: AbstractFileSystem) -> Generator[AbstractFileSystem, None, None]:
    with tmpfs.open("default/train/0000.parquet", "wb") as f:
        ds.to_parquet(f)
    yield tmpfs


@pytest.fixture
def ds_empty_fs(ds_empty: Dataset, tmpfs: AbstractFileSystem) -> Generator[AbstractFileSystem, None, None]:
    with tmpfs.open("default/train/0000.parquet", "wb") as f:
        ds_empty.to_parquet(f)
    yield tmpfs


@pytest.fixture
def ds_sharded(ds: Dataset) -> Dataset:
    return concatenate_datasets([ds] * 4)


@pytest.fixture
def ds_sharded_fs(ds: Dataset, tmpfs: AbstractFileSystem) -> Generator[AbstractFileSystem, None, None]:
    num_shards = 4
    for shard_idx in range(num_shards):
        with tmpfs.open(f"default/train/{shard_idx:04d}.parquet", "wb") as f:
            ds.to_parquet(f)
    yield tmpfs


@pytest.fixture
def ds_sharded_fs_with_different_schema(tmpfs: AbstractFileSystem) -> Generator[AbstractFileSystem, None, None]:
    first_dataset = Dataset.from_dict({"text": ["Hello there", "General Kenobi"]})
    second_dataset = Dataset.from_dict({"other_column": [0, 1]})

    with tmpfs.open("default/train/0000.parquet", "wb") as f:
        first_dataset.to_parquet(f)
    with tmpfs.open("default/train/0001.parquet", "wb") as f:
        second_dataset.to_parquet(f)
    yield tmpfs


@pytest.fixture
def ds_image(image_path: str) -> Dataset:
    ds = Dataset.from_dict({"image": [image_path]}).cast_column("image", Image())
    return Dataset(embed_table_storage(ds.data))


@pytest.fixture
def ds_image_fs(ds_image: Dataset, tmpfs: AbstractFileSystem) -> Generator[AbstractFileSystem, None, None]:
    with tmpfs.open("default/train/0000.parquet", "wb") as f:
        ds_image.to_parquet(f)
    yield tmpfs


@pytest.fixture
def ds_parquet_metadata_dir(
    ds_fs: AbstractFileSystem, parquet_metadata_directory: StrPath
) -> Generator[StrPath, None, None]:
    parquet_shard_paths = ds_fs.glob("**/*.parquet")
    for parquet_shard_path in parquet_shard_paths:
        parquet_file_metadata_path = Path(parquet_metadata_directory) / "ds" / "--" / parquet_shard_path
        parquet_file_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with ds_fs.open(parquet_shard_path) as parquet_shard_f:
            with open(parquet_file_metadata_path, "wb") as parquet_file_metadata_f:
                pq.read_metadata(parquet_shard_f).write_metadata_file(parquet_file_metadata_f)
    yield parquet_metadata_directory
    shutil.rmtree(Path(parquet_metadata_directory) / "ds")


@pytest.fixture
def dataset_with_config_parquet() -> dict[str, Any]:
    config_parquet_content = {
        "parquet_files": [
            {
                "dataset": "ds",
                "config": "default",
                "split": "train",
                "url": "https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
                "filename": "0000.parquet",
                "size": 128,
            }
        ]
    }
    upsert_response(
        kind="config-parquet",
        dataset="ds",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


@pytest.fixture
def dataset_with_config_parquet_metadata(
    ds_fs: AbstractFileSystem, ds_parquet_metadata_dir: StrPath
) -> dict[str, Any]:
    config_parquet_content = {
        "parquet_files_metadata": [
            {
                "dataset": "ds",
                "config": "default",
                "split": "train",
                "url": "https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
                "filename": "0000.parquet",
                "size": ds_fs.info("default/train/0000.parquet")["size"],
                "num_rows": pq.read_metadata(ds_fs.open("default/train/0000.parquet")).num_rows,
                "parquet_metadata_subpath": "ds/--/default/train/0000.parquet",
            }
        ]
    }
    upsert_response(
        kind="config-parquet-metadata",
        dataset="ds",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


@pytest.fixture
def ds_empty_parquet_metadata_dir(
    ds_empty_fs: AbstractFileSystem, parquet_metadata_directory: StrPath
) -> Generator[StrPath, None, None]:
    parquet_shard_paths = ds_empty_fs.glob("**/*.parquet")
    for parquet_shard_path in parquet_shard_paths:
        parquet_file_metadata_path = Path(parquet_metadata_directory) / "ds_empty" / "--" / parquet_shard_path
        parquet_file_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with ds_empty_fs.open(parquet_shard_path) as parquet_shard_f:
            with open(parquet_file_metadata_path, "wb") as parquet_file_metadata_f:
                pq.read_metadata(parquet_shard_f).write_metadata_file(parquet_file_metadata_f)
    yield parquet_metadata_directory
    shutil.rmtree(Path(parquet_metadata_directory) / "ds_empty")


@pytest.fixture
def dataset_empty_with_config_parquet() -> dict[str, Any]:
    config_parquet_content = {
        "parquet_files": [
            {
                "dataset": "ds_empty",
                "config": "default",
                "split": "train",
                "url": "https://fake.huggingface.co/datasets/ds_empty/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
                "filename": "0000.parquet",
                "size": 128,
            }
        ]
    }
    upsert_response(
        kind="config-parquet",
        dataset="ds_empty",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


@pytest.fixture
def dataset_empty_with_config_parquet_metadata(
    ds_empty_fs: AbstractFileSystem, ds_empty_parquet_metadata_dir: StrPath
) -> dict[str, Any]:
    config_parquet_content = {
        "parquet_files_metadata": [
            {
                "dataset": "ds_empty",
                "config": "default",
                "split": "train",
                "url": "https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
                "filename": "0000.parquet",
                "size": ds_empty_fs.info("default/train/0000.parquet")["size"],
                "num_rows": pq.read_metadata(ds_empty_fs.open("default/train/0000.parquet")).num_rows,
                "parquet_metadata_subpath": "ds_empty/--/default/train/0000.parquet",
            }
        ]
    }
    upsert_response(
        kind="config-parquet-metadata",
        dataset="ds_empty",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


@pytest.fixture
def ds_sharded_parquet_metadata_dir(
    ds_sharded_fs: AbstractFileSystem, parquet_metadata_directory: StrPath
) -> Generator[StrPath, None, None]:
    parquet_shard_paths = ds_sharded_fs.glob("**/*.parquet")
    for parquet_shard_path in parquet_shard_paths:
        parquet_file_metadata_path = Path(parquet_metadata_directory) / "ds_sharded" / "--" / parquet_shard_path
        parquet_file_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with ds_sharded_fs.open(parquet_shard_path) as parquet_shard_f:
            with open(parquet_file_metadata_path, "wb") as parquet_file_metadata_f:
                pq.read_metadata(parquet_shard_f).write_metadata_file(parquet_file_metadata_f)
    yield parquet_metadata_directory
    shutil.rmtree(Path(parquet_metadata_directory) / "ds_sharded")


@pytest.fixture
def dataset_sharded_with_config_parquet() -> dict[str, Any]:
    num_shards = 4
    config_parquet_content = {
        "parquet_files": [
            {
                "dataset": "ds_sharded",
                "config": "default",
                "split": "train",
                "url": f"https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train{shard_idx:04d}.parquet",  # noqa: E501
                "filename": f"{shard_idx:04d}.parquet",
                "size": 128,
            }
            for shard_idx in range(num_shards)
        ]
    }
    upsert_response(
        kind="config-parquet",
        dataset="ds_sharded",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


@pytest.fixture
def dataset_sharded_with_config_parquet_metadata(
    ds_sharded_fs: AbstractFileSystem, ds_sharded_parquet_metadata_dir: StrPath
) -> dict[str, Any]:
    config_parquet_metadata_content = {
        "parquet_files_metadata": [
            {
                "dataset": "ds_sharded",
                "config": "default",
                "split": "train",
                "url": f"https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/{parquet_file_path}",  # noqa: E501
                "filename": os.path.basename(parquet_file_path),
                "size": ds_sharded_fs.info(parquet_file_path)["size"],
                "num_rows": pq.read_metadata(ds_sharded_fs.open(parquet_file_path)).num_rows,
                "parquet_metadata_subpath": f"ds_sharded/--/{parquet_file_path}",
            }
            for parquet_file_path in ds_sharded_fs.glob("default/**/*.parquet")
        ]
    }
    upsert_response(
        kind="config-parquet-metadata",
        dataset="ds_sharded",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_metadata_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_metadata_content


@pytest.fixture
def dataset_image_with_config_parquet() -> dict[str, Any]:
    config_parquet_content = {
        "parquet_files": [
            {
                "dataset": "ds_image",
                "config": "default",
                "split": "train",
                "url": "https://fake.huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
                "filename": "0000.parquet",
                "size": 11128,
            }
        ]
    }
    upsert_response(
        kind="config-parquet",
        dataset="ds_image",
        dataset_git_revision=REVISION_NAME,
        config="default",
        content=config_parquet_content,
        http_status=HTTPStatus.OK,
        progress=1.0,
    )
    return config_parquet_content


def test_parquet_export_is_partial() -> None:
    assert parquet_export_is_partial(
        "https://hf.co/datasets/canonical/resolve/refs%2Fconvert%2Fparquet/en/partial-train/0000.parquet"
    )
    assert not parquet_export_is_partial(
        "https://hf.co/datasets/organization/not-canonical/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    )
    assert not parquet_export_is_partial(
        "https://hf.co/datasets/rajpurkar/squad/resolve/refs%2Fconvert%2Fparquet/plain_text/train/0000.parquet"
    )


def test_indexer_get_rows_index_with_parquet_metadata(
    ds: Dataset,
    ds_fs: AbstractFileSystem,
    parquet_metadata_directory: StrPath,
    dataset_with_config_parquet_metadata: dict[str, Any],
) -> None:
    index = RowsIndex(
        dataset="ds",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        max_scan_size=9999999999,
    )

    assert index.features == ds.features
    assert index.num_rows_total == 2
    assert isinstance(index.viewer_index, lv.Dataset)
    assert index.viewer_index.files == [
        {
            "path": "/".join(parquet_file_metadata["url"].split("/")[-3:]),
            "metadata_path": parquet_file_metadata["parquet_metadata_subpath"],
            "num_rows": parquet_file_metadata["num_rows"],
            "size": parquet_file_metadata["size"],
        }
        for parquet_file_metadata in dataset_with_config_parquet_metadata["parquet_files_metadata"]
    ]


def test_indexer_get_rows_index_sharded_with_parquet_metadata(
    ds: Dataset,
    ds_sharded: Dataset,
    ds_sharded_fs: AbstractFileSystem,
    parquet_metadata_directory: StrPath,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        max_scan_size=9999999999,
    )

    assert isinstance(index.viewer_index, lv.Dataset)
    assert index.viewer_index.files == [
        {
            "path": "/".join(parquet_file_metadata["url"].split("/")[-3:]),
            "metadata_path": parquet_file_metadata["parquet_metadata_subpath"],
            "num_rows": parquet_file_metadata["num_rows"],
            "size": parquet_file_metadata["size"],
        }
        for parquet_file_metadata in dataset_sharded_with_config_parquet_metadata["parquet_files_metadata"]
    ]
    num_rows = [f["num_rows"] for f in index.viewer_index.files]
    assert num_rows == [len(ds)] * 4
    assert index.num_rows_total == 8


@pytest.mark.anyio
async def test_rows_index_query_with_parquet_metadata_libviewer(
    ds_sharded: Dataset,
    ds_sharded_fs: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    rows_index_with_parquet_metadata = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=9999999999,
        data_store=f"file://{ds_sharded_fs.local_root_dir}",
    )

    assert isinstance(rows_index_with_parquet_metadata.viewer_index, lv.Dataset)
    assert not hasattr(rows_index_with_parquet_metadata, "parquet_index")
    result, _truncated_cols = await rows_index_with_parquet_metadata.query_libviewer_index(offset=1, length=3)
    assert result.to_pydict() == ds_sharded[1:4]
    result, _truncated_cols = await rows_index_with_parquet_metadata.query_libviewer_index(offset=1, length=0)
    assert result.to_pydict() == ds_sharded[:0]
    result, _truncated_cols = await rows_index_with_parquet_metadata.query_libviewer_index(offset=999999, length=1)
    assert result.to_pydict() == ds_sharded[:0]
    result, _truncated_cols = await rows_index_with_parquet_metadata.query_libviewer_index(offset=1, length=99999999)
    assert result.to_pydict() == ds_sharded[1:]
    with pytest.raises(IndexError):
        await rows_index_with_parquet_metadata.query_libviewer_index(offset=0, length=-1)
    with pytest.raises(IndexError):
        await rows_index_with_parquet_metadata.query_libviewer_index(offset=-1, length=2)


@pytest.mark.anyio
async def test_rows_index_query_with_too_big_rows(
    parquet_metadata_directory: StrPath,
    ds_sharded: Dataset,
    ds_sharded_fs: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=1,
        data_store=f"file://{ds_sharded_fs.local_root_dir}",
    )

    # test the same with page pruning API
    with pytest.raises(TooBigRows):
        await index.query_libviewer_index(offset=0, length=2)
    with pytest.raises(TooBigRows):
        await index.scan_size(offset=0, length=2)


@pytest.mark.anyio
async def test_rows_index_fit_scan_returns_everything_that_fits(
    ds_sharded: Dataset,
    ds_sharded_fs: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=9999999999,
        data_store=f"file://{ds_sharded_fs.local_root_dir}",
    )

    # every row fits: the requested length is returned, with the size of its scan
    length, size = await index.fit_scan(offset=0, length=8)
    assert length == 8
    assert size == await index.scan_size(offset=0, length=8)
    # an empty range is not big, whatever the limit
    assert await index.fit_scan(offset=0, length=0) == (0, 0)

    # half of the rows of the split: only the first half of them is read, but it is read for sure
    index.max_scan_size = size // 2
    fitted_length, fitted_size = await index.fit_scan(offset=0, length=8)
    assert 1 <= fitted_length < 8
    assert fitted_size <= index.max_scan_size
    # the size is the one of the returned rows, not of the requested ones
    assert fitted_size == await index.viewer_index.scan_size(offset=0, limit=fitted_length)
    # and the rows that fit can be read: it's the first rows of the page
    table, _truncated_cols = await index.query_libviewer_index(offset=0, length=fitted_length)
    assert table.to_pydict() == ds_sharded[:fitted_length]


@pytest.mark.anyio
async def test_rows_index_fit_scan_with_rows_bigger_than_the_limit(
    ds_sharded: Dataset,
    ds_sharded_fs: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=1,
        data_store=f"file://{ds_sharded_fs.local_root_dir}",
    )

    # one row alone is over the limit: no number of rows fits
    with pytest.raises(TooBigRows) as exc_info:
        await index.fit_scan(offset=0, length=2)
    assert "one row alone" in str(exc_info.value)


@pytest.mark.anyio
async def test_rows_index_query_with_empty_dataset(
    ds_empty: Dataset,
    ds_empty_fs: AbstractFileSystem,
    dataset_empty_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    index = RowsIndex(
        dataset="ds_empty",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=9999999999,
        data_store=f"file://{ds_empty_fs.local_root_dir}",
    )

    assert isinstance(index.viewer_index, lv.Dataset)
    assert not hasattr(index, "parquet_index")
    result, _ = await index.query_libviewer_index(offset=0, length=1)
    assert result.to_pydict() == ds_empty[:0]
    with pytest.raises(IndexError):
        await index.query_libviewer_index(offset=-1, length=2)


@pytest.mark.anyio
async def test_indexer_schema_mismatch_error_libviewer(
    ds_sharded_fs: AbstractFileSystem,
    ds_sharded_fs_with_different_schema: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=9999999999,
        data_store=f"file://{ds_sharded_fs_with_different_schema.local_root_dir}",
    )
    with pytest.raises(SchemaMismatchError):
        await index.query_libviewer_index(offset=0, length=3)


@pytest.mark.anyio
async def test_rows_index_query_with_a_corrupt_parquet_file(
    ds_sharded_fs: AbstractFileSystem,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    parquet_metadata_directory: StrPath,
) -> None:
    index = RowsIndex(
        dataset="ds_sharded",
        config="default",
        split="train",
        parquet_metadata_directory=parquet_metadata_directory,
        hf_token="token",
        max_scan_size=9999999999,
        data_store=f"file://{ds_sharded_fs.local_root_dir}",
    )
    path = Path(ds_sharded_fs.local_root_dir) / "default/train/0000.parquet"
    data = bytearray(path.read_bytes())
    # the page header of the first column chunk follows the 4 bytes of the "PAR1" magic
    data[4:20] = b"\xff" * 16
    path.write_bytes(data)

    with pytest.raises(UnreadableParquetError):
        await index.query_libviewer_index(offset=0, length=2)


@pytest.mark.parametrize(
    "parquet_url,expected",
    [
        (
            "https://hf.co/datasets/rajpurkar/squad/resolve/refs%2Fconvert%2Fparquet/plain_text/train/0000.parquet",
            "train",
        ),
        (
            "https://hf.co/datasets/rajpurkar/squad/resolve/refs%2Fconvert%2Fparquet/plain_text/partial-test/0000.parquet",
            "partial-test",
        ),
    ],
)
def test_extract_split_directory_from_parquet_url(parquet_url: str, expected: str) -> None:
    split_name = extract_split_directory_from_parquet_url(parquet_url)

    assert split_name == expected


@pytest.mark.parametrize(
    "max_size_bytes,expected",
    [
        (1, (1, 73, 2)),
        (50, (1, 73, 2)),
        (100, (2, 146, 4)),
        (1000, (4, 292, 8)),
    ],
)
def test_get_num_parquet_files_to_index(
    ds_sharded_parquet_metadata_dir: StrPath,
    dataset_sharded_with_config_parquet_metadata: dict[str, Any],
    max_size_bytes: int,
    expected: tuple[int, int, int],
) -> None:
    # 4 parquet files, 1 row group of 73 bytes and 2 rows in each
    parquet_files = dataset_sharded_with_config_parquet_metadata["parquet_files_metadata"]
    num_files, num_bytes, num_rows = get_num_parquet_files_to_process(
        parquet_files=parquet_files,
        parquet_metadata_directory=ds_sharded_parquet_metadata_dir,
        max_size_bytes=max_size_bytes,
    )
    assert (num_files, num_bytes, num_rows) == expected


@pytest.mark.parametrize(
    "compression,refused",
    [
        ("brotli", True),
        ({"text": "snappy", "label": "brotli"}, True),
        ("snappy", False),
        ("none", False),
    ],
)
def test_get_num_parquet_files_to_process_refuses_brotli(
    tmp_path: Path, compression: Union[str, dict[str, str]], refused: bool
) -> None:
    parquet_file_path = tmp_path / "0000.parquet"
    pq.write_table(
        pa.table({"text": ["Hello there", "General Kenobi"], "label": [0, 1]}),
        parquet_file_path,
        compression=compression,
    )
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    parquet_metadata_directory.mkdir()
    pq.read_metadata(parquet_file_path).write_metadata_file(parquet_metadata_directory / "0000.parquet")
    parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds_brotli",
            "config": "default",
            "split": "train",
            "url": "https://fake.huggingface.co/datasets/ds_brotli/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",  # noqa: E501
            "filename": "0000.parquet",
            "size": parquet_file_path.stat().st_size,
            "num_rows": 2,
            "parquet_metadata_subpath": "0000.parquet",
        }
    ]

    if refused:
        with pytest.raises(ParquetBrotliCompressionNotSupportedError):
            get_num_parquet_files_to_process(
                parquet_files=parquet_files,
                parquet_metadata_directory=parquet_metadata_directory,
                max_size_bytes=1_000_000,
            )
    else:
        num_files, _, num_rows = get_num_parquet_files_to_process(
            parquet_files=parquet_files,
            parquet_metadata_directory=parquet_metadata_directory,
            max_size_bytes=1_000_000,
        )
        assert (num_files, num_rows) == (1, 2)


def test_get_split_parquet_files() -> None:
    def item(config: str, split: str, filename: str) -> ParquetFileMetadataItem:
        return ParquetFileMetadataItem(
            dataset="ds",
            config=config,
            split=split,
            url=f"https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/{config}/{split}/{filename}",
            filename=filename,
            size=1,
            num_rows=1,
            parquet_metadata_subpath=f"ds/{config}/{split}/{filename}",
        )

    parquet_files = [
        item("default", "train", "0001.parquet"),
        item("default", "test", "0000.parquet"),
        item("default", "train", "0000.parquet"),
    ]
    assert [f["filename"] for f in get_split_parquet_files(parquet_files, config="default", split="train")] == [
        "0000.parquet",
        "0001.parquet",
    ]
    # a split the dataset does not have, like split=train on a dataset with only test
    with pytest.raises(EmptyParquetMetadataError):
        get_split_parquet_files([item("default", "test", "0000.parquet")], config="default", split="train")


def test_features_from_arrow_schema_with_uuid(tmp_path: Path) -> None:
    path = tmp_path / "0000.parquet"
    # files written by other tools than datasets, like DuckDB or Spark, do not store the arrow schema
    uuids = pa.array([b"0" * 16], type=pa.uuid())
    table = pa.table(
        {
            "id": uuids,
            "text": ["a"],
            "row": pa.StructArray.from_arrays([uuids], names=["id"]),
            "ids": pa.ListArray.from_arrays(pa.array([0, 1], type=pa.int32()), uuids),
        }
    )
    pq.write_table(table, path, store_schema=False)
    features = features_from_arrow_schema(pq.read_schema(path))
    assert features == Features(
        {
            "id": Value("fixed_size_binary[16]"),
            "text": Value("string"),
            "row": {"id": Value("fixed_size_binary[16]")},
            "ids": List(Value("fixed_size_binary[16]")),
        }
    )
    assert pq.read_table(path).cast(features.arrow_schema)["id"].to_pylist() == [b"0" * 16]
