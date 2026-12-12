import logging
from typing import Optional

import pyarrow as pa
from datasets import Features
from libcommon.constants import MAX_NUM_ROWS_PER_PAGE, ROW_IDX_COLUMN
from libcommon.dtos import PaginatedResponse
from libcommon.storage_client import StorageClient
from libcommon.viewer_utils.features import to_features_list

from libapi.utils import to_rows_list


def slice_pagination(offset: int, length: int, num_rows: int, num_rows_total: int) -> tuple[int, bool]:
    """How the slice of `length` rows asked at `offset`, and answered with `num_rows` rows, is paginated.

    The rows of some datasets are so long (e.g. full-resolution page images) that the server cannot read a whole
    page of them at once: it answers the first rows that fit, and the client asks for the rest of the slice.

    Args:
        offset (`int`): the offset of the requested slice.
        length (`int`): the number of rows that were asked for.
        num_rows (`int`): the number of rows in the answer.
        num_rows_total (`int`): the total number of rows the slice is taken from: the rows of the split, or the rows
            that match a filter.

    Returns:
        `tuple[int, bool]`: the offset of the first row that was not returned, and whether the answer is shorter
            than what was asked for while there are more rows after it: the rest of the slice is at that offset.
    """
    # a slice is also short when it goes past the end of the rows: there is nothing left to ask for, in that case
    return offset + num_rows, num_rows < min(length, max(num_rows_total - offset, 0))


async def create_response(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    storage_client: StorageClient,
    hf_endpoint: str,
    hf_token: Optional[str],
    pa_table: pa.Table,
    offset: int,
    length: int,
    features: Features,
    num_rows_total: int,
    partial: bool,
    use_row_idx_column: bool = False,
    truncated_columns: Optional[list[str]] = None,
) -> PaginatedResponse:
    logging.debug(f"create response for {dataset=} {config=} {split=}")
    rows = await to_rows_list(
        pa_table=pa_table,
        dataset=dataset,
        revision=revision,
        config=config,
        split=split,
        storage_client=storage_client,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
        offset=offset,
        features=features,
        row_idx_column=ROW_IDX_COLUMN if use_row_idx_column else None,
        truncated_columns=truncated_columns,
    )
    next_offset, slice_truncated = slice_pagination(
        offset=offset, length=length, num_rows=len(rows), num_rows_total=num_rows_total
    )
    return {
        "features": [
            feature_item
            for feature_item in to_features_list(features)
            if not use_row_idx_column or feature_item["name"] != ROW_IDX_COLUMN
        ],
        "rows": rows,
        "num_rows_total": num_rows_total,
        "num_rows_per_page": MAX_NUM_ROWS_PER_PAGE,
        "partial": partial,
        "next_offset": next_offset,
        "slice_truncated": slice_truncated,
    }
