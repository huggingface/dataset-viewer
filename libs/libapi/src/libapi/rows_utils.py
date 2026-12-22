# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import time
from collections.abc import Callable
from functools import partial
from typing import Any, Optional

import anyio
import PIL
from datasets import Features
from datasets.features.features import require_storage_embed
from libcommon.dtos import Row
from libcommon.storage_client import StorageClient
from libcommon.utils import thread_map
from libcommon.viewer_utils.features import get_cell_value

from libapi.exceptions import TransformRowsProcessingError

# The 3D thumbnails are rendered one at a time, in up to several seconds each, and the Hub waits for a page for 60
# seconds. The ones which are not started by then are placeholders, and are rendered by the next requests of the page.
MESH_RENDER_SECONDS_PER_PAGE = 40


def _transform_row(
    row_idx_and_row: tuple[int, Row],
    dataset: str,
    revision: str,
    config: str,
    split: str,
    features: Features,
    storage_client: StorageClient,
    hf_endpoint: str,
    hf_token: Optional[str],
    offset: int,
    row_idx_column: Optional[str],
    mesh_render_deadline: float,
) -> Row:
    row_idx, row = row_idx_and_row
    transformed_row = {}
    for featureName, fieldType in features.items():
        try:
            transformed_row[featureName] = get_cell_value(
                dataset=dataset,
                revision=revision,
                config=config,
                split=split,
                row_idx=offset + row_idx if row_idx_column is None else row[row_idx_column],
                cell=row[featureName] if featureName in row else None,
                featureName=featureName,
                fieldType=fieldType,
                storage_client=storage_client,
                hf_endpoint=hf_endpoint,
                hf_token=hf_token,
                mesh_render_deadline=mesh_render_deadline,
            )
        except Exception as err:
            suggestion_messages: dict[type[Exception], str] = {
                PIL.UnidentifiedImageError: " It seems the image can't be loaded with PIL.Image and could be corrupted."
            }
            suggestion_msg = suggestion_messages.get(type(err), " Please report the issue.")
            location_msg = "" if row_idx == 0 else f" This occured on row {offset + row_idx}."
            raise TransformRowsProcessingError(
                "Server error while post-processing the rows." + location_msg + suggestion_msg, cause=err
            ) from err
    if row_idx_column and row_idx_column not in transformed_row:
        transformed_row |= {row_idx_column: row[row_idx_column]}
    return transformed_row


async def transform_rows(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    rows: list[Row],
    features: Features,
    storage_client: StorageClient,
    hf_endpoint: str,
    hf_token: Optional[str],
    offset: int,
    row_idx_column: Optional[str],
) -> list[Row]:
    fn = partial(
        _transform_row,
        dataset=dataset,
        revision=revision,
        config=config,
        split=split,
        features=features,
        storage_client=storage_client,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
        offset=offset,
        row_idx_column=row_idx_column,
        mesh_render_deadline=time.monotonic() + MESH_RENDER_SECONDS_PER_PAGE,
    )
    if require_storage_embed(features):
        # Use multithreading to parallelize image/audio/video files uploads.
        # Also multithreading is ok to convert audio data
        # (we use torchcodec which which releases the GIL)
        return await anyio.to_thread.run_sync(thread_map, fn, enumerate(rows))
    else:

        def _map(func: Callable[[Any], Any], *iterables: Any) -> list[Row]:
            return list(map(func, *iterables))

        return await anyio.to_thread.run_sync(_map, fn, enumerate(rows))
