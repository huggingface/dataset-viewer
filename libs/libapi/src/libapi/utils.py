# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import logging
import time
from collections.abc import Callable, Coroutine
from http import HTTPStatus
from typing import Any, NoReturn, Optional

import pyarrow as pa
from datasets import Features
from libcommon.dtos import Priority, RowItem
from libcommon.exceptions import (
    ConfigNamesError,
    CustomError,
    DataFilesNotFoundError,
    DatasetGenerationCastError,
    DatasetGenerationError,
    EmptyDatasetError,
    FeaturesError,
    FileFormatMismatchBetweenSplitsError,
    PreviousStepStillProcessingError,
    RowsPostProcessingError,
    StreamingRowsError,
)
from libcommon.operations import update_dataset
from libcommon.orchestrator import has_pending_ancestor_jobs, promote_config_jobs, promote_preview_jobs
from libcommon.simple_cache import (
    CachedArtifactNotFoundError,
    CacheEntry,
    has_some_cache,
)
from libcommon.simple_cache import (
    get_response as get_cached_response,
)
from libcommon.storage_client import StorageClient
from libcommon.utils import orjson_dumps
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from libapi.exceptions import (
    ApiError,
    ResponseNotFoundError,
    ResponseNotReadyError,
    UnexpectedApiError,
)
from libapi.rows_utils import transform_rows


class OrjsonResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return orjson_dumps(content=content)


def get_response(content: Any, status_code: int = 200, max_age: int = 0) -> Response:
    headers = {"Cache-Control": f"max-age={max_age}"} if max_age > 0 else {"Cache-Control": "no-store"}
    return OrjsonResponse(content=content, status_code=status_code, headers=headers)


def get_json_response(
    content: Any,
    status_code: HTTPStatus = HTTPStatus.OK,
    max_age: int = 0,
    error_code: Optional[str] = None,
    revision: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
) -> Response:
    if not headers:
        headers = {}
    headers["Cache-Control"] = f"max-age={max_age}" if max_age > 0 else "no-store"
    if error_code is not None:
        headers["X-Error-Code"] = error_code
    if revision is not None:
        headers["X-Revision"] = revision
    return OrjsonResponse(content=content, status_code=status_code.value, headers=headers)


# these headers are exposed to the client (browser)
EXPOSED_HEADERS = [
    "Retry-After",
    "X-Error-Code",
    "X-Revision",
]


def get_json_ok_response(
    content: Any, max_age: int = 0, revision: Optional[str] = None, headers: Optional[dict[str, str]] = None
) -> Response:
    return get_json_response(content=content, max_age=max_age, revision=revision, headers=headers)


# The cache entries written before these errors got their own status still store 500: serve them with the status
# the error has now, so that they need no recompute.
STATUS_BY_CACHED_ERROR_CODE: dict[str, HTTPStatus] = {
    error.code: error.status_code
    for error in (
        error_class("")
        for error_class in (
            ConfigNamesError,
            DataFilesNotFoundError,
            DatasetGenerationCastError,
            DatasetGenerationError,
            EmptyDatasetError,
            FeaturesError,
            FileFormatMismatchBetweenSplitsError,
            PreviousStepStillProcessingError,
            RowsPostProcessingError,
            StreamingRowsError,
        )
    )
}


def get_json_error_response(
    content: Any,
    status_code: HTTPStatus = HTTPStatus.OK,
    max_age: int = 0,
    error_code: Optional[str] = None,
    revision: Optional[str] = None,
) -> Response:
    if error_code is not None:
        status_code = STATUS_BY_CACHED_ERROR_CODE.get(error_code, status_code)
    return get_json_response(
        content=content, status_code=status_code, max_age=max_age, error_code=error_code, revision=revision
    )


def get_json_api_error_response(error: CustomError, max_age: int = 0, revision: Optional[str] = None) -> Response:
    # UnexpectedApiError logs its cause when it is created
    if error.status_code == HTTPStatus.INTERNAL_SERVER_ERROR and not isinstance(error, UnexpectedApiError):
        logging.error(f"{error.code}: {error.message}", exc_info=error)
    return get_json_response(
        content=error.as_response(),
        status_code=error.status_code,
        max_age=max_age,
        error_code=error.code,
        revision=revision,
        headers=dict(error.headers) if isinstance(error, ApiError) else None,
    )


def fix_legacy_login_in_loading_codes(content: Any) -> None:
    if isinstance(content, dict) and "libraries" in content and isinstance(content["libraries"], dict):
        libraries = content["libraries"]
        if "loading_codes" in libraries and isinstance(libraries["loading_codes"], list):
            for loading_code in libraries["loading_codes"]:
                if isinstance(loading_code, dict) and "code" in loading_code and isinstance(loading_code["code"], str):
                    loading_code["code"] = loading_code["code"].replace("`huggingface-cli login`", "`hf auth login`")


def is_non_empty_string(string: Any) -> bool:
    return isinstance(string, str) and bool(string.strip())


def are_valid_parameters(parameters: list[Any]) -> bool:
    return all(is_non_empty_string(s) for s in parameters)


# HIGH jobs are started before all the others: in each one-minute window, each API process promotes the jobs of at
# most this number of datasets, and tries each dataset once, so that a client that retries or asks for many datasets
# cannot push all their jobs to the front of the queue. A try that promotes no job does not count, but the tries are
# capped too, since each one queries the queue and the cache.
MAX_PROMOTIONS_PER_MINUTE = 20
MAX_PENDING_CONFIGS_TO_PROMOTE = 5
MAX_PROMOTION_TRIES_PER_MINUTE = 5 * MAX_PROMOTIONS_PER_MINUTE
_promotion_window_start = 0.0
_promotion_tries: set[str] = set()
_num_promotions = 0


def promote_jobs_on_demand(
    dataset: str,
    processing_step_name: str,
    config: Optional[str] = None,
    split: Optional[str] = None,
    promote_preview: bool = True,
) -> None:
    """Promote the preview jobs of a dataset (unless `promote_preview` is False), and the jobs of the asked config if
    any, within the rate limit of the process."""
    global _promotion_window_start, _num_promotions
    now = time.monotonic()
    if now - _promotion_window_start >= 60:
        _promotion_window_start = now
        _promotion_tries.clear()
        _num_promotions = 0
    config_key = f"{dataset}/{config}/{split}/{processing_step_name}"
    try_dataset = promote_preview and dataset not in _promotion_tries
    try_config = config is not None and config_key not in _promotion_tries
    if (
        not (try_dataset or try_config)
        or _num_promotions >= MAX_PROMOTIONS_PER_MINUTE
        or len(_promotion_tries) >= MAX_PROMOTION_TRIES_PER_MINUTE
    ):
        return
    num_promoted = 0
    try:
        if try_dataset:
            _promotion_tries.add(dataset)
            num_promoted += promote_preview_jobs(dataset=dataset)
        if try_config and config is not None:
            _promotion_tries.add(config_key)
            num_promoted += promote_config_jobs(
                dataset=dataset, config=config, split=split, processing_step_name=processing_step_name
            )
    except Exception:
        logging.exception(f"Failed to promote the jobs of {dataset} {config=} {split=}")
    if num_promoted:
        _num_promotions += 1


def try_backfill_dataset_then_raise(
    processing_step_name: str,
    dataset: str,
    hf_endpoint: str,
    blocked_datasets: list[str],
    hf_token: Optional[str] = None,
    hf_timeout_seconds: Optional[float] = None,
    storage_clients: Optional[list[StorageClient]] = None,
    config: Optional[str] = None,
    split: Optional[str] = None,
) -> NoReturn:
    """
    Tries to backfill the dataset, and then raises an error.
    """
    if has_pending_ancestor_jobs(dataset=dataset, processing_step_name=processing_step_name):
        logging.debug("Cache entry not found but some jobs are still in progress, so it could exist in the future")
        promote_jobs_on_demand(dataset=dataset, processing_step_name=processing_step_name, config=config, split=split)
        raise ResponseNotReadyError(
            "The server is busier than usual and the response is not ready yet. Please retry later."
        )
    if dataset.startswith("CyberHarem/"):  # most of their datasets are nfaa
        raise ResponseNotFoundError("Not found.")
    logging.debug("No pending job that could create the expected cache entry")
    if has_some_cache(dataset=dataset):
        logging.debug(
            "Some cache entries exist, so the dataset is supported, but that cache entry will never be created"
        )
        raise ResponseNotFoundError("Not found.")
    logging.debug("No cache entry found")
    update_dataset(
        dataset=dataset,
        blocked_datasets=blocked_datasets,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
        hf_timeout_seconds=hf_timeout_seconds,
        priority=Priority.NORMAL,
        storage_clients=storage_clients,
    )
    # ^ raises with NotSupportedError if the dataset is not supported - in which case it's deleted from the cache
    logging.debug("The dataset is supported and it's being backfilled")
    raise ResponseNotReadyError(
        "The server is busier than usual and the response is not ready yet. Please retry later."
    )


def get_cache_entry_from_step(
    processing_step_name: str,
    dataset: str,
    config: Optional[str],
    split: Optional[str],
    hf_endpoint: str,
    blocked_datasets: list[str],
    hf_token: Optional[str] = None,
    hf_timeout_seconds: Optional[float] = None,
    storage_clients: Optional[list[StorageClient]] = None,
) -> CacheEntry:
    """Gets the cache from a processing step.
    Checks if job is still in progress if the entry has not been found.

    Args:
        processing_step_name (`str`): the name of the processing step
        dataset (`str`): the dataset name
        config (`str`, *optional*): the config name
        split (`str`, *optional*): the split name
        hf_endpoint (`str`): the Hub endpoint
        blocked_datasets (`list[str]`): the list of blocked datasets
        hf_token (`str`, *optional*): the Hugging Face token
        hf_timeout_seconds (`float`, *optional*): the Hugging Face timeout in seconds
        storage_clients (`list[StorageClient]`, *optional*): the list of storage clients

    Raises:
        [~`utils.ResponseNotFoundError`]:
          if no result is found.
        [~`utils.ResponseNotReadyError`]:
          if the response is not ready yet.

    Returns:
        `CacheEntry`: the cached record
    """
    try:
        cache_entry = get_cached_response(kind=processing_step_name, dataset=dataset, config=config, split=split)
    except CachedArtifactNotFoundError:
        try_backfill_dataset_then_raise(
            processing_step_name=processing_step_name,
            dataset=dataset,
            hf_endpoint=hf_endpoint,
            blocked_datasets=blocked_datasets,
            hf_timeout_seconds=hf_timeout_seconds,
            hf_token=hf_token,
            storage_clients=storage_clients,
            config=config,
            split=split,
        )
    if (
        processing_step_name == "dataset-split-names"
        and cache_entry["http_status"] == HTTPStatus.OK
        and cache_entry["content"].get("pending")
    ):
        if cache_entry["content"].get("splits"):
            # The Hub lists the pending configs in its config selector, but never asks for them: their LOW jobs would
            # wait behind the whole queue while someone looks at them.
            for pending in cache_entry["content"]["pending"][:MAX_PENDING_CONFIGS_TO_PROMOTE]:
                promote_jobs_on_demand(
                    dataset=dataset,
                    processing_step_name="split-first-rows",
                    config=pending["config"],
                    promote_preview=False,
                )
        elif cache_entry["content"].get("failed"):
            # The Hub shows the first config with split names, else the first pending one. The config that got the
            # priority failed and the other ones are LOW: someone waits for one of them. While the config that got the
            # priority still runs, nothing is promoted, else a single request would put all the configs at HIGH.
            promote_jobs_on_demand(dataset=dataset, processing_step_name=processing_step_name)
    return cache_entry


Endpoint = Callable[[Request], Coroutine[Any, Any, Response]]


async def to_rows_list(
    pa_table: pa.Table,
    dataset: str,
    revision: str,
    config: str,
    split: str,
    offset: int,
    features: Features,
    storage_client: StorageClient,
    hf_endpoint: str,
    hf_token: Optional[str],
    row_idx_column: Optional[str] = None,
    truncated_columns: Optional[list[str]] = None,
) -> list[RowItem]:
    # transform the rows, if needed (e.g. save the images or audio to the assets, and return their URL)
    transformed_rows = await transform_rows(
        dataset=dataset,
        revision=revision,
        config=config,
        split=split,
        rows=pa_table.to_pylist(),
        features=features,
        storage_client=storage_client,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
        offset=offset,
        row_idx_column=row_idx_column,
    )
    return [
        {
            "row_idx": idx + offset if row_idx_column is None else row.pop(row_idx_column),
            "row": row,
            "truncated_cells": truncated_columns or [],
        }
        for idx, row in enumerate(transformed_rows)
    ]
