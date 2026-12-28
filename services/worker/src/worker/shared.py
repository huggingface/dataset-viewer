# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

# The executor process imports this module: keep the job runners and their libraries out of it, they would double the
# memory of the executor.

import re
from datetime import datetime
from http import HTTPStatus
from typing import NotRequired, Optional, TypedDict

import aiohttp
import httpx
import httpx2
import requests
import urllib3
from huggingface_hub.errors import HfHubHTTPError
from libcommon.dtos import JobInfo
from pymongo.errors import AutoReconnect, OperationFailure

# the jobs of these datasets get this many times the maximum duration
MAX_JOB_DURATION_COEFFICIENTS = {"cerebras/SlimPajama-627B": 10}

# The codes of the errors of a replica set member that restarts or steps down: the next try reaches the new primary.
TRANSIENT_MONGO_ERROR_CODES = {6, 7, 89, 91, 189, 9001, 10107, 11600, 11602, 13435, 13436}


def is_transient_mongo_error(err: BaseException) -> bool:
    # mongoengine raises its own errors (eg. OperationError("Update failed ...")) while it handles the pymongo error
    seen: set[int] = set()
    current: Optional[BaseException] = err
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, AutoReconnect):
            return True
        if isinstance(current, OperationFailure) and (
            current.code in TRANSIENT_MONGO_ERROR_CODES or current.has_error_label("RetryableWriteError")
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


NETWORK_ERRORS = (
    ConnectionError,
    TimeoutError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    urllib3.exceptions.ProtocolError,
    urllib3.exceptions.TimeoutError,
    httpx.TransportError,
    httpx2.TransportError,
    aiohttp.ClientConnectionError,
    aiohttp.ClientPayloadError,
)


# libviewer (opendal) marks the 429 answers as permanent errors. Its module is not imported here (see above).
LIBVIEWER_TRANSIENT_ERROR_PATTERN = re.compile(r"Unexpected \(temporary\)|status: 429\b")


def is_libviewer_transient_error(err: BaseException) -> bool:
    return (
        type(err).__module__ == "libviewer"
        and type(err).__name__ == "PyDatasetError"
        and LIBVIEWER_TRANSIENT_ERROR_PATTERN.search(str(err)) is not None
    )


def is_transient_network_error(err: BaseException) -> bool:
    """Whether the error, or one of its causes, is a network failure, a 429 or a 5xx of the Hub: retrying can succeed."""
    # only the causes: the context can be a network error that the code caught and recovered from
    current: Optional[BaseException] = err
    for _ in range(20):
        if current is None:
            return False
        if (
            isinstance(current, NETWORK_ERRORS)
            or (
                isinstance(current, HfHubHTTPError)
                and (
                    current.response.status_code == HTTPStatus.TOO_MANY_REQUESTS or current.response.status_code >= 500
                )
            )
            or is_libviewer_transient_error(current)
        ):
            return True
        current = current.__cause__
    return False


def get_max_job_duration_seconds(job_info: JobInfo, max_job_duration_seconds: float) -> float:
    return MAX_JOB_DURATION_COEFFICIENTS.get(job_info["params"]["dataset"], 1) * max_job_duration_seconds


class WorkerState(TypedDict):
    current_job_info: Optional[JobInfo]
    last_updated: datetime
    # the job saved its results in the cache: it only has to be finished
    results_saved: NotRequired[bool]
