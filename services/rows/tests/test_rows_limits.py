# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import json
from http import HTTPStatus
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pytest
from datasets import Features, Value
from libcommon.exceptions import NotSupportedTagNFAAError
from libcommon.parquet_utils import EmptyParquetMetadataError, SchemaMismatchError, TooBigRows, UnreadableParquetError
from libcommon.simple_cache import CachedArtifactNotFoundError
from libcommon.storage_client import StorageClient
from starlette.requests import Request

from rows.routes import rows
from rows.routes.rows import create_rows_endpoint


class FakeRowsIndex:
    revision = "revision"
    features = Features({"a": Value("int64")})
    partial = False
    num_rows_total = 1
    running = 0
    max_running = 0

    async def scan_size(self, offset: int, length: int) -> int:
        return 1

    async def query(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
        FakeRowsIndex.running += 1
        FakeRowsIndex.max_running = max(FakeRowsIndex.max_running, FakeRowsIndex.running)
        await asyncio.sleep(0.2)
        FakeRowsIndex.running -= 1
        return pa.table({"a": [offset]}).slice(0, length), []


def request(split: str = "train", dataset: str = "ds", *, offset: int = 0, length: int = 1) -> Request:
    query = f"dataset={dataset}&config=default&split={split}&offset={offset}&length={length}".encode()
    return Request({"type": "http", "method": "GET", "path": "/rows", "query_string": query, "headers": []})


def endpoint(tmp_path: Any, max_concurrent_queries: int = 8, **kwargs: Any) -> Any:
    return create_rows_endpoint(
        cached_assets_storage_client=StorageClient(
            protocol="file", storage_root=str(tmp_path / "assets"), base_url="http://localhost/assets"
        ),
        parquet_metadata_directory=tmp_path,
        max_arrow_data_in_memory=10**9,
        max_concurrent_queries=max_concurrent_queries,
        max_arrow_data_per_worker=10**9,
        hf_endpoint="http://localhost",
        blocked_datasets=[],
        **kwargs,
    )


async def no_auth_check(**_: Any) -> None:
    return None


@pytest.mark.anyio
@pytest.mark.parametrize("limit_at", ["scan_size", "query"])
async def test_resume_after_a_page_exceeds_the_scan_limit(tmp_path: Any, limit_at: str) -> None:
    class MixedSizeRowsIndex(FakeRowsIndex):
        num_rows_total = 115

        async def scan_size(self, offset: int, length: int) -> int:
            if limit_at == "scan_size" and offset == 100 and length > 10:
                raise TooBigRows("Scan size limit exceeded")
            return 1

        async def query(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
            if limit_at == "query" and offset == 100 and length > 10:
                raise TooBigRows("Scan size limit exceeded")
            return pa.table({"a": range(offset, min(offset + length, self.num_rows_total))}), []

    with (
        patch.object(rows, "RowsIndex", lambda **_: MixedSizeRowsIndex()),
        patch.object(rows, "auth_check", no_auth_check),
    ):
        rows_endpoint = endpoint(tmp_path, max_concurrent_queries=1)
        offset = 0
        for expected_length, page_size in [(100, 100), (10, 10), (5, 100)]:
            response = await rows_endpoint(request(offset=offset, length=100))
            assert response.status_code == HTTPStatus.OK
            page = json.loads(response.body)
            assert page["num_rows_total"] == 115
            assert page["num_rows_per_page"] == page_size
            assert [(row["row_idx"], row["row"]["a"]) for row in page["rows"]] == [
                (i, i) for i in range(offset, offset + expected_length)
            ]
            offset = page["rows"][-1]["row_idx"] + 1
        assert offset == 115


@pytest.mark.anyio
async def test_queries_wait_for_a_slot(tmp_path: Any) -> None:
    with (
        patch.object(rows, "RowsIndex", lambda **_: FakeRowsIndex()),
        patch.object(rows, "auth_check", no_auth_check),
    ):
        rows_endpoint = endpoint(tmp_path, max_concurrent_queries=3)
        responses = await asyncio.gather(*(rows_endpoint(request()) for _ in range(10)))

    assert [response.status_code for response in responses] == [HTTPStatus.OK] * 10
    assert FakeRowsIndex.max_running == 3


@pytest.mark.anyio
async def test_a_request_that_waits_too_long_for_a_slot_is_not_ready(tmp_path: Any) -> None:
    with (
        patch.object(rows, "RowsIndex", lambda **_: FakeRowsIndex()),
        patch.object(rows, "auth_check", no_auth_check),
        patch.object(rows, "QUERY_SLOT_WAIT_SECONDS", 0.05),
    ):
        rows_endpoint = endpoint(tmp_path, max_concurrent_queries=1)
        responses = await asyncio.gather(*(rows_endpoint(request()) for _ in range(2)))

    assert sorted(response.headers.get("X-Error-Code", "") for response in responses) == ["", "ResponseNotReady"]


@pytest.mark.anyio
async def test_a_split_without_parquet_files_is_not_found(tmp_path: Any) -> None:
    def missing_split(**_: Any) -> FakeRowsIndex:
        raise EmptyParquetMetadataError("No parquet files found.")

    with patch.object(rows, "RowsIndex", missing_split), patch.object(rows, "auth_check", no_auth_check):
        response = await endpoint(tmp_path)(request(split="does-not-exist"))

    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.headers["X-Error-Code"] == "ResponseNotFound"


class FailingRowsIndex(FakeRowsIndex):
    def __init__(self, error: Exception):
        self.error = error

    async def query(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
        raise self.error


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error,expected_status,expected_error_code,expected_cache_control",
    [
        (
            TooBigRows("Scan size limit exceeded: attempted to read 410817512 bytes, limit is 300000000 bytes"),
            HTTPStatus.UNPROCESSABLE_ENTITY,
            "TooBigContentError",
            "max-age=120",
        ),
        (
            UnreadableParquetError("Arrow: Parquet argument error: External: snappy: corrupt input"),
            HTTPStatus.NOT_IMPLEMENTED,
            "UnreadableParquetFileError",
            "max-age=120",
        ),
        (
            SchemaMismatchError("The schema of the parquet files does not match the expected schema"),
            HTTPStatus.NOT_IMPLEMENTED,
            "ParquetSchemaMismatchError",
            "max-age=120",
        ),
        (
            OSError("External: Generic Unexpected error: Unexpected (temporary) at read"),
            HTTPStatus.INTERNAL_SERVER_ERROR,
            "UnexpectedApiError",
            "max-age=10",
        ),
    ],
)
async def test_the_errors_of_the_parquet_files_are_cached_long(
    tmp_path: Any,
    error: Exception,
    expected_status: HTTPStatus,
    expected_error_code: str,
    expected_cache_control: str,
) -> None:
    with (
        patch.object(rows, "RowsIndex", lambda **_: FailingRowsIndex(error)),
        patch.object(rows, "auth_check", no_auth_check),
    ):
        response = await endpoint(tmp_path, max_age_long=120, max_age_short=10)(request())

    assert response.status_code == expected_status
    assert response.headers["X-Error-Code"] == expected_error_code
    assert response.headers["Cache-Control"] == expected_cache_control


class TooBigScanRowsIndex(FakeRowsIndex):
    async def scan_size(self, offset: int, length: int) -> int:
        raise TooBigRows("Scan size limit exceeded: attempted to read 410817512 bytes, limit is 300000000 bytes")

    async def query(self, offset: int, length: int) -> tuple[pa.Table, list[str]]:
        raise AssertionError("a scan over the limit must not be queried")


@pytest.mark.anyio
@pytest.mark.parametrize("length", [1, 100])
async def test_a_scan_over_the_limit_does_not_wait_for_the_budget(tmp_path: Any, length: int) -> None:
    rows_index = FakeRowsIndex()

    def rows_index_of(split: str, **_: Any) -> FakeRowsIndex:
        return TooBigScanRowsIndex() if split == "too-big" else rows_index

    with (
        patch.object(rows, "RowsIndex", rows_index_of),
        patch.object(rows, "auth_check", no_auth_check),
        patch.object(rows, "QUERY_SLOT_WAIT_SECONDS", 0.05),
    ):
        rows_endpoint = endpoint(tmp_path, max_concurrent_queries=1, max_age_long=120, max_age_short=10)
        busy, too_big = await asyncio.gather(
            rows_endpoint(request()), rows_endpoint(request(split="too-big", length=length))
        )

    assert busy.status_code == HTTPStatus.OK
    assert too_big.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert too_big.headers["X-Error-Code"] == "TooBigContentError"
    assert too_big.headers["Cache-Control"] == "max-age=120"


def no_parquet_metadata(**_: Any) -> FakeRowsIndex:
    raise CachedArtifactNotFoundError(kind="config-parquet-metadata", dataset="ds", config="default", split=None)


@pytest.mark.anyio
async def test_a_cyberharem_dataset_without_cache_is_not_found_and_not_backfilled(tmp_path: Any) -> None:
    with (
        patch.object(rows, "RowsIndex", no_parquet_metadata),
        patch.object(rows, "auth_check", no_auth_check),
        patch("libapi.utils.update_dataset") as update_dataset,
    ):
        response = await endpoint(tmp_path)(request(dataset="CyberHarem/ds"))

    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.headers["X-Error-Code"] == "ResponseNotFound"
    update_dataset.assert_not_called()


@pytest.mark.anyio
async def test_an_unsupported_dataset_without_cache_gets_its_error(tmp_path: Any) -> None:
    with (
        patch.object(rows, "RowsIndex", no_parquet_metadata),
        patch.object(rows, "auth_check", no_auth_check),
        patch(
            "libapi.utils.update_dataset", side_effect=NotSupportedTagNFAAError("Not supported: dataset tagged NFAA.")
        ),
    ):
        response = await endpoint(tmp_path)(request())

    assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
    assert response.headers["X-Error-Code"] == "NotSupportedTagNFAAError"
