# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

from typing import Any

import pytest
from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.resources import MongoResource
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError
from mongodb_migration.migrations._20261206150000_cache_retry_network_errors_of_parquet_conversion import (
    MigrationCacheRetryNetworkErrorsOfParquetConversion,
)


def entry(dataset: str, kind: str, error_code: str, details: dict[str, Any], error: str = "error") -> dict[str, Any]:
    return {
        "kind": kind,
        "dataset": dataset,
        "http_status": 500,
        "error_code": error_code,
        "content": {"error": error},
        "details": details,
        "failed_runs": 3,
    }


def test_cache_retry_network_errors_of_parquet_conversion(mongo_host: str) -> None:
    with MongoResource(
        database="test_cache_retry_network_errors_of_parquet_conversion", host=mongo_host, mongoengine_alias="cache"
    ):
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        collection.insert_many(
            [
                entry("dns", "config-parquet-and-info", "UnexpectedError", {"cause_exception": "ConnectionError"}),
                entry(
                    "timeout",
                    "config-parquet-and-info",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: timed out",
                ),
                entry(
                    "503",
                    "config-parquet-metadata",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: Server error '503 Service Unavailable' for url",
                ),
                entry(
                    "404",
                    "config-parquet-metadata",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: 404 Client Error: Not Found for url",
                ),
                entry(
                    "webdataset",
                    "config-parquet-and-info",
                    "UnexpectedError",
                    {"cause_exception": "ValueError"},
                    error="The TAR archives of the dataset should be in WebDataset format",
                ),
                entry(
                    "copied",
                    "config-parquet-metadata",
                    "UnexpectedError",
                    {"cause_exception": "ConnectionError", "copied_from_artifact": {"kind": "config-parquet"}},
                ),
                entry("other-kind", "split-first-rows", "UnexpectedError", {"cause_exception": "ConnectionError"}),
            ]
        )

        migration = MigrationCacheRetryNetworkErrorsOfParquetConversion(
            version="20261206150000", description="retry the network errors of the parquet conversion"
        )
        migration.up()
        migration.validate()

        error_codes = {document["dataset"]: document["error_code"] for document in collection.find()}
        assert error_codes == {
            "dns": "HfHubError",
            "timeout": "HfHubError",
            "503": "HfHubError",
            "404": "FileSystemError",
            "webdataset": "UnexpectedError",
            "copied": "UnexpectedError",
            "other-kind": "UnexpectedError",
        }
        assert collection.find_one({"dataset": "dns"})["failed_runs"] == 0  # type: ignore[index]

        with pytest.raises(IrreversibleMigrationError):
            migration.down()

        collection.drop()
