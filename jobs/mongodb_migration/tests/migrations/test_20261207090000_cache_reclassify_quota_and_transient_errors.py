# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

from typing import Any

import pytest
from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.resources import MongoResource
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError
from mongodb_migration.migrations._20261207090000_cache_reclassify_quota_and_transient_errors import (
    STORAGE_QUOTA_MESSAGE,
    MigrationCacheReclassifyQuotaAndTransientErrors,
)

LIBVIEWER_ERROR = (
    "External: Generic Unexpected error: Unexpected ({}) at stat, context: {{ response: Parts {{ status: {}"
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


def test_cache_reclassify_quota_and_transient_errors(mongo_host: str) -> None:
    with MongoResource(
        database="test_cache_reclassify_quota_and_transient_errors", host=mongo_host, mongoengine_alias="cache"
    ):
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        quota = {
            "cause_exception": "HfHubHTTPError",
            "cause_message": "(Request ID: x)\n\n403 Forbidden: You have exceeded your public storage space.",
        }
        collection.insert_many(
            [
                entry("quota", "config-parquet-and-info", "CreateCommitError", quota),
                entry(
                    "quota",
                    "config-parquet-metadata",
                    "CreateCommitError",
                    {**quota, "copied_from_artifact": {"kind": "config-parquet"}},
                ),
                entry(
                    "commit-500",
                    "config-parquet-and-info",
                    "CreateCommitError",
                    {"cause_exception": "HfHubHTTPError", "cause_message": "Server error '500 Internal Server Error'"},
                ),
                entry(
                    "bad-gateway",
                    "config-parquet-and-info",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: 502, message='Bad Gateway', url=URL('x')",
                ),
                entry(
                    "disconnected",
                    "config-parquet-and-info",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: Server disconnected without sending a response.",
                ),
                entry(
                    "magic-bytes",
                    "config-parquet-and-info",
                    "FileSystemError",
                    {},
                    error="Could not read the parquet files: Parquet magic bytes not found in footer.",
                ),
                entry(
                    "libviewer-429",
                    "config-parquet-metadata",
                    "UnexpectedError",
                    {"cause_exception": "PyDatasetError", "cause_message": LIBVIEWER_ERROR.format("permanent", 429)},
                ),
                entry(
                    "renamed",
                    "config-parquet-metadata",
                    "UnexpectedError",
                    {"cause_exception": "PyDatasetError", "cause_message": LIBVIEWER_ERROR.format("permanent", 307)},
                ),
                entry(
                    "libviewer-503",
                    "config-parquet-metadata",
                    "UnexpectedError",
                    {"cause_exception": "PyDatasetError", "cause_message": LIBVIEWER_ERROR.format("temporary", 503)},
                ),
                entry(
                    "libviewer-400",
                    "config-parquet-metadata",
                    "UnexpectedError",
                    {"cause_exception": "PyDatasetError", "cause_message": LIBVIEWER_ERROR.format("permanent", 400)},
                ),
            ]
        )

        migration = MigrationCacheReclassifyQuotaAndTransientErrors(
            version="20261207090000",
            description="set the storage quota errors as not retried, and retry the transient errors",
        )
        migration.up()
        migration.validate()

        error_codes = {
            (document["dataset"], document["kind"]): (document["error_code"], document["http_status"])
            for document in collection.find()
        }
        assert error_codes == {
            ("quota", "config-parquet-and-info"): ("StorageQuotaExceededError", 501),
            ("quota", "config-parquet-metadata"): ("StorageQuotaExceededError", 501),
            ("commit-500", "config-parquet-and-info"): ("CreateCommitError", 500),
            ("bad-gateway", "config-parquet-and-info"): ("HfHubError", 500),
            ("disconnected", "config-parquet-and-info"): ("HfHubError", 500),
            ("magic-bytes", "config-parquet-and-info"): ("FileSystemError", 500),
            ("libviewer-429", "config-parquet-metadata"): ("HfHubError", 500),
            ("renamed", "config-parquet-metadata"): ("HfHubError", 500),
            ("libviewer-503", "config-parquet-metadata"): ("HfHubError", 500),
            ("libviewer-400", "config-parquet-metadata"): ("UnexpectedError", 500),
        }
        quota_entry = collection.find_one({"dataset": "quota", "kind": "config-parquet-metadata"})
        assert quota_entry["content"] == {"error": STORAGE_QUOTA_MESSAGE}  # type: ignore[index]
        assert quota_entry["details"]["copied_from_artifact"] == {"kind": "config-parquet"}  # type: ignore[index]
        assert collection.find_one({"dataset": "libviewer-429"})["failed_runs"] == 0  # type: ignore[index]

        with pytest.raises(IrreversibleMigrationError):
            migration.down()

        collection.drop()
