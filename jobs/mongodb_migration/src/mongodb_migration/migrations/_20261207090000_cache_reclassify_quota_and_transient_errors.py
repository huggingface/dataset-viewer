# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging
from typing import Any

from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError, Migration

STORAGE_QUOTA_MESSAGE = (
    "The parquet files could not be uploaded: the owner of the dataset has no storage left on the Hub."
)
# the Hub answers 403 on the LFS batch when the owner has no storage left. The steps after the parquet conversion
# copy the error, with its cause.
STORAGE_QUOTA_FILTER = {
    "http_status": 500,
    "error_code": "CreateCommitError",
    "details.cause_message": {"$regex": "403 Forbidden"},
}
# the old network errors of the parquet conversion, without a cause
FILE_SYSTEM_NETWORK_FILTER = {
    "kind": {"$in": ["config-parquet-and-info", "config-parquet-metadata"]},
    "http_status": 500,
    "error_code": "FileSystemError",
    "details.copied_from_artifact": {"$exists": False},
    "content.error": {
        "$regex": r"Server disconnected|Connection broken|429 Client Error|Too Many Requests|5\d\d, message="
    },
}
# libviewer: the temporary errors, the 429 answers, and the 307 answers of the old name of a renamed dataset (the
# backfill deletes the old name)
LIBVIEWER_FILTER = {
    "kind": "config-parquet-metadata",
    "http_status": 500,
    "error_code": "UnexpectedError",
    "details.cause_exception": "PyDatasetError",
    "details.copied_from_artifact": {"$exists": False},
    "details.cause_message": {"$regex": r"Unexpected \(temporary\)|status: (429|307)\b"},
}
RETRY_UPDATE = {"$set": {"error_code": "HfHubError", "failed_runs": 0}}


# connection already occurred in the main.py (caveat: we use globals)
class MigrationCacheReclassifyQuotaAndTransientErrors(Migration):
    def _updates(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        return [
            (
                STORAGE_QUOTA_FILTER,
                {
                    "$set": {
                        "error_code": "StorageQuotaExceededError",
                        "http_status": 501,
                        "content.error": STORAGE_QUOTA_MESSAGE,
                        "details.error": STORAGE_QUOTA_MESSAGE,
                    }
                },
            ),
            (FILE_SYSTEM_NETWORK_FILTER, RETRY_UPDATE),
            (LIBVIEWER_FILTER, RETRY_UPDATE),
        ]

    def up(self) -> None:
        # as CreateCommitError, the storage quota errors are retried 30 times; as FileSystemError or UnexpectedError,
        # the transient errors are never retried
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        for filter, update in self._updates():
            result = collection.update_many(filter, update)
            logging.info(f"{result.modified_count} cache entries set to {update['$set']['error_code']}")

    def down(self) -> None:
        raise IrreversibleMigrationError("The previous error codes are not kept")

    def validate(self) -> None:
        logging.info("Check that no storage quota error or transient error is left with its old error code")
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        for filter, _ in self._updates():
            if collection.count_documents(filter, limit=1):
                raise ValueError(f"Some cache entries still match {filter}")
