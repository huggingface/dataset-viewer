# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging

from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError, Migration

KINDS = ["config-parquet-and-info", "config-parquet-metadata"]
ERROR_CODES = ["UnexpectedError", "FileSystemError"]
NETWORK_EXCEPTIONS = [
    "ConnectionError",
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectError",
    "ReadTimeoutError",
    "RemoteDisconnected",
    "ChunkedEncodingError",
    "TimeoutError",
    "ClientConnectorError",
    "ServerDisconnectedError",
    "ClientPayloadError",
]
NETWORK_MESSAGE_PATTERN = (
    r"timed out|Max retries exceeded|Connection aborted"
    r"|Server Error: (Internal Server Error|Bad Gateway|Service Unavailable|Gateway Time-out)|\(temporary\)"
)
FILTER = {
    "kind": {"$in": KINDS},
    "http_status": 500,
    "error_code": {"$in": ERROR_CODES},
    "details.copied_from_artifact": {"$exists": False},
    "$or": [
        {"details.cause_exception": {"$in": NETWORK_EXCEPTIONS}},
        {"details.cause_message": {"$regex": NETWORK_MESSAGE_PATTERN}},
        {"content.error": {"$regex": NETWORK_MESSAGE_PATTERN}},
    ],
}


# connection already occurred in the main.py (caveat: we use globals)
class MigrationCacheRetryNetworkErrorsOfParquetConversion(Migration):
    def up(self) -> None:
        # The workers cached these network errors as permanent ones: as HfHubError, the backfill-retryable-errors cron
        # computes them again
        logging.info("Set the network errors of the parquet conversion as HfHubError, to be retried")
        result = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES].update_many(
            FILTER, {"$set": {"error_code": "HfHubError", "failed_runs": 0}}
        )
        logging.info(f"{result.modified_count} cache entries will be retried")

    def down(self) -> None:
        raise IrreversibleMigrationError("The previous error codes are not kept")

    def validate(self) -> None:
        logging.info("Check that no network error of the parquet conversion is cached as a permanent error")
        if get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES].count_documents(FILTER, limit=1):
            raise ValueError("Some network errors of the parquet conversion are still cached as permanent errors")
