# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging

from libcommon.constants import (
    QUEUE_COLLECTION_JOBS,
    QUEUE_MONGOENGINE_ALIAS,
    QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS,
    QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME,
)
from mongoengine.connection import get_db

from mongodb_migration.migration import Migration


# connection already occurred in the main.py (caveat: we use globals)
class MigrationQueueAddNextWaitingPreviewJobIndex(Migration):
    def up(self) -> None:
        # The workers hint this index by name as soon as they restart: build it here, before them. It can be created by
        # hand before the deploy, then it's skipped. ensure_indexes() in the workers sees the same name and keys and
        # does nothing.
        collection = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS]
        if QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME in collection.index_information():
            logging.info(f"The {QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME} index already exists on the jobs")
            return
        logging.info(f"Create the {QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME} index on the jobs")
        collection.create_index(
            [(field, 1) for field in QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS],
            name=QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME,
        )

    def down(self) -> None:
        logging.info(f"Remove the {QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME} index from the jobs")
        collection = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS]
        if QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME in collection.index_information():
            collection.drop_index(QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME)

    def validate(self) -> None:
        logging.info(f"Check that the {QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME} index exists on the jobs")
        indexes = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS].index_information()
        index = indexes.get(QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME)
        if index is None or index["key"] != [(field, 1) for field in QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS]:
            raise ValueError(f"the {QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME} index is missing or differs: {index}")
