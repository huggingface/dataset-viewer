# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging

from libcommon.constants import QUEUE_COLLECTION_JOBS, QUEUE_MONGOENGINE_ALIAS
from libcommon.queue.jobs import NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX
from mongoengine.connection import get_db

from mongodb_migration.migration import Migration

INDEX_KEYS = [
    ("priority", 1),
    ("status", 1),
    ("worker_size", 1),
    ("type", 1),
    ("namespace", 1),
    ("created_at", 1),
    ("dataset", 1),
]


# connection already occurred in the main.py (caveat: we use globals)
class MigrationQueueAddNextWaitingPreviewJobIndex(Migration):
    def up(self) -> None:
        # The workers hint this index by name as soon as they restart: build it here, before them. It can be created by
        # hand before the deploy, then it's skipped. ensure_indexes() in the workers sees the same name and keys and
        # does nothing.
        collection = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS]
        if NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX in collection.index_information():
            logging.info(f"The {NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX} index already exists on the jobs")
            return
        logging.info(f"Create the {NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX} index on the jobs")
        collection.create_index(INDEX_KEYS, name=NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX)

    def down(self) -> None:
        logging.info(f"Remove the {NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX} index from the jobs")
        collection = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS]
        if NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX in collection.index_information():
            collection.drop_index(NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX)

    def validate(self) -> None:
        logging.info(f"Check that the {NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX} index exists on the jobs")
        indexes = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS].index_information()
        index = indexes.get(NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX)
        if index is None or index["key"] != INDEX_KEYS:
            raise ValueError(f"the {NEXT_WAITING_PREVIEW_JOB_BY_NAMESPACE_INDEX} index is missing or differs: {index}")
