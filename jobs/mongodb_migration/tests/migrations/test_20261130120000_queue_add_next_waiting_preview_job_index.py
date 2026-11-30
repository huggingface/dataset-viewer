# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import pytest
from libcommon.constants import (
    QUEUE_COLLECTION_JOBS,
    QUEUE_MONGOENGINE_ALIAS,
    QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME,
)
from libcommon.resources import MongoResource
from mongoengine.connection import get_db

from mongodb_migration.migrations._20261130120000_queue_add_next_waiting_preview_job_index import (
    MigrationQueueAddNextWaitingPreviewJobIndex,
)


def test_queue_add_next_waiting_preview_job_index(mongo_host: str) -> None:
    with MongoResource(
        database="test_queue_add_next_waiting_preview_job_index", host=mongo_host, mongoengine_alias="queue"
    ):
        collection = get_db(QUEUE_MONGOENGINE_ALIAS)[QUEUE_COLLECTION_JOBS]
        collection.insert_one({"type": "dataset-init", "status": "waiting"})

        migration = MigrationQueueAddNextWaitingPreviewJobIndex(
            version="20261130120000", description="add the next waiting preview job index"
        )
        migration.up()
        migration.validate()
        assert collection.index_information()[QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME]["key"] == [
            ("priority", 1),
            ("status", 1),
            ("worker_size", 1),
            ("type", 1),
            ("namespace", 1),
            ("created_at", 1),
            ("dataset", 1),
        ]

        # the index is created by hand before the deploy: the migration skips it
        migration.up()
        migration.validate()

        migration.down()
        assert QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME not in collection.index_information()
        with pytest.raises(ValueError):
            migration.validate()

        collection.drop()
