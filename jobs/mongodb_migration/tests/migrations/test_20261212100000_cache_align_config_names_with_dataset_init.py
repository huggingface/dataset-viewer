# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

from datetime import datetime, timedelta
from typing import Any

import pytest
from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.resources import MongoResource
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError
from mongodb_migration.migrations._20261212100000_cache_align_config_names_with_dataset_init import (
    MigrationCacheAlignConfigNamesWithDatasetInit,
)

PARENT_UPDATED_AT = datetime(2026, 12, 1, 12, 0, 0)


def entry(dataset: str, kind: str, updated_at: datetime, revision: str = "revision") -> dict[str, Any]:
    return {
        "kind": kind,
        "dataset": dataset,
        "config": None,
        "split": None,
        "http_status": 200,
        "content": {},
        "dataset_git_revision": revision,
        "updated_at": updated_at,
    }


def test_cache_align_config_names_with_dataset_init(mongo_host: str) -> None:
    with MongoResource(
        database="test_cache_align_config_names_with_dataset_init", host=mongo_host, mongoengine_alias="cache"
    ):
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        datasets = ["shortcut", "recomputed_later", "other_revision", "newer", "no_parent"]
        collection.insert_many(
            [entry(dataset, "dataset-init", PARENT_UPDATED_AT) for dataset in datasets if dataset != "no_parent"]
            + [
                entry("shortcut", "dataset-config-names", PARENT_UPDATED_AT - timedelta(milliseconds=15)),
                entry("recomputed_later", "dataset-config-names", PARENT_UPDATED_AT - timedelta(minutes=1)),
                entry(
                    "other_revision",
                    "dataset-config-names",
                    PARENT_UPDATED_AT - timedelta(milliseconds=15),
                    revision="previous_revision",
                ),
                entry("newer", "dataset-config-names", PARENT_UPDATED_AT + timedelta(minutes=1)),
                entry("no_parent", "dataset-config-names", PARENT_UPDATED_AT - timedelta(milliseconds=15)),
            ]
        )

        migration = MigrationCacheAlignConfigNamesWithDatasetInit(
            version="20261212100000",
            description="give the dataset-config-names shortcut entries the update time of their dataset-init entry",
        )
        migration.up()

        updated_at = {
            document["dataset"]: document["updated_at"]
            for document in collection.find({"kind": "dataset-config-names"})
        }
        assert updated_at == {
            "shortcut": PARENT_UPDATED_AT,
            "recomputed_later": PARENT_UPDATED_AT - timedelta(minutes=1),
            "other_revision": PARENT_UPDATED_AT - timedelta(milliseconds=15),
            "newer": PARENT_UPDATED_AT + timedelta(minutes=1),
            "no_parent": PARENT_UPDATED_AT - timedelta(milliseconds=15),
        }

        migration.validate()

        with pytest.raises(IrreversibleMigrationError):
            migration.down()

        collection.drop()
