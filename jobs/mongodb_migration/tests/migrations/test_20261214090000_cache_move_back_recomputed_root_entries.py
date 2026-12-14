# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

from datetime import datetime, timedelta
from typing import Any, Optional

import pytest
from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.resources import MongoResource
from mongoengine.connection import get_db

from mongodb_migration.migration import IrreversibleMigrationError
from mongodb_migration.migrations._20261214090000_cache_move_back_recomputed_root_entries import (
    MigrationCacheMoveBackRecomputedRootEntries,
)

START = datetime(2026, 12, 1)


def at(hours: int) -> datetime:
    return START + timedelta(hours=hours)


def entry(
    dataset: str,
    kind: str,
    updated_at: datetime,
    config: Optional[str] = None,
    http_status: int = 200,
    revision: str = "revision",
    content: Optional[dict[str, Any]] = None,
    details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "dataset": dataset,
        "config": config,
        "split": None,
        "http_status": http_status,
        "content": content or {},
        "details": details,
        "dataset_git_revision": revision,
        "updated_at": updated_at,
    }


def config_names(dataset: str, updated_at: datetime, configs: list[str], **kwargs: Any) -> dict[str, Any]:
    content = {"config_names": [{"dataset": dataset, "config": config} for config in configs]}
    return entry(dataset, "dataset-config-names", updated_at, content=content, **kwargs)


def test_cache_move_back_recomputed_root_entries(mongo_host: str) -> None:
    with MongoResource(
        database="test_cache_move_back_recomputed_root_entries", host=mongo_host, mongoengine_alias="cache"
    ):
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        collection.drop()
        collection.insert_many(
            [
                # dataset-config-names and dataset-init computed again with the same content
                entry("recomputed", "dataset-init", at(10)),
                config_names("recomputed", at(10), ["a", "b"]),
                entry("recomputed", "config-parquet-and-info", at(2), config="a"),
                entry("recomputed", "config-parquet-and-info", at(3), config="b"),
                entry("recomputed", "config-split-names", at(1), config="a", revision="previous_revision"),
                entry("recomputed", "dataset-filetypes", at(4)),
                # a config of the children is not in dataset-config-names anymore: only dataset-init moves back
                entry("other_configs", "dataset-init", at(10)),
                config_names("other_configs", at(10), ["a"]),
                entry("other_configs", "config-parquet-and-info", at(2), config="removed"),
                entry("other_configs", "dataset-filetypes", at(4)),
                # a child copies a previous error of dataset-config-names: it must be computed again
                entry("copied_error", "dataset-init", at(10)),
                config_names("copied_error", at(10), ["a"]),
                entry(
                    "copied_error",
                    "config-parquet-and-info",
                    at(2),
                    config="a",
                    http_status=500,
                    details={"copied_from_artifact": {"kind": "dataset-config-names"}},
                ),
                entry("copied_error", "dataset-filetypes", at(12)),
                # dataset-init is an error
                entry("init_error", "dataset-init", at(10), http_status=501),
                config_names("init_error", at(10), ["a"]),
                entry("init_error", "config-parquet-and-info", at(2), config="a"),
            ]
        )

        migration = MigrationCacheMoveBackRecomputedRootEntries(
            version="20261214090000",
            description="move back the update time of the recomputed dataset-init and dataset-config-names entries",
        )
        migration.up()

        updated_at = {
            (document["dataset"], document["kind"]): document["updated_at"]
            for document in collection.find({"kind": {"$in": ["dataset-init", "dataset-config-names"]}})
        }
        assert updated_at == {
            ("recomputed", "dataset-init"): at(2),
            ("recomputed", "dataset-config-names"): at(2),
            ("other_configs", "dataset-init"): at(4),
            ("other_configs", "dataset-config-names"): at(10),
            ("copied_error", "dataset-init"): at(10),
            ("copied_error", "dataset-config-names"): at(10),
            ("init_error", "dataset-init"): at(10),
            ("init_error", "dataset-config-names"): at(10),
        }

        migration.validate()

        with pytest.raises(IrreversibleMigrationError):
            migration.down()

        collection.drop()
