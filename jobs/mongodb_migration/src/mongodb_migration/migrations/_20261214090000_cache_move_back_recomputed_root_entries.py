# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging
from collections import defaultdict
from datetime import datetime
from itertools import batched, islice
from typing import Any, Optional

from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.utils import get_datetime
from mongoengine.connection import get_db
from pymongo import UpdateOne
from pymongo.collection import Collection

from mongodb_migration.migration import IrreversibleMigrationError, Migration

INIT_KIND = "dataset-init"
CONFIG_NAMES_KIND = "dataset-config-names"
CHILD_KINDS_BY_PARENT_KIND = {
    INIT_KIND: [CONFIG_NAMES_KIND, "dataset-filetypes"],
    CONFIG_NAMES_KIND: [
        "config-parquet-and-info",
        "config-split-names",
        "dataset-parquet",
        "dataset-info",
        "dataset-size",
        "dataset-split-names",
        "dataset-is-valid",
        "dataset-opt-in-out-urls-count",
    ],
}
# the configs of these children are the ones of the content of dataset-config-names they were computed from
CONFIG_CHILD_KINDS = ["config-parquet-and-info", "config-split-names"]
KINDS = [INIT_KIND, *CHILD_KINDS_BY_PARENT_KIND[INIT_KIND], *CHILD_KINDS_BY_PARENT_KIND[CONFIG_NAMES_KIND]]
# the backfill computed the roots again since the end of November
RECOMPUTED_SINCE = datetime(2026, 11, 15)
BATCH_SIZE = 500
NUM_BATCHES_TO_VALIDATE = 10


def get_update_time(
    parent_entry: dict[str, Any], entries_by_kind: dict[str, list[dict[str, Any]]]
) -> Optional[datetime]:
    """Returns the update time of the oldest child of the revision, or None if a child copies an error of the parent:
    it was computed from a previous content, and must be computed again."""
    update_time: datetime = parent_entry["updated_at"]
    for kind in CHILD_KINDS_BY_PARENT_KIND[parent_entry["kind"]]:
        for entry in entries_by_kind[kind]:
            if entry["dataset_git_revision"] != parent_entry["dataset_git_revision"]:
                continue
            if (entry.get("details") or {}).get("copied_from_artifact", {}).get("kind") == parent_entry["kind"]:
                return None
            update_time = min(update_time, entry["updated_at"])
    return update_time


def get_config_names(entry: dict[str, Any]) -> set[str]:
    return {item["config"] for item in (entry.get("content") or {}).get("config_names", [])}


def get_updates(
    collection: Collection, datasets: list[str], updated_before: Optional[datetime] = None
) -> list[UpdateOne]:
    entries_by_kind_by_dataset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for entry in collection.find(
        {"kind": {"$in": KINDS}, "dataset": {"$in": datasets}},
        {
            "kind": 1,
            "dataset": 1,
            "config": 1,
            "updated_at": 1,
            "dataset_git_revision": 1,
            "http_status": 1,
            "details.copied_from_artifact.kind": 1,
            "content.config_names.config": 1,
        },
    ):
        entries_by_kind_by_dataset[entry["dataset"]][entry["kind"]].append(entry)
    updates = []
    if updated_before is not None:
        for dataset in collection.distinct(
            "dataset", {"kind": {"$in": KINDS}, "dataset": {"$in": datasets}, "updated_at": {"$gte": updated_before}}
        ):
            entries_by_kind_by_dataset.pop(dataset, None)
    for entries_by_kind in entries_by_kind_by_dataset.values():
        if len(entries_by_kind[INIT_KIND]) != 1 or len(entries_by_kind[CONFIG_NAMES_KIND]) != 1:
            continue
        init_entry = entries_by_kind[INIT_KIND][0]
        config_names_entry = entries_by_kind[CONFIG_NAMES_KIND][0]
        revision = init_entry["dataset_git_revision"]
        if (
            init_entry["http_status"] != 200
            or config_names_entry["http_status"] != 200
            or config_names_entry["dataset_git_revision"] != revision
        ):
            continue
        new_update_times = {}
        # a recompute at the same revision with another list of configs changes the children
        config_names = get_config_names(config_names_entry)
        if all(
            entry["config"] in config_names
            for kind in CONFIG_CHILD_KINDS
            for entry in entries_by_kind[kind]
            if entry["dataset_git_revision"] == revision
        ):
            config_names_update_time = get_update_time(config_names_entry, entries_by_kind)
            if config_names_update_time is not None:
                new_update_times[CONFIG_NAMES_KIND] = config_names_update_time
                # dataset-init is the parent of dataset-config-names: it must not be after its new update time
                entries_by_kind[CONFIG_NAMES_KIND] = [{**config_names_entry, "updated_at": config_names_update_time}]
        init_update_time = get_update_time(init_entry, entries_by_kind)
        if init_update_time is not None:
            new_update_times[INIT_KIND] = init_update_time
        for entry in [config_names_entry, init_entry]:
            update_time = new_update_times.get(entry["kind"])
            if update_time is not None and update_time < entry["updated_at"]:
                updates.append(
                    UpdateOne(
                        # a worker can save the entry again during the migration
                        {"_id": entry["_id"], "updated_at": entry["updated_at"]},
                        {"$set": {"updated_at": update_time}},
                    )
                )
    return updates


def find_datasets(collection: Collection) -> list[str]:
    datasets = {
        entry["dataset"]
        for entry in collection.find(
            {"kind": {"$in": [INIT_KIND, CONFIG_NAMES_KIND]}, "updated_at": {"$gte": RECOMPUTED_SINCE}},
            {"dataset": 1},
            batch_size=10_000,
        )
    }
    return sorted(datasets)


# connection already occurred in the main.py (caveat: we use globals)
class MigrationCacheMoveBackRecomputedRootEntries(Migration):
    started_at: Optional[datetime] = None

    def up(self) -> None:
        # the backfill computed dataset-init and dataset-config-names again at the same revision (see the migration
        # 20261212100000), with the same content: their children looked outdated, and the backfill kept their jobs
        logging.info(
            "Move back the update time of dataset-init and dataset-config-names to the one of their oldest child"
        )
        self.started_at = get_datetime()
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        num_updated = 0
        datasets_to_check = find_datasets(collection)
        logging.info(f"{len(datasets_to_check)} datasets to check")
        for num_batches, datasets in enumerate(batched(datasets_to_check, BATCH_SIZE), start=1):
            updates = get_updates(collection, list(datasets))
            if updates:
                num_updated += collection.bulk_write(updates, ordered=False).modified_count
            if num_batches % 100 == 0:
                logging.info(f"{num_batches * BATCH_SIZE} datasets checked, {num_updated} entries updated")
        logging.info(f"{num_updated} dataset-init and dataset-config-names entries updated")

    def down(self) -> None:
        raise IrreversibleMigrationError("The previous update times are not kept")

    def validate(self) -> None:
        # the workers save new entries during the migration: only check the datasets they didn't change
        logging.info("Check that the first dataset-init and dataset-config-names entries are not after their children")
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        for datasets in batched(islice(find_datasets(collection), NUM_BATCHES_TO_VALIDATE * BATCH_SIZE), BATCH_SIZE):
            if get_updates(collection, list(datasets), updated_before=self.started_at):
                raise ValueError("Some dataset-init or dataset-config-names entries are still after their children")
