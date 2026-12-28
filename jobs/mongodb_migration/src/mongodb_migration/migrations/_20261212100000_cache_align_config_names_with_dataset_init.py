# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging
from collections.abc import Iterable
from datetime import datetime, timedelta
from itertools import batched, islice
from typing import Any, Optional

from libcommon.constants import CACHE_COLLECTION_RESPONSES, CACHE_MONGOENGINE_ALIAS
from libcommon.utils import get_datetime
from mongoengine.connection import get_db
from pymongo import UpdateOne
from pymongo.collection import Collection

from mongodb_migration.migration import IrreversibleMigrationError, Migration

PARENT_KIND = "dataset-init"
SHORTCUT_KIND = "dataset-config-names"
# the worker saves the shortcut entry right before the entry of its job
MAX_GAP = timedelta(seconds=10)
BATCH_SIZE = 1_000
NUM_BATCHES_TO_VALIDATE = 10


def get_updates(
    collection: Collection,
    parent_entries: Iterable[dict[str, Any]],
    updated_before: Optional[datetime] = None,
) -> list[UpdateOne]:
    parent_entries_by_dataset = {parent_entry["dataset"]: parent_entry for parent_entry in parent_entries}
    query: dict[str, Any] = {"kind": SHORTCUT_KIND, "dataset": {"$in": list(parent_entries_by_dataset)}}
    if updated_before is not None:
        query["updated_at"] = {"$lt": updated_before}
    updates = []
    for entry in collection.find(query, {"dataset": 1, "updated_at": 1, "dataset_git_revision": 1}):
        parent_entry = parent_entries_by_dataset[entry["dataset"]]
        if (
            entry["dataset_git_revision"] == parent_entry["dataset_git_revision"]
            and timedelta(0) < parent_entry["updated_at"] - entry["updated_at"] <= MAX_GAP
        ):
            updates.append(UpdateOne({"_id": entry["_id"]}, {"$set": {"updated_at": parent_entry["updated_at"]}}))
    return updates


def find_parent_entries(collection: Collection) -> Iterable[dict[str, Any]]:
    return collection.find(
        {"kind": PARENT_KIND}, {"dataset": 1, "updated_at": 1, "dataset_git_revision": 1}, batch_size=BATCH_SIZE
    ).sort("_id", 1)


# connection already occurred in the main.py (caveat: we use globals)
class MigrationCacheAlignConfigNamesWithDatasetInit(Migration):
    started_at: Optional[datetime] = None

    def up(self) -> None:
        # dataset-init saved its dataset-config-names shortcut entry a few milliseconds before its own entry: the
        # backfill saw dataset-config-names as outdated by its parent, and computed it again, then all its children
        logging.info("Give the dataset-config-names shortcut entries the update time of their dataset-init entry")
        self.started_at = get_datetime()
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        num_updated = 0
        for num_batches, parent_entries in enumerate(batched(find_parent_entries(collection), BATCH_SIZE), start=1):
            updates = get_updates(collection, parent_entries)
            if updates:
                num_updated += collection.bulk_write(updates, ordered=False).modified_count
            if num_batches % 100 == 0:
                logging.info(f"{num_batches * BATCH_SIZE} dataset-init entries checked, {num_updated} entries updated")
        logging.info(f"{num_updated} dataset-config-names entries updated")

    def down(self) -> None:
        raise IrreversibleMigrationError("The previous update times are not kept")

    def validate(self) -> None:
        # the workers still running the previous version can save new misaligned entries during the migration
        logging.info("Check that the first dataset-config-names entries are not older than their dataset-init entry")
        collection = get_db(CACHE_MONGOENGINE_ALIAS)[CACHE_COLLECTION_RESPONSES]
        parent_entries = islice(find_parent_entries(collection), NUM_BATCHES_TO_VALIDATE * BATCH_SIZE)
        for batch in batched(parent_entries, BATCH_SIZE):
            if get_updates(collection, batch, updated_before=self.started_at):
                raise ValueError("Some dataset-config-names entries are still older than their dataset-init entry")
