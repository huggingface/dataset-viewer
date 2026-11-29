# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio

import pytest
from libcommon.resources import CacheMongoResource
from motor.motor_asyncio import AsyncIOMotorClient

from sse_api.constants import HUB_CACHE_KIND
from sse_api.watcher import HubCacheChangedEvent, HubCacheWatcher

COLLECTION = "test_watcher"


async def wait_for_dataset(event: HubCacheChangedEvent, dataset: str) -> None:
    while True:
        value = await asyncio.wait_for(event.wait_value(), timeout=10)
        event.clear()
        if value is not None and value.dataset == dataset:
            return


@pytest.mark.asyncio
async def test_the_watcher_follows_the_collection_after_it_is_dropped(
    cache_mongo_resource: CacheMongoResource, cache_mongo_host: str
) -> None:
    client: AsyncIOMotorClient = AsyncIOMotorClient(host=cache_mongo_host)
    database = client[cache_mongo_resource.database]
    await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})
    watcher = HubCacheWatcher(client=client, db_name=cache_mongo_resource.database, collection_name=COLLECTION)
    await watcher.start_watching()
    _, event = watcher.subscribe()
    event.clear()
    try:
        document = {"kind": HUB_CACHE_KIND, "content": {}, "http_status": 200}
        await database[COLLECTION].insert_one({**document, "dataset": "before"})
        await wait_for_dataset(event, "before")

        # the tests and the cache maintenance drop the collection: the change stream gets an invalidate event
        await database.drop_collection(COLLECTION)
        await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})
        await database[COLLECTION].insert_one({**document, "dataset": "after"})
        await wait_for_dataset(event, "after")
    finally:
        await watcher.stop_watching()
        await database.drop_collection(COLLECTION)
        client.close()


@pytest.mark.asyncio
async def test_the_watcher_follows_the_collection_dropped_before_its_first_change(
    cache_mongo_resource: CacheMongoResource, cache_mongo_host: str
) -> None:
    client: AsyncIOMotorClient = AsyncIOMotorClient(host=cache_mongo_host)
    database = client[cache_mongo_resource.database]
    await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})
    watcher = HubCacheWatcher(client=client, db_name=cache_mongo_resource.database, collection_name=COLLECTION)
    await watcher.start_watching()
    _, event = watcher.subscribe()
    event.clear()
    try:
        # the stream gets the invalidate event before any change
        await database.drop_collection(COLLECTION)
        await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})
        document = {"kind": HUB_CACHE_KIND, "content": {}, "http_status": 200, "dataset": "after"}
        await database[COLLECTION].insert_one(document)
        await wait_for_dataset(event, "after")
        assert not watcher._watch_task.done()
    finally:
        await watcher.stop_watching()
        await database.drop_collection(COLLECTION)
        client.close()
