# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any, Optional

import pytest
import pytest_asyncio
from libcommon.resources import CacheMongoResource
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from sse_api.constants import HUB_CACHE_KIND
from sse_api.watcher import HubCacheSubscription, HubCacheWatcher

COLLECTION = "test_watcher"
CONTENT: Mapping[str, Any] = {}
DOCUMENT = {"kind": HUB_CACHE_KIND, "content": CONTENT, "http_status": 200}


async def recreate_collection(database: AsyncIOMotorDatabase) -> None:
    # the tests drop the collection: the change stream gets an invalidate event
    await database.drop_collection(COLLECTION)
    await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})


@pytest_asyncio.fixture(scope="function")
async def watched_collection(
    cache_mongo_resource: CacheMongoResource, cache_mongo_host: str
) -> AsyncIterator[tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription]]:
    client: AsyncIOMotorClient = AsyncIOMotorClient(host=cache_mongo_host)
    database = client[cache_mongo_resource.database]
    await database.create_collection(COLLECTION, changeStreamPreAndPostImages={"enabled": True})
    watcher = HubCacheWatcher(client=client, db_name=cache_mongo_resource.database, collection_name=COLLECTION)
    await watcher.start_watching()
    _, subscription = watcher.subscribe()
    try:
        yield database, watcher, subscription
    finally:
        await watcher.stop_watching()
        await database.drop_collection(COLLECTION)
        client.close()


async def wait_for_dataset(
    subscription: HubCacheSubscription, dataset: str, hub_cache: Optional[Mapping[str, Any]] = CONTENT
) -> None:
    while True:
        value = await asyncio.wait_for(anext(subscription), timeout=10)
        if value.dataset == dataset and value.hub_cache == hub_cache:
            return


@pytest.mark.asyncio
async def test_the_watcher_follows_the_collection_after_it_is_dropped(
    watched_collection: tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription],
) -> None:
    database, _, subscription = watched_collection
    await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "before"})
    await wait_for_dataset(subscription, "before")

    await recreate_collection(database)
    await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "after"})
    await wait_for_dataset(subscription, "after")


@pytest.mark.asyncio
async def test_the_watcher_follows_the_collection_dropped_before_its_first_change(
    watched_collection: tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription],
) -> None:
    database, watcher, subscription = watched_collection
    # the stream gets the invalidate event before any change
    await recreate_collection(database)
    await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "after"})
    await wait_for_dataset(subscription, "after")
    assert not watcher._watch_task.done()


@pytest.mark.asyncio
async def test_the_watcher_publishes_every_change_of_a_burst(
    watched_collection: tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription],
) -> None:
    database, _, subscription = watched_collection
    datasets = [f"dataset{i}" for i in range(20)]
    await database[COLLECTION].insert_many([{**DOCUMENT, "dataset": dataset} for dataset in datasets])
    for dataset in datasets:
        value = await asyncio.wait_for(anext(subscription), timeout=10)
        assert value.dataset == dataset
        # a slow client
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_the_watcher_reports_the_deletes_in_a_collection_created_again_without_pre_images(
    watched_collection: tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription],
) -> None:
    database, _, subscription = watched_collection
    await database.drop_collection(COLLECTION)
    # a worker upsert creates the collection again, without the pre-images
    await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "after"})
    await wait_for_dataset(subscription, "after")
    await database[COLLECTION].delete_one({"dataset": "after"})
    await wait_for_dataset(subscription, "after", hub_cache=None)


class CollectionWithLostResumeToken:
    """Resumes the change streams from a token that is not in the oplog anymore."""

    def __init__(self, collection: AsyncIOMotorCollection, lost_resume_token: Mapping[str, Any]) -> None:
        self._collection = collection
        self._lost_resume_token = lost_resume_token

    def __getattr__(self, name: str) -> Any:
        return getattr(self._collection, name)

    def watch(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("start_after") is not None:
            kwargs["start_after"] = self._lost_resume_token
        return self._collection.watch(*args, **kwargs)


@pytest.mark.asyncio
async def test_the_watcher_follows_the_collection_when_its_resume_token_is_lost(
    watched_collection: tuple[AsyncIOMotorDatabase, HubCacheWatcher, HubCacheSubscription],
) -> None:
    database, watcher, subscription = watched_collection
    async with database[COLLECTION].watch() as stream:
        await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "before"})
        token = (await stream.next())["_id"]["_data"]
    await wait_for_dataset(subscription, "before")
    # the same event, at a cluster time older than the oplog
    lost_resume_token = {"_data": token[:2] + "0000000100000001" + token[18:]}
    watcher._collection = CollectionWithLostResumeToken(watcher._collection, lost_resume_token)  # type: ignore[assignment]

    # the stream ends, and the watcher resumes it
    await database.drop_collection(COLLECTION)
    # the changes made before the watcher gives up the lost token are not published
    for _ in range(20):
        await database[COLLECTION].insert_one({**DOCUMENT, "dataset": "after"})
        try:
            await asyncio.wait_for(wait_for_dataset(subscription, "after"), timeout=1)
            return
        except TimeoutError:
            pass
    raise AssertionError("the watcher does not publish the changes anymore")
