# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import asyncio
import contextlib
import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from http import HTTPStatus
from typing import Any, Optional, cast
from uuid import uuid4

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import CollectionInvalid, OperationFailure, PyMongoError
from pymongo.read_preferences import ReadPreference

from sse_api.constants import HUB_CACHE_KIND

DatasetHubCacheResponse = Mapping[str, Any]

# ChangeStreamFatalError and ChangeStreamHistoryLost: the change stream cannot resume from the token
RESUME_TOKEN_LOST_ERROR_CODES = {280, 286}


class ChangeStreamInitError(Exception):
    pass


@dataclass
class HubCacheChangedEventValue:
    dataset: str
    hub_cache: Optional[DatasetHubCacheResponse]
    # ^ None if the dataset has been deleted, or the value is an error response

    @cached_property
    def payload(self) -> str:
        return json.dumps(dataclasses.asdict(self))


# a subscriber with this many changes not read yet is too slow: it is disconnected, so that it can reconnect
MAX_PENDING_CHANGES = 10_000
# when the queue of the subscriber has this many entries, the initialization waits for the subscriber to read them
INIT_BATCH_SIZE = 100

HubCacheChangesQueue = asyncio.Queue[HubCacheChangedEventValue]


class HubCacheSubscription:
    """Iterates over the changes, and ends when the subscriber is disconnected."""

    def __init__(self, queue: HubCacheChangesQueue) -> None:
        self._queue = queue

    def __aiter__(self) -> "HubCacheSubscription":
        return self

    async def __anext__(self) -> HubCacheChangedEventValue:
        try:
            value = await self._queue.get()
        except asyncio.QueueShutDown:
            raise StopAsyncIteration
        self._queue.task_done()
        return value


@dataclass
class HubCachePublisher:
    _watchers: dict[str, HubCacheChangesQueue]

    def _notify_change(
        self,
        *,
        dataset: str,
        hub_cache: Optional[DatasetHubCacheResponse],
    ) -> None:
        hub_cache_value = HubCacheChangedEventValue(dataset=dataset, hub_cache=hub_cache)
        for watcher, queue in list(self._watchers.items()):
            if queue.qsize() >= MAX_PENDING_CHANGES:
                logging.warning(f"the subscriber {watcher} does not read the hub-cache changes: disconnect it")
                self._unsubscribe(watcher)
                continue
            queue.put_nowait(hub_cache_value)

    async def _send_initial_value(
        self,
        *,
        suscriber: str,
        dataset: str,
        hub_cache: Optional[DatasetHubCacheResponse],
    ) -> bool:
        """Returns False if the subscriber is gone."""
        queue = self._watchers.get(suscriber)
        if queue is None:
            return False
        if queue.qsize() >= INIT_BATCH_SIZE:
            await queue.join()
        try:
            queue.put_nowait(HubCacheChangedEventValue(dataset=dataset, hub_cache=hub_cache))
        except asyncio.QueueShutDown:
            return False
        return True

    def _unsubscribe(self, uuid: str) -> None:
        queue = self._watchers.pop(uuid, None)
        if queue is not None:
            queue.shutdown(immediate=True)

    def _subscribe(self) -> tuple[str, HubCacheSubscription]:
        queue: HubCacheChangesQueue = asyncio.Queue()
        uuid = uuid4().hex
        self._watchers[uuid] = queue
        return (uuid, HubCacheSubscription(queue))


class HubCacheWatcher:
    """
    Utility to watch the value of the cache entries with kind 'dataset-hub-cache'.
    """

    _watch_task: asyncio.Task[None]  # <- not sure about the type

    def __init__(self, client: AsyncIOMotorClient, db_name: str, collection_name: str) -> None:
        self._client = client
        # Offload change stream + initial scan from primary (hot collection; write conflicts).
        self._collection = self._client[db_name][collection_name].with_options(
            read_preference=ReadPreference.SECONDARY_PREFERRED,
        )
        self._publisher = HubCachePublisher(_watchers={})

    def run_initialization(self, suscriber: str) -> asyncio.Task[Any]:
        return asyncio.create_task(self._init_loop(suscriber=suscriber))

    async def start_watching(self) -> None:
        """
        Start publishing the changes, and return once the change stream is open: every change made after that is
        published.

        Raises:
            [`ChangeStreamInitError`]: if the change stream could not be opened.
        """
        stream_opened: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._watch_task = asyncio.create_task(self._watch_loop(stream_opened=stream_opened))

        def _log_watch_task_result(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logging.error("hub-cache watch task ended unexpectedly", exc_info=exc)

        self._watch_task.add_done_callback(_log_watch_task_result)
        await asyncio.wait([stream_opened, self._watch_task], return_when=asyncio.FIRST_COMPLETED)
        if not stream_opened.done():
            self._watch_task.result()

    async def stop_watching(self) -> None:
        self._watch_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._watch_task

    def subscribe(self) -> tuple[str, HubCacheSubscription]:
        """
        Subscribe to the hub-cache changes.
        The caller is responsible for calling `self.unsubscribe` to release resources.

        Returns:
            `tuple[str, HubCacheSubscription]`:
                A 2-tuple containing a UUID and an async iterator over the changes. The iterator ends if the caller
                does not read it fast enough.
                UUID must be passed when unsubscribing to release the associated resources.
        """
        return self._publisher._subscribe()

    def unsubscribe(self, uuid: str) -> None:
        """
        Release resources allocated to subscribe to the random value changes.
        """
        pub = self._publisher
        pub._unsubscribe(uuid)

    async def _init_loop(self, suscriber: str) -> None:
        """
        publish an event for each initial dataset-hub-cache cache entry.

        TODO: we don't want to send to all the suscribers
        """

        async for document in self._collection.find(
            filter={"kind": HUB_CACHE_KIND},
            projection={"dataset": 1, "content": 1, "http_status": 1},
            sort=[("_id", 1)],
            batch_size=1,
        ):
            # ^ should we use batch_size=100 instead, and send a list of contents?
            if not await self._publisher._send_initial_value(
                suscriber=suscriber,
                dataset=document["dataset"],
                hub_cache=(document["content"] if document["http_status"] == HTTPStatus.OK else None),
            ):
                return

    async def _enable_pre_and_post_images(self) -> None:
        # required to report the delete events and the documents of the update events. A collection created again by
        # an upsert has none
        options = await self._collection.options()
        if options.get("changeStreamPreAndPostImages", {}).get("enabled"):
            return
        database = cast(AsyncIOMotorDatabase, self._collection.database)
        name = self._collection.name
        with contextlib.suppress(CollectionInvalid):
            await database.create_collection(name)
        await database.command("collMod", name, changeStreamPreAndPostImages={"enabled": True})

    async def _watch_loop(self, stream_opened: asyncio.Future[None]) -> None:
        """
        publish a new event, on every change in a dataset-hub-cache cache entry.
        """
        pipeline: Sequence[Mapping[str, Any]] = [
            {
                "$match": {
                    "$or": [
                        {"fullDocument.kind": HUB_CACHE_KIND},
                        {"fullDocumentBeforeChange.kind": HUB_CACHE_KIND},
                    ],
                    "operationType": {"$in": ["insert", "update", "replace", "delete"]},
                },
            },
            {
                "$project": {
                    "fullDocument": 1,
                    "fullDocumentBeforeChange": 1,
                    "updateDescription": 1,
                    "operationType": 1,
                },
            },
        ]
        resume_token: Optional[Mapping[str, Any]] = None
        while True:
            stream = self._collection.watch(
                pipeline,
                # unlike resume_after, start_after also resumes after an invalidate event (the collection was
                # dropped or renamed), which ends the stream
                start_after=resume_token,
                full_document="whenAvailable",
                full_document_before_change="whenAvailable",
                max_await_time_ms=30_000,
            )
            try:
                await self._enable_pre_and_post_images()
                async with stream:
                    if not stream_opened.done():
                        stream_opened.set_result(None)
                    try:
                        async for change in stream:
                            operation = change["operationType"]
                            if operation == "delete":
                                before = change.get("fullDocumentBeforeChange")
                                if before and before.get("kind") == HUB_CACHE_KIND:
                                    dataset = before["dataset"]
                                    self._publisher._notify_change(dataset=dataset, hub_cache=None)
                                continue

                            full_document = change.get("fullDocument")
                            if not full_document or full_document.get("kind") != HUB_CACHE_KIND:
                                continue

                            updated_fields = (change.get("updateDescription") or {}).get("updatedFields") or {}
                            if operation == "update" and not any(
                                field in updated_fields for field in ["content", "http_status"]
                            ):
                                # ^ no change, skip
                                continue

                            self._publisher._notify_change(
                                dataset=full_document["dataset"],
                                hub_cache=(
                                    full_document["content"] if full_document["http_status"] == HTTPStatus.OK else None
                                ),
                            )
                    finally:
                        # also after an invalidate event (the collection was dropped or renamed), which ends the stream
                        # or makes the resume done by pymongo fail: start_after accepts that token
                        resume_token = stream.resume_token
            except PyMongoError as exc:
                logging.warning(
                    "hub-cache change stream PyMongoError (resume_token_set=%s): %s",
                    resume_token is not None,
                    exc,
                    exc_info=True,
                )
                if not stream_opened.done():
                    raise ChangeStreamInitError() from exc
                if isinstance(exc, OperationFailure) and exc.code in RESUME_TOKEN_LOST_ERROR_CODES:
                    logging.error(
                        "hub-cache change stream cannot resume: the changes since the error are not published"
                    )
                    resume_token = None
                await asyncio.sleep(2.0)
