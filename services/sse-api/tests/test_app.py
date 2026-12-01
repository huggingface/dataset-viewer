# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any, Optional

import httpx2 as httpx
import pytest
import pytest_asyncio
import uvicorn
from libcommon.resources import CacheMongoResource
from libcommon.simple_cache import delete_response, upsert_response
from starlette.applications import Starlette

from sse_api.app import create_app_with_config
from sse_api.config import AppConfig
from sse_api.constants import HUB_CACHE_KIND

from .uvicorn_server import UvicornServer

REVISION_NAME = "revision"


@pytest_asyncio.fixture(scope="function")
async def app_test(app_config: AppConfig) -> Starlette:
    # created before cache_mongo_resource: creating the app closes the mongoengine connection of the cache
    return create_app_with_config(app_config)


TIMEOUT = 0.5
# a slow runner can take seconds to publish the first change: wait for each expected event that long
EVENT_TIMEOUT = 10


@asynccontextmanager
async def serve(app: Starlette) -> AsyncIterator[httpx.AsyncClient]:
    # the server starts once the watcher follows the cache: the changes made after that are published
    server = UvicornServer(uvicorn.Config(app=app, port=5555, log_level="warning", loop="asyncio"))
    await server.start()
    try:
        async with httpx.AsyncClient(base_url=APP_HOST, timeout=EVENT_TIMEOUT) as client:
            yield client
    finally:
        await server.shutdown()


@pytest_asyncio.fixture(scope="function")
async def client(
    app_test: Starlette, cache_mongo_resource: CacheMongoResource
) -> AsyncGenerator[httpx.AsyncClient, None]:
    async with serve(app_test) as client:
        yield client


@pytest_asyncio.fixture(scope="function")
async def client_on_initial_hub_cache(
    app_test: Starlette, cache_mongo_resource: CacheMongoResource
) -> AsyncGenerator[httpx.AsyncClient, None]:
    # written before the watcher starts, so that only the initialization (?all=true) sends this content
    init_hub_cache()
    async with serve(app_test) as client:
        yield client


async def sleep() -> None:
    await asyncio.sleep(TIMEOUT / 10)


APP_HOST = "http://localhost:5555"


@pytest.mark.asyncio
async def test_get_healthcheck(client: httpx.AsyncClient) -> None:
    response = await client.get("/sse/healthcheck")
    assert response.status_code == 200
    assert response.text == "ok"


@pytest.mark.asyncio
async def test_metrics(client: httpx.AsyncClient) -> None:
    response = await client.get("/sse/metrics")
    assert response.status_code == 200
    text = response.text
    lines = text.split("\n")
    # examples:
    # starlette_requests_total{method="GET",path_template="/metrics"} 1.0
    # method_steps_processing_time_seconds_sum{method="healthcheck_endpoint",step="all"} 1.6772013623267412e-05
    metrics = {
        parts[0]: float(parts[1]) for line in lines if line and line[0] != "#" and (parts := line.rsplit(" ", 1))
    }

    # the metrics should contain at least the following
    starlette_requests_metric = 'starlette_requests_total{method="GET",path_template="/sse/metrics"}'
    steps_processing_time_metric = 'method_steps_processing_time_seconds_sum{method="healthcheck_endpoint",step="all"}'
    for name in [starlette_requests_metric, steps_processing_time_metric]:
        assert name in metrics, metrics
        assert metrics[name] > 0, metrics


def init_hub_cache() -> None:
    # prepare the content of the cache
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset2",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    upsert_response(
        kind=HUB_CACHE_KIND + "-NOT",
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset3",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
    )


WaitForPendingEvents = Callable[[int], Awaitable[None]]


async def update_hub_cache(wait_for_pending_events: WaitForPendingEvents) -> None:
    # the change stream reads the updated document when it returns the event (updateLookup): before the next write
    # to the same document, wait for the event of the previous one. The last 5 writes send one event each.
    await sleep()
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    await sleep()
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    await sleep()
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset2",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    await sleep()
    upsert_response(
        kind=HUB_CACHE_KIND + "-NOT",
        dataset="dataset2",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    await wait_for_pending_events(5)
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
        http_status=HTTPStatus.OK,
    )
    await wait_for_pending_events(4)
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },  # ^ not important
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
    )
    await wait_for_pending_events(3)
    delete_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
    )
    await wait_for_pending_events(2)
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },  # ^ not important
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
    )
    await wait_for_pending_events(1)
    upsert_response(
        kind=HUB_CACHE_KIND,
        dataset="dataset1",
        dataset_git_revision=REVISION_NAME,
        content={
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },  # ^ not important
        http_status=HTTPStatus.OK,
    )


EventsList = list[dict[str, Any]]
INIT_ONLY_EVENTS: EventsList = [
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {
        "dataset": "dataset2",
        "hub_cache": {
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {"dataset": "dataset3", "hub_cache": None},
]
UPDATE_ONLY_EVENTS: EventsList = [
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {
        "dataset": "dataset2",
        "hub_cache": {
            "preview": True,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {"dataset": "dataset1", "hub_cache": None},
    {"dataset": "dataset1", "hub_cache": None},
    {"dataset": "dataset1", "hub_cache": None},
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
]
UPDATE_ONLY_AFTER_INIT_EVENTS: EventsList = [
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
    {"dataset": "dataset1", "hub_cache": None},
    {"dataset": "dataset1", "hub_cache": None},
    {"dataset": "dataset1", "hub_cache": None},
    {
        "dataset": "dataset1",
        "hub_cache": {
            "preview": False,
            "viewer": True,
            "partial": False,
            "num_rows": 100,
        },
    },
]
INIT_AND_UPDATE_EVENTS: EventsList = INIT_ONLY_EVENTS + UPDATE_ONLY_AFTER_INIT_EVENTS


async def check(
    client: httpx.AsyncClient,
    url: str,
    expected_events: EventsList,
    update: Optional[Callable[[WaitForPendingEvents], Coroutine[Any, Any, None]]] = None,
    num_events_before_update: int = 0,
) -> None:
    assert update is None or num_events_before_update < len(expected_events)
    num_received_events = 0
    event_received = asyncio.Event()

    async def wait_for_pending_events(num_pending_events: int) -> None:
        while len(expected_events) - num_received_events > num_pending_events:
            event_received.clear()
            await event_received.wait()

    async with client.sse(url) as event_source:
        # the endpoint subscribes to the changes before it sends the response headers
        update_task: Optional[asyncio.Task[None]] = None
        try:
            event_iter = aiter(event_source)
            for i, expected_event in enumerate(expected_events):
                if update and i == num_events_before_update:
                    update_task = asyncio.create_task(update(wait_for_pending_events))
                event = await asyncio.wait_for(anext(event_iter), timeout=EVENT_TIMEOUT)
                assert event.event == "message", event.data
                assert event.data == json.dumps(expected_event)
                num_received_events += 1
                event_received.set()
            if update_task:
                await update_task
            with pytest.raises(TimeoutError):
                extra_event = await asyncio.wait_for(anext(event_iter), timeout=TIMEOUT)
                raise AssertionError(f"unexpected event: {extra_event.data}")
        finally:
            if update_task:
                update_task.cancel()


@pytest.mark.asyncio
async def test_hub_cache_only_updates(client: httpx.AsyncClient) -> None:
    await check(client, f"{APP_HOST}/sse/hub-cache", UPDATE_ONLY_EVENTS, update=update_hub_cache)


@pytest.mark.parametrize(
    ("all", "expected_events"),
    [
        ("?all=true", INIT_ONLY_EVENTS),
        ("", []),
        ("?all=false", []),
    ],
)
@pytest.mark.asyncio
async def test_hub_cache_only_initialization(
    client_on_initial_hub_cache: httpx.AsyncClient,
    all: str,
    expected_events: EventsList,
) -> None:
    await check(client_on_initial_hub_cache, f"{APP_HOST}/sse/hub-cache{all}", expected_events)


@pytest.mark.parametrize(
    ("all", "expected_events"),
    [
        ("?all=true", INIT_AND_UPDATE_EVENTS),
        ("?all=false", UPDATE_ONLY_AFTER_INIT_EVENTS),
        ("", UPDATE_ONLY_AFTER_INIT_EVENTS),
    ],
)
@pytest.mark.asyncio
async def test_hub_cache_initialization_and_updates(
    client_on_initial_hub_cache: httpx.AsyncClient,
    all: str,
    expected_events: EventsList,
) -> None:
    # the updates start once the initial content is sent: the two loops are not tested concurrently
    await check(
        client_on_initial_hub_cache,
        f"{APP_HOST}/sse/hub-cache{all}",
        expected_events,
        update=update_hub_cache,
        num_events_before_update=len(INIT_ONLY_EVENTS) if all == "?all=true" else 0,
    )
