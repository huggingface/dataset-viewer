# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import asyncio
import dataclasses
import json
import logging
import time
from asyncio import CancelledError
from collections.abc import AsyncGenerator, AsyncIterable

from libapi.request import get_request_parameter
from libapi.utils import Endpoint
from sse_starlette import EventSourceResponse, ServerSentEvent
from starlette.requests import Request
from starlette.responses import Response

from sse_api.watcher import HubCacheWatcher

# https://sysid.github.io/server-sent-events/
# > Reliability: Maintaining an unique Id with messages the server can see that the client missed a number of messages
# > and send the backlog of missed messages on reconnect.
# ^ how do we manage errors and re-connections?

# Also: how do we manage multiple SSE servers / uvicorn workers / load-balancing?

SSE_EVENTS_COUNTER_LOG_INTERVAL_SECONDS = 300


def create_hub_cache_endpoint(hub_cache_watcher: HubCacheWatcher) -> Endpoint:
    async def hub_cache_endpoint(request: Request) -> Response:
        all = get_request_parameter(request, "all", default="false").lower() == "true"
        # ^ the values that trigger the initialization are "true", "True" and any other case-insensitive variant

        uuid, queue = hub_cache_watcher.subscribe()
        logging.info(f"/hub-cache {all=} {uuid=}")
        if all:
            init_task = hub_cache_watcher.run_initialization(uuid)

        async def event_generator() -> AsyncGenerator[ServerSentEvent, None]:
            _last_time = time.time()
            _count_since_last_time = 0
            try:
                while True:
                    if time.time() - _last_time > SSE_EVENTS_COUNTER_LOG_INTERVAL_SECONDS:
                        logging.info(
                            f"SSE events sent in the last {SSE_EVENTS_COUNTER_LOG_INTERVAL_SECONDS}s: {_count_since_last_time} ({uuid=})"
                        )
                        _last_time = time.time()
                        _count_since_last_time = 0
                    try:
                        new_value = await queue.get()
                    except asyncio.QueueShutDown:
                        return
                    queue.task_done()
                    logging.debug(f"Sending new value: {new_value}")
                    _count_since_last_time += 1
                    yield ServerSentEvent(data=json.dumps(dataclasses.asdict(new_value)), event="message")
            finally:
                logging.info(
                    f"SSE events sent in the last {int(time.time() - _last_time)}s: {_count_since_last_time} ({uuid=})"
                )
                hub_cache_watcher.unsubscribe(uuid)
                if all:
                    await init_task

        return EventSourceResponse(error_handling(event_generator()), media_type="text/event-stream")

    return hub_cache_endpoint


async def error_handling(
    sse_generator: AsyncGenerator[ServerSentEvent, None],
) -> AsyncIterable[ServerSentEvent]:
    try:
        async for event in sse_generator:
            yield event
    except CancelledError:
        yield ServerSentEvent("Connection closed", event="error")
        raise
    except Exception:
        yield ServerSentEvent("Internal server error", event="error")
        raise
