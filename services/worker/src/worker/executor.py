# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.
import asyncio
import logging
import os
import signal
import subprocess  # nosec
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial
from random import random
from typing import Any, Optional, Union

import orjson
from filelock import FileLock
from libcommon.dtos import JobInfo, Priority
from libcommon.processing_graph import processing_graph
from libcommon.queue.jobs import Queue
from libcommon.simple_cache import CachedArtifactNotFoundError, get_response_metadata
from libcommon.utils import get_datetime, get_duration
from mirakuru import OutputExecutor, ProcessExitedWithError, TCPExecutor

from worker import start_web_app, start_worker_loop
from worker.config import AppConfig, UvicornConfig
from worker.job_manager import JobManager
from worker.job_runner_factory import JobRunnerFactory
from worker.loop import WorkerState, get_max_job_duration_seconds

START_WORKER_LOOP_PATH = start_worker_loop.__file__
START_WEB_APP_PATH = start_web_app.__file__

# Seconds to wait for the web app to accept connections. It has to cover a cold start on a
# CPU-throttled worker, where the imports alone can take tens of seconds: timing out here
# exits the container, so a value that is too low turns a slow start into a crash loop.
WEB_APP_STARTUP_TIMEOUT_SECONDS = 60
# When the jobs run in a child process, the loop kills a long job itself and goes on with the next one. The executor
# stops the whole loop only if the job is still running after this margin: the loop is stuck.
STUCK_LOOP_MARGIN_SECONDS = 10 * 60


async def every(
    func: Callable[..., Optional[Any]],
    *args: Any,
    seconds: Union[float, tuple[float, float]],
    stop_on: Optional[Any] = None,
    **kwargs: Any,
) -> None:
    while True:
        out = func(*args, **kwargs)
        if stop_on is not None and out == stop_on:
            break
        delay = (
            seconds[0] + (seconds[1] - seconds[0]) * random() if isinstance(seconds, tuple) else seconds  # nosec B311
        )
        await asyncio.sleep(delay)


class BadWorkerState(RuntimeError):
    """Raised when the worker state from the worker read by the executor is not valid."""

    pass


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    return None if value is None else datetime.fromisoformat(value)


def _parse_job_info(job_info: Optional[dict[str, Any]]) -> Optional[JobInfo]:
    """Give back the types of the job info that the loop wrote as JSON: the job manager computes durations from the
    dates of the job, and the queue compares its priority."""
    if job_info is None:
        return None
    parsed = JobInfo(
        job_id=job_info["job_id"],
        type=job_info["type"],
        params=job_info["params"],
        priority=Priority(job_info["priority"]),
        difficulty=job_info["difficulty"],
        started_at=_parse_datetime(job_info["started_at"]),
    )
    if "created_at" in job_info:
        parsed["created_at"] = _parse_datetime(job_info["created_at"])
    if "first_job_created_at" in job_info:
        parsed["first_job_created_at"] = _parse_datetime(job_info["first_job_created_at"])
    return parsed


def _has_saved_its_result(job_info: JobInfo) -> bool:
    started_at = job_info["started_at"]
    if started_at is None:
        return False
    params = job_info["params"]
    try:
        entry = get_response_metadata(
            kind=processing_graph.get_processing_step_by_job_type(job_info["type"]).cache_kind,
            dataset=params["dataset"],
            config=params["config"],
            split=params["split"],
        )
    except CachedArtifactNotFoundError:
        return False
    # the dates read from mongo are naive UTC. A partial result (progress < 1) means the job was still computing
    return (
        entry["dataset_git_revision"] == params["revision"]
        and entry["progress"] in (None, 1.0)
        and entry["updated_at"] >= started_at.replace(tzinfo=None)
    )


class WorkerExecutor:
    def __init__(self, app_config: AppConfig, job_runner_factory: JobRunnerFactory, state_file_path: str) -> None:
        self.app_config = app_config
        self.job_runner_factory = job_runner_factory
        self.state_file_path = state_file_path

        max_missing_heartbeats = self.app_config.worker.max_missing_heartbeats
        heartbeat_interval_seconds = self.app_config.worker.heartbeat_interval_seconds
        self.max_seconds_without_heartbeat_for_zombies = heartbeat_interval_seconds * max_missing_heartbeats

        self.heartbeat_interval_seconds = self.app_config.worker.heartbeat_interval_seconds
        self.max_job_duration_seconds = self.app_config.worker.max_job_duration_seconds
        self.kill_zombies_interval_seconds = self.app_config.worker.kill_zombies_interval_seconds
        self.kill_long_job_interval_seconds = self.app_config.worker.kill_long_job_interval_seconds

        self.executors: list[Union[OutputExecutor, TCPExecutor]] = []

    # Children read their own secrets from the mounted files rather than inheriting them, and the mount
    # only serves them while the container is freshly started. So a child that needs secrets may only be
    # spawned from start(): start_worker_loop is, and when it dies the executor loop ends and the whole
    # container goes with it, which reopens the window on restart. ensure_webapp respawns its child while
    # the container lives, which is fine only because the web app reads UvicornConfig and no secret.
    def _create_worker_loop_executor(self) -> OutputExecutor:
        banner = self.state_file_path
        start_worker_loop_command = [
            sys.executable,
            START_WORKER_LOOP_PATH,
            "--print-worker-state-path",
        ]
        return OutputExecutor(start_worker_loop_command, banner, timeout=60)

    def _create_web_app_executor(self) -> TCPExecutor:
        logging.info("Starting webapp for /healthcheck and /metrics.")
        start_web_app_command = [sys.executable, START_WEB_APP_PATH]
        uvicorn_config = UvicornConfig.from_env()
        return TCPExecutor(
            start_web_app_command,
            host=uvicorn_config.hostname,
            port=uvicorn_config.port,
            timeout=WEB_APP_STARTUP_TIMEOUT_SECONDS,
            # mirakuru pipes stdout by default and nothing reads that pipe, so uvicorn's access log
            # fills it and blocks the web app. Errors still reach stderr.
            stdout=subprocess.DEVNULL,
        )

    def start(self) -> None:
        if self.executors:
            raise RuntimeError("WorkerExecutor has already started")
        worker_loop_executor = self._create_worker_loop_executor()
        worker_loop_executor.start()  # blocking until the banner is printed
        self.executors.append(worker_loop_executor)

        web_app_executor = self._create_web_app_executor()
        web_app_executor.start()  # blocking until socket connection is established
        self.executors.append(web_app_executor)

        loop = asyncio.new_event_loop()
        loop.add_signal_handler(signal.SIGTERM, partial(self.sigterm_stop, web_app_executor=web_app_executor))

        logging.info("Starting heartbeat.")
        loop.create_task(every(self.heartbeat, seconds=self.heartbeat_interval_seconds))
        loop.create_task(
            every(
                self.kill_stuck_jobs,
                seconds=(
                    self.kill_zombies_interval_seconds * 0.5,
                    self.kill_zombies_interval_seconds * 1.5,
                ),
            )
        )
        loop.create_task(
            every(
                self.kill_long_job,
                worker_loop_executor=worker_loop_executor,
                seconds=(
                    self.kill_long_job_interval_seconds * 0.5,
                    self.kill_long_job_interval_seconds * 1.5,
                ),
            )
        )
        loop.create_task(
            every(
                self.ensure_webapp,
                web_app_executor=web_app_executor,
                seconds=10.0,
            )
        )
        loop.run_until_complete(
            every(self.is_worker_alive, worker_loop_executor=worker_loop_executor, seconds=1.0, stop_on=False)
        )
        logging.info("Executor loop finished.")

    def sigterm_stop(self, web_app_executor: TCPExecutor) -> None:
        logging.error("Executor received SIGTERM")
        logging.error("Web app was not running" if not self.is_webapp_alive(web_app_executor) else "Reason unknown")
        # Mark the current job as terminated so kill_stuck_jobs() can identify SIGTERM-caused crashes
        # and notify the worker loop process that sigterm was received so it can stop with a "sigterm" file
        worker_state = self.get_state()
        if worker_state and worker_state["current_job_info"]:
            job_id = worker_state["current_job_info"]["job_id"]
            try:
                Queue().set_terminated(job_id=job_id)
                with open(os.path.join(os.path.dirname(self.state_file_path), "sigterm"), "wb"):
                    pass
                logging.info("Marked job %s as terminated (SIGTERM received).", job_id)
            except Exception as error:
                logging.warning("Failed to mark job %s as terminated: %s", job_id, error)
        # Do not call self.stop() here - the signal handler returns and the event loop continues.
        # The kill_terminated_jobs() task will detect the terminated job once the SIGKILL timeout is reached.

    def stop(self) -> None:
        for executor in self.executors:
            executor.stop()

    def get_state(self) -> Optional[WorkerState]:
        worker_state_file_path = self.state_file_path
        if not os.path.exists(worker_state_file_path):
            return None
        with FileLock(f"{worker_state_file_path}.lock"):
            try:
                with open(worker_state_file_path, "rb") as worker_state_f:
                    worker_state = orjson.loads(worker_state_f.read())
                    return WorkerState(
                        current_job_info=_parse_job_info(worker_state.get("current_job_info")),
                        last_updated=datetime.fromisoformat(worker_state["last_updated"]),
                    )
            except (orjson.JSONDecodeError, KeyError) as err:
                raise BadWorkerState(f"Failed to read worker state at {worker_state_file_path}") from err

    def heartbeat(self) -> None:
        worker_state = self.get_state()
        if worker_state and worker_state["current_job_info"]:
            job_id = worker_state["current_job_info"]["job_id"]
            try:
                Queue().heartbeat(job_id=job_id)
            except Exception as error:
                logging.warning(f"Heartbeat failed for job {job_id} (AfterJobPlan might be running): {error}")
                # Don't stop since the AfterJobPlan may be running
                # self.stop()

    def kill_stuck_jobs(self) -> None:
        """Detect and kill stuck jobs: both zombies (crashed) and terminated (SIGTERM but didn't finish)."""
        queue = Queue()
        stuck = queue.get_stuck_jobs(max_seconds_without_heartbeat=self.max_seconds_without_heartbeat_for_zombies)
        for job_info, reason in stuck:
            job_runner = self.job_runner_factory.create_job_runner(job_info)
            job_manager = JobManager(job_info=job_info, app_config=self.app_config, job_runner=job_runner)
            if reason == "terminated":
                message = (
                    "Job has been terminated due to a temporary spike in resource usage and may be restarted later."
                )
            else:
                message = "Job manager crashed while running this job (missing heartbeats)."
            job_manager.set_stuck(message=message, reason=reason)
            logging.info(f"Killing {reason} job. Job info = {job_info}")

    def kill_long_job(self, worker_loop_executor: OutputExecutor) -> None:
        worker_state = self.get_state()
        if worker_state and worker_state["current_job_info"]:
            long_job = worker_state["current_job_info"]
            last_updated = worker_state["last_updated"]
            max_duration_seconds = get_max_job_duration_seconds(long_job, self.max_job_duration_seconds)
            if self.app_config.worker.kill_job_memory_pct > 0:
                max_duration_seconds += STUCK_LOOP_MARGIN_SECONDS
            if last_updated + timedelta(seconds=max_duration_seconds) <= get_datetime():
                _duration_seconds = int(get_duration(last_updated))
                logging.warning(
                    f"Job {long_job} exceeded maximum duration of"
                    f" {max_duration_seconds} seconds ({_duration_seconds} seconds)."
                )
                try:
                    worker_loop_executor.stop()  # raises an error if the worker returned exit code 1
                finally:
                    job_runner = self.job_runner_factory.create_job_runner(long_job)
                    job_manager = JobManager(job_info=long_job, app_config=self.app_config, job_runner=job_runner)
                    # the loop can be killed after the job saved its result (eg. in finish_job), or the state can be
                    # older than the end of the job: the result must not be overwritten with an error
                    if Queue().get_started_job_priority(job_id=long_job["job_id"]) is None:
                        logging.info(f"The long job is not started anymore. Job info = {long_job}")
                    elif _has_saved_its_result(long_job):
                        logging.info(f"Finishing a long job that saved its result. Job info = {long_job}")
                        job_manager.finish()
                    else:
                        logging.info(f"Killing a long job. Job info = {long_job}")
                        job_manager.set_exceeded_maximum_duration()

    def _is_executor_alive(self, executor: Union[OutputExecutor, TCPExecutor], name: str) -> bool:
        """raise an error if the executor crashed"""

        def add_additional_info(error_msg: str) -> str:
            state = self.get_state()
            if state and state["current_job_info"]:
                error_msg += f" when running job_id={state['current_job_info']['job_id']}"
            return error_msg

        if executor.running():
            return True
        try:
            executor.stop()  # raises an error if the worker returned unexpected exit code
        except ProcessExitedWithError as err:
            explanation = f"exit code {err.exit_code}{' SIGKILL - surely an OOM' if err.exit_code == -9 else ''}"
            error_msg = add_additional_info(f"{name.capitalize()} crashed ({explanation})")
            logging.error(error_msg)
            raise
        except BaseException as err:
            explanation = f"{type(err).__name__}: {err}"
            error_msg = add_additional_info(f"{name.capitalize()} crashed ({explanation})")
            logging.error(error_msg)
            raise
        if executor.process:
            exit_code = executor.process.returncode
            if exit_code is not None and exit_code != 0:
                explanation = f"exit code {exit_code}{' SIGKILL - surely an OOM' if exit_code == -9 else ''}"
                error_msg = add_additional_info(f"{name.capitalize()} crashed ({explanation})")
                logging.error(error_msg)
                raise RuntimeError(error_msg)
        return False

    def is_worker_alive(self, worker_loop_executor: OutputExecutor) -> bool:
        """raise an error if the worker crashed, otherwise a bool if it's running or if it ended correctly"""
        return self._is_executor_alive(worker_loop_executor, name="worker")

    def is_webapp_alive(self, web_app_executor: TCPExecutor) -> bool:
        """raise an error if the web app crashed, otherwise a bool if it's running or if it ended correctly"""
        return self._is_executor_alive(web_app_executor, name="web app")

    def ensure_webapp(self, web_app_executor: TCPExecutor) -> None:
        """restart web app if it crashed"""
        try:
            is_alive = self.is_webapp_alive(web_app_executor)
        except Exception:
            is_alive = False
        if not is_alive:
            web_app_executor.start()  # blocking until socket connection is established
