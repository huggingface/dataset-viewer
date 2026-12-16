import logging
import os
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from http import HTTPStatus
from typing import Any, Optional

import httpx2
import libviewer as lv
import meteorjson
import pytest
import requests
from huggingface_hub import HfFileSystem
from huggingface_hub.errors import HfHubHTTPError
from libcommon.dtos import JobInfo, Priority, Status
from libcommon.orchestrator import finish_job
from libcommon.parquet_utils import UnreadableParquetError
from libcommon.queue.jobs import AlreadyStartedJobError, EmptyQueueError, JobDocument, NoWaitingJobError
from libcommon.queue.lock import Lock, lock
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import get_response, upsert_response
from mongoengine.errors import OperationError
from pymongo.errors import AutoReconnect, OperationFailure, WriteConcernError
from pytest import LogCaptureFixture, MonkeyPatch

from worker import job_manager as job_manager_module
from worker import loop as loop_module
from worker.config import WORKER_MAX_JOB_DURATION_SECONDS, AppConfig
from worker.dtos import CompleteJobResult
from worker.job_runner import JobRunner
from worker.job_runner_factory import BaseJobRunnerFactory
from worker.loop import Loop, get_next_preview_job_types
from worker.resources import LibrariesResource
from worker.shared import is_transient_mongo_error, is_transient_network_error

JOB_TYPE = "dataset-config-names"


class DummyJobRunner(JobRunner):
    @staticmethod
    def get_job_type() -> str:
        return JOB_TYPE

    def compute(self) -> Iterator[CompleteJobResult]:
        yield CompleteJobResult({"key": "value"})


class DummyJobRunnerFactory(BaseJobRunnerFactory):
    def __init__(self, app_config: AppConfig) -> None:
        self.app_config = app_config

    def _create_job_runner(self, job_info: JobInfo) -> JobRunner:
        return DummyJobRunner(
            job_info=job_info,
            app_config=self.app_config,
        )


def test_process_next_job(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    factory = DummyJobRunnerFactory(app_config=app_config)

    loop = Loop(
        job_runner_factory=factory,
        app_config=app_config,
        state_file_path=worker_state_file_path,
    )
    assert not loop.process_next_job()
    dataset = "dataset"
    revision = "revision"
    loop.queue.add_job(job_type=JOB_TYPE, dataset=dataset, revision=revision, difficulty=50)
    assert loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset=dataset, revision=revision)
    assert loop.process_next_job()
    assert not loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset=dataset, revision=revision)


@pytest.mark.parametrize("error", [NoWaitingJobError, AlreadyStartedJobError])
def test_process_next_job_retries_without_sleep_a_few_times_after_a_collision(
    app_config: AppConfig,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    error: type[Exception],
) -> None:
    loop = Loop(
        job_runner_factory=DummyJobRunnerFactory(app_config=app_config),
        app_config=app_config,
        state_file_path=worker_state_file_path,
    )

    def start_job_that_collides(**kwargs: Optional[int]) -> JobInfo:
        raise error()

    loop.queue.start_job = start_job_that_collides  # type: ignore[method-assign,assignment]
    results = [loop.process_next_job() for _ in range(2 * (loop_module.MAX_START_JOB_RETRIES_WITHOUT_SLEEP + 1))]
    retries = [True] * loop_module.MAX_START_JOB_RETRIES_WITHOUT_SLEEP
    assert results == retries + [False] + retries + [False]


def test_process_next_job_sleeps_when_the_queue_is_empty(
    app_config: AppConfig,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    loop = Loop(
        job_runner_factory=DummyJobRunnerFactory(app_config=app_config),
        app_config=app_config,
        state_file_path=worker_state_file_path,
    )
    errors = iter([NoWaitingJobError, EmptyQueueError, NoWaitingJobError])

    def start_job(**kwargs: Optional[int]) -> JobInfo:
        raise next(errors)()

    loop.queue.start_job = start_job  # type: ignore[method-assign,assignment]
    assert loop.process_next_job()
    assert not loop.process_next_job()
    # ^ and the next collision can be retried without sleep again
    assert loop.process_next_job()


@pytest.mark.parametrize(
    "job_type,shortcut_job_types,expected",
    [
        ("dataset-init", [], ["dataset-config-names"]),
        ("dataset-init", ["dataset-config-names"], ["config-split-names"]),
        ("dataset-config-names", [], ["config-split-names"]),
        ("config-split-names", [], ["dataset-split-names", "split-first-rows"]),
        ("split-first-rows", [], []),
        ("config-parquet-and-info", [], []),
    ],
)
def test_get_next_preview_job_types(job_type: str, shortcut_job_types: list[str], expected: list[str]) -> None:
    assert get_next_preview_job_types(job_type, shortcut_job_types) == expected


class ConfigNamesJobRunner(DummyJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        yield CompleteJobResult(
            {"config_names": [{"dataset": self.job_info["params"]["dataset"], "config": "config"}]}
        )


class SplitNamesJobRunner(DummyJobRunner):
    @staticmethod
    def get_job_type() -> str:
        return "config-split-names"


@pytest.mark.parametrize("priority,dataset_left_waiting", [(Priority.NORMAL, "other"), (Priority.LOW, "dataset")])
def test_the_loop_starts_the_next_preview_step_of_its_previous_job_first(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    priority: Priority,
    dataset_left_waiting: str,
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    loop.job_runner_factory._create_job_runner = lambda job_info: (  # type: ignore[method-assign]
        ConfigNamesJobRunner if job_info["type"] == JOB_TYPE else SplitNamesJobRunner
    )(job_info=job_info, app_config=loop.app_config)
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=50, priority=priority)
    assert loop.process_next_job()
    # created by the finished job
    assert loop.queue.is_job_in_process(
        job_type="config-split-names", dataset="dataset", revision="revision", config="config"
    )
    # the queue starts the jobs of higher priority first
    loop.queue.add_job(
        job_type="config-split-names",
        dataset="other",
        revision="revision",
        config="config",
        difficulty=60,
        priority=Priority.HIGH,
    )

    assert loop.process_next_job()

    assert [
        dataset
        for dataset in ["dataset", "other"]
        if loop.queue.is_job_in_process(
            job_type="config-split-names", dataset=dataset, revision="revision", config="config"
        )
    ] == [dataset_left_waiting]


@pytest.mark.parametrize(
    "other_config_status,expected_next_job_types",
    [
        (Status.STARTED, ["split-first-rows"]),
        (Status.WAITING, ["dataset-split-names", "split-first-rows"]),
    ],
)
def test_the_loop_does_not_start_dataset_split_names_while_another_config_runs(
    app_config: AppConfig,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    other_config_status: Status,
    expected_next_job_types: list[str],
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    other_config_job = loop.queue.add_job(
        job_type="config-split-names", dataset="dataset", revision="revision", config="config2", difficulty=60
    )
    other_config_job.update(status=other_config_status)
    job_info: JobInfo = {
        "job_id": "job_id",
        "type": "config-split-names",
        "params": {"dataset": "dataset", "revision": "revision", "config": "config1", "split": None},
        "priority": Priority.NORMAL,
        "difficulty": 60,
        "started_at": None,
    }

    loop.set_next_preview_jobs(job_info, shortcut_jobs=[])

    assert loop.next_preview_jobs is not None
    assert loop.next_preview_jobs.job_types == expected_next_job_types


def make_loop(
    app_config: AppConfig,
    worker_state_file_path: str,
    max_seconds_blocked_by_pod_memory: float,
    sleep_seconds: float = 0,
    kill_job_memory_pct: int = 0,
    max_job_duration_seconds: float = WORKER_MAX_JOB_DURATION_SECONDS,
) -> Loop:
    worker = replace(
        app_config.worker,
        max_seconds_blocked_by_pod_memory=max_seconds_blocked_by_pod_memory,
        sleep_seconds=sleep_seconds,
        kill_job_memory_pct=kill_job_memory_pct,
        max_job_duration_seconds=max_job_duration_seconds,
    )
    config = replace(app_config, worker=worker)
    return Loop(
        job_runner_factory=DummyJobRunnerFactory(app_config=config),
        app_config=config,
        state_file_path=worker_state_file_path,
    )


def mongoengine_update_error() -> OperationError:
    try:
        try:
            raise WriteConcernError("operation was interrupted", 11602, {"code": 11602})
        except OperationFailure as err:
            raise OperationError(f"Update failed ({err})")
    except OperationError as err:
        return err


@pytest.mark.parametrize(
    "error,expected",
    [
        (AutoReconnect("connection closed"), True),
        (OperationFailure("not primary", 10107), True),
        (WriteConcernError("operation was interrupted", 11602, {"code": 11602}), True),
        (mongoengine_update_error(), True),
        (OperationFailure("unknown operator", 2), False),
        (ValueError("not a database error"), False),
    ],
)
def test_is_transient_mongo_error(error: Exception, expected: bool) -> None:
    assert is_transient_mongo_error(error) == expected


def raised_from(error: Exception, cause: Exception) -> Exception:
    try:
        raise error from cause
    except Exception as err:
        return err


def raised_from_context(error: Exception, context: Exception) -> Exception:
    try:
        try:
            raise context
        except Exception:
            raise error
    except Exception as err:
        return err


def hub_http_error(status_code: int) -> HfHubHTTPError:
    request = httpx2.Request("GET", "https://huggingface.co/api/datasets/dataset")
    return HfHubHTTPError("error", response=httpx2.Response(status_code, request=request))


def libviewer_error(message: str) -> Exception:
    error: Exception = lv.DatasetError(f"External: Generic Unexpected error: {message}")
    return error


@pytest.mark.parametrize(
    "error,expected",
    [
        (requests.exceptions.ConnectionError("Failed to resolve 'huggingface.co'"), True),
        (requests.exceptions.ReadTimeout("Read timed out"), True),
        (raised_from(ValueError("The dataset generation failed"), TimeoutError("timed out")), True),
        (raised_from_context(ValueError("bad row"), TimeoutError("timed out")), False),
        (hub_http_error(504), True),
        (hub_http_error(429), True),
        (hub_http_error(404), False),
        (libviewer_error("Unexpected (permanent) at stat, context: { response: Parts { status: 429, version"), True),
        (libviewer_error("Generic IoError error: Unexpected (temporary) at read, context: { url: x }"), True),
        (libviewer_error("Unexpected (permanent) at stat, context: { response: Parts { status: 307, version"), False),
        (UnreadableParquetError("Unexpected (temporary) at read"), False),
        (ValueError("The TAR archives of the dataset should be in WebDataset format"), False),
    ],
)
def test_is_transient_network_error(error: Exception, expected: bool) -> None:
    assert is_transient_network_error(error) == expected


def test_run_keeps_going_when_the_database_changes_its_primary(
    app_config: AppConfig, queue_mongo_resource: QueueMongoResource, worker_state_file_path: str
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    calls = 0

    def start_job(**kwargs: Optional[int]) -> JobInfo:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise mongoengine_update_error()
        with open(os.path.join(os.path.dirname(worker_state_file_path), "sigterm"), "w"):
            pass
        raise EmptyQueueError()

    loop.queue.start_job = start_job  # type: ignore[method-assign,assignment]
    loop.run()  # returns at the sigterm, after the error

    assert calls == 2


def test_the_loop_retries_the_finish_of_a_job_when_the_database_changes_its_primary(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    monkeypatch: MonkeyPatch,
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    monkeypatch.setattr(loop_module, "FINISH_JOB_RETRY_SECONDS", 0)
    calls = 0

    def finish_job_after_a_primary_change(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise mongoengine_update_error()
        return finish_job(**kwargs)

    monkeypatch.setattr(job_manager_module, "finish_job", finish_job_after_a_primary_change)
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=50)

    assert loop.try_process_next_job()

    assert calls == 2
    assert not loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset="dataset", revision="revision")


def test_pod_memory_block_frees_hf_file_system_cache_then_waits(
    app_config: AppConfig, queue_mongo_resource: QueueMongoResource, worker_state_file_path: str
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    HfFileSystem()  # fills the instance cache, like a job reading from the Hub
    assert HfFileSystem._cache

    assert not loop.should_exit_for_pod_memory()
    assert not HfFileSystem._cache
    assert not loop.should_exit_for_pod_memory()


@pytest.mark.parametrize(
    "unreclaimable_ratio,usage_ratio,expected",
    [
        # the page cache of the files a job read or wrote fills the cgroup: the kernel frees it before it kills the pod
        (0.2, 0.75, True),
        (0.75, 0.75, False),
        # cgroup v1 doesn't report the anonymous memory
        (None, 0.75, False),
        (None, 0.2, True),
    ],
)
def test_has_pod_memory_ignores_the_page_cache(
    app_config: AppConfig,
    worker_state_file_path: str,
    unreclaimable_ratio: Optional[float],
    usage_ratio: float,
    expected: bool,
) -> None:
    app_config = replace(app_config, worker=replace(app_config.worker, max_memory_pct=70))
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    loop.pod_unreclaimable_memory_ratio = lambda: unreclaimable_ratio  # type: ignore[method-assign]
    loop.pod_memory_ratio = lambda: usage_ratio  # type: ignore[method-assign]
    assert loop.has_pod_memory() is expected


def test_run_exits_when_pod_memory_stays_too_high(
    app_config: AppConfig, queue_mongo_resource: QueueMongoResource, worker_state_file_path: str
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=0)
    loop.has_pod_memory = lambda: False  # type: ignore[method-assign]
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=50)

    loop.run()  # returns instead of sleeping forever

    assert loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset="dataset", revision="revision")


def test_pod_memory_block_resets_once_memory_is_back_under_the_limit(
    app_config: AppConfig,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    monkeypatch: MonkeyPatch,
) -> None:
    frees: list[None] = []
    monkeypatch.setattr(loop_module, "free_memory", lambda: frees.append(None))
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=0)
    pod_memory_ok = iter([False, True, False])
    loop.has_pod_memory = lambda: next(pod_memory_ok, False)  # type: ignore[method-assign]

    loop.run()

    # memory was freed again for the second block instead of exiting on the first block's timer
    assert len(frees) == 2


def test_frees_memory_after_a_job_only_above_the_soft_limit(
    app_config: AppConfig,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    monkeypatch: MonkeyPatch,
) -> None:
    frees: list[None] = []
    monkeypatch.setattr(loop_module, "free_memory", lambda: frees.append(None))
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    loop._get_pod_memory_limit_bytes = lambda: 10 * 1024**3  # type: ignore[method-assign]

    loop._get_pod_memory_usage_bytes = lambda: 2 * 1024**3  # type: ignore[method-assign]  # 20%
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=50)
    assert loop.process_next_job()
    assert not frees
    loop.queue.delete_dataset_waiting_jobs("dataset")  # the follow-up jobs the first job created

    loop._get_pod_memory_usage_bytes = lambda: 6 * 1024**3  # type: ignore[method-assign]  # 60%
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision2", difficulty=50)
    assert loop.process_next_job()
    assert len(frees) == 1


def test_the_memory_watchdog_logs_the_running_job_close_to_the_limit(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    caplog: LogCaptureFixture,
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    job = loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", config="config", difficulty=50)

    with caplog.at_level(logging.WARNING):
        loop.set_worker_state(current_job_info=job.info())
        loop.log_memory_close_to_limit(0.95)
        loop.set_worker_state(current_job_info=None)
        loop.log_memory_close_to_limit(0.92)

    assert (
        f"worker memory at 95% of the pod limit, running job {JOB_TYPE} for dataset='dataset' config='config'"
        in caplog.text
    )
    assert "worker memory at 92% of the pod limit, running no job" in caplog.text


def test_the_memory_watchdog_survives_an_unexpected_error(
    app_config: AppConfig, worker_state_file_path: str, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60)
    ratios: list[object] = [OSError(24, "Too many open files"), 0.95]

    def pod_memory_ratio() -> float:
        ratio = ratios.pop(0)
        if isinstance(ratio, Exception):
            raise ratio
        assert isinstance(ratio, float)
        return ratio

    def sleep(seconds: float) -> None:
        if not ratios:
            raise SystemExit

    loop.pod_memory_ratio = pod_memory_ratio  # type: ignore[method-assign]
    monkeypatch.setattr("worker.loop.time.sleep", sleep)

    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit):
        loop._watch_memory()

    assert "worker memory at 95% of the pod limit, running no job" in caplog.text


class PidJobRunner(DummyJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        had_cache = bool(HfFileSystem._cache)
        HfFileSystem()  # fills the instance cache, like a job reading from the Hub
        yield CompleteJobResult({"pid": os.getpid(), "had_cache": had_cache})


class SlowJobRunner(DummyJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        time.sleep(10)  # the loop kills it before
        yield from super().compute()


class LockingSlowJobRunner(SlowJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        lock.git_branch(
            dataset=self.job_info["params"]["dataset"], branch="refs/convert/parquet", owner=self.job_info["job_id"]
        ).acquire()
        yield from super().compute()


class CrashingJobRunner(DummyJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        os._exit(3)
        yield from super().compute()


@pytest.mark.parametrize(
    "job_runner_class,memory_ratio,expected_error_code",
    [
        (PidJobRunner, None, None),
        (SlowJobRunner, 0.95, "JobManagerExceededMaximumMemoryError"),
        (CrashingJobRunner, None, "JobManagerCrashedError"),
    ],
)
def test_a_job_runs_in_a_child_process(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
    job_runner_class: type[DummyJobRunner],
    memory_ratio: Optional[float],
    expected_error_code: Optional[str],
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60, kill_job_memory_pct=90)
    loop.job_runner_factory._create_job_runner = lambda job_info: job_runner_class(  # type: ignore[method-assign]
        job_info=job_info, app_config=loop.app_config
    )
    loop.pod_unreclaimable_memory_ratio = lambda: memory_ratio  # type: ignore[method-assign]
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=60)
    try:
        assert loop.process_next_job()
    finally:
        loop.stop_job_children()

    response = get_response(kind=JOB_TYPE, dataset="dataset")
    assert response["error_code"] == expected_error_code
    if expected_error_code is None:
        assert response["content"]["pid"] != os.getpid()
    assert not loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset="dataset", revision="revision")


class OneConfigJobRunner(DummyJobRunner):
    def compute(self) -> Iterator[CompleteJobResult]:
        yield CompleteJobResult({"config_names": [{"dataset": "dataset", "config": "config"}]})


def test_the_children_of_a_job_run_in_a_child_process_keep_the_start_of_the_revision(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    # a first job of the revision failed: its start is kept on the cache entry, not the one of the retry job
    first_job_created_at = datetime(2026, 1, 1)
    upsert_response(
        kind=JOB_TYPE,
        dataset="dataset",
        dataset_git_revision="revision",
        content={},
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
        first_job_created_at=first_job_created_at,
    )
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60, kill_job_memory_pct=90)
    loop.job_runner_factory._create_job_runner = lambda job_info: OneConfigJobRunner(  # type: ignore[method-assign]
        job_info=job_info, app_config=loop.app_config
    )
    loop.pod_unreclaimable_memory_ratio = lambda: None  # type: ignore[method-assign]
    loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset", revision="revision", difficulty=60)
    try:
        assert loop.process_next_job()
    finally:
        loop.stop_job_children()

    children = JobDocument.objects(dataset="dataset", type__ne=JOB_TYPE)
    assert children.count() > 0
    assert {child.first_job_created_at for child in children} == {first_job_created_at}


def test_the_jobs_reuse_the_child_process(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60, kill_job_memory_pct=90)
    loop.job_runner_factory._create_job_runner = lambda job_info: PidJobRunner(  # type: ignore[method-assign]
        job_info=job_info, app_config=loop.app_config
    )
    loop._get_pod_memory_limit_bytes = lambda: 10 * 1024**3  # type: ignore[method-assign]
    monkeypatch.setattr(loop_module, "_get_private_memory_bytes", lambda pid: 0)
    contents = []
    try:
        for dataset in ["dataset1", "dataset2"]:
            loop.queue.add_job(job_type=JOB_TYPE, dataset=dataset, revision="revision", difficulty=60)
            assert loop.process_next_job()
            contents.append(get_response(kind=JOB_TYPE, dataset=dataset)["content"])
            loop.queue.delete_dataset_waiting_jobs(dataset)  # the follow-up jobs the job created
        pids = [content["pid"] for content in contents]
        assert pids[0] == pids[1] != os.getpid()
        assert not contents[1]["had_cache"]

        # a child that holds too much memory is replaced after its job
        monkeypatch.setattr(loop_module, "_get_private_memory_bytes", lambda pid: 10 * 1024**3)
        loop.queue.add_job(job_type=JOB_TYPE, dataset="dataset3", revision="revision", difficulty=60)
        assert loop.process_next_job()
        assert loop.job_child is None
        assert pids[0] in loop.exiting_job_children
    finally:
        loop.stop_job_children()
    assert not loop.exiting_job_children


def test_a_job_after_a_killed_one_runs_in_a_new_child_process(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    loop = make_loop(app_config, worker_state_file_path, max_seconds_blocked_by_pod_memory=60, kill_job_memory_pct=90)
    loop.job_runner_factory._create_job_runner = lambda job_info: (  # type: ignore[method-assign]
        SlowJobRunner if job_info["params"]["dataset"] == "greedy" else PidJobRunner
    )(job_info=job_info, app_config=loop.app_config)
    loop._get_pod_memory_limit_bytes = lambda: 10 * 1024**3  # type: ignore[method-assign]
    try:
        loop.queue.add_job(job_type=JOB_TYPE, dataset="small", revision="revision", difficulty=60)
        assert loop.process_next_job()
        first_pid = get_response(kind=JOB_TYPE, dataset="small")["content"]["pid"]
        loop.queue.delete_dataset_waiting_jobs("small")

        loop.pod_unreclaimable_memory_ratio = lambda: 0.95  # type: ignore[method-assign]
        loop.queue.add_job(job_type=JOB_TYPE, dataset="greedy", revision="revision", difficulty=60)
        assert loop.process_next_job()
        assert get_response(kind=JOB_TYPE, dataset="greedy")["error_code"] == "JobManagerExceededMaximumMemoryError"
        loop.queue.delete_dataset_waiting_jobs("greedy")

        loop.pod_unreclaimable_memory_ratio = lambda: None  # type: ignore[method-assign]
        loop.queue.add_job(job_type=JOB_TYPE, dataset="small2", revision="revision", difficulty=60)
        assert loop.process_next_job()
        assert get_response(kind=JOB_TYPE, dataset="small2")["content"]["pid"] not in (first_pid, os.getpid())
    finally:
        loop.stop_job_children()


def test_a_job_over_the_maximum_duration_is_killed_and_the_loop_runs_the_next_job(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
    worker_state_file_path: str,
) -> None:
    loop = make_loop(
        app_config,
        worker_state_file_path,
        max_seconds_blocked_by_pod_memory=60,
        kill_job_memory_pct=90,
        max_job_duration_seconds=1,
    )
    loop.job_runner_factory._create_job_runner = lambda job_info: (  # type: ignore[method-assign]
        LockingSlowJobRunner if job_info["params"]["dataset"] == "long" else PidJobRunner
    )(job_info=job_info, app_config=loop.app_config)
    loop._get_pod_memory_limit_bytes = lambda: 10 * 1024**3  # type: ignore[method-assign]
    loop.pod_unreclaimable_memory_ratio = lambda: None  # type: ignore[method-assign]
    try:
        loop.queue.add_job(job_type=JOB_TYPE, dataset="long", revision="revision", difficulty=60)
        started_at = time.monotonic()
        assert loop.process_next_job()
        assert time.monotonic() - started_at < 5
        assert get_response(kind=JOB_TYPE, dataset="long")["error_code"] == "JobManagerExceededMaximumDurationError"
        assert not loop.queue.is_job_in_process(job_type=JOB_TYPE, dataset="long", revision="revision")
        assert Lock.objects(owner__ne=None).count() == 0
        with open(worker_state_file_path, "rb") as worker_state_f:
            assert meteorjson.loads(worker_state_f.read())["current_job_info"] is None
        loop.queue.delete_dataset_waiting_jobs("long")

        loop.queue.add_job(job_type=JOB_TYPE, dataset="next", revision="revision", difficulty=60)
        assert loop.process_next_job()
        assert get_response(kind=JOB_TYPE, dataset="next")["content"]["pid"] != os.getpid()
    finally:
        loop.stop_job_children()
