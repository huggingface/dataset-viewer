import asyncio
import logging
import os
import subprocess  # nosec
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch
from urllib.request import urlopen

import meteorjson
import pytest
import pytz
from filelock import FileLock
from libcommon.dtos import JobInfo, Priority, Status
from libcommon.queue.jobs import JobDocument, JobDoesNotExistError, Queue
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import CachedResponseDocument, get_response, upsert_response
from libcommon.storage import StrPath
from libcommon.storage_client import StorageClient
from libcommon.utils import get_datetime
from mirakuru import ProcessExitedWithError, TimeoutExpired
from pymongo.errors import AutoReconnect
from pytest import fixture

from worker.config import AppConfig
from worker.executor import WorkerExecutor, every
from worker.job_runner_factory import JobRunnerFactory
from worker.loop import Loop
from worker.resources import LibrariesResource
from worker.shared import WorkerState

_TIME = int(os.environ.get("WORKER_TEST_TIME", int(time.time() * 10e3)))


def get_job_info(prefix: str = "base") -> JobInfo:
    job_id = prefix.encode().hex()
    assert len(job_id) <= 24, "please choose a smaller prefix"
    return JobInfo(
        job_id=job_id + "0" * (24 - len(job_id)),
        type="dataset-config-names",
        params={
            "dataset": f"DVUser/{prefix}_dataset_{_TIME}",
            "revision": "revision",
            "config": "default",
            "split": "train",
        },
        priority=Priority.LOW,
        difficulty=50,
        started_at=None,
    )


def write_worker_state(worker_state: WorkerState, worker_state_file_path: str) -> None:
    with FileLock(worker_state_file_path + ".lock"):
        with open(worker_state_file_path, "wb") as worker_state_f:
            worker_state_f.write(meteorjson.dumps(worker_state))


def start_worker_loop() -> None:
    app_config = AppConfig.from_env()
    if not app_config.worker.state_file_path:
        raise ValueError("Failed to get worker state because 'state_file_path' is missing.")
    if "--print-worker-state-path" in sys.argv:
        print(app_config.worker.state_file_path, flush=True)
    current_job_info = get_job_info()
    worker_state = WorkerState(current_job_info=current_job_info, last_updated=get_datetime())
    write_worker_state(worker_state, app_config.worker.state_file_path)


def start_worker_loop_that_crashes() -> None:
    app_config = AppConfig.from_env()
    if not app_config.worker.state_file_path:
        raise ValueError("Failed to get worker state because 'state_file_path' is missing.")
    if "--print-worker-state-path" in sys.argv:
        print(app_config.worker.state_file_path, flush=True)
    raise RuntimeError("Tried to run a bad worker loop")


def start_worker_loop_that_times_out() -> None:
    time.sleep(20)


def start_worker_loop_with_long_job() -> None:
    app_config = AppConfig.from_env()
    if not app_config.worker.state_file_path:
        raise ValueError("Failed to get worker state because 'state_file_path' is missing.")
    if "--print-worker-state-path" in sys.argv:
        print(app_config.worker.state_file_path, flush=True)
    current_job_info = get_job_info("long")
    with QueueMongoResource(database=app_config.queue.mongo_database, host=app_config.queue.mongo_url):
        current_job = JobDocument.objects(pk=current_job_info["job_id"]).get()
        assert current_job.started_at is not None
        # as in the loop: the job info of a started job has its start date, written to the state file as a string
        current_job_info["started_at"] = current_job.started_at
        worker_state = WorkerState(
            current_job_info=current_job_info, last_updated=pytz.UTC.localize(current_job.started_at)
        )
        if current_job.status == Status.STARTED:
            write_worker_state(worker_state, app_config.worker.state_file_path)
            time.sleep(20)
            Queue().finish_job(current_job_info["job_id"])


@fixture
def set_worker_state(request: pytest.FixtureRequest, worker_state_file_path: str) -> Iterator[WorkerState]:
    job_info = getattr(request, "param", get_job_info())
    worker_state = WorkerState(current_job_info=job_info, last_updated=get_datetime(), results_saved=False)
    write_worker_state(worker_state, worker_state_file_path)
    yield worker_state
    os.remove(worker_state_file_path)


@fixture
def set_just_started_job_in_queue(queue_mongo_resource: QueueMongoResource) -> Iterator[JobDocument]:
    job_info = get_job_info()
    try:
        JobDocument.get(job_id=job_info["job_id"]).delete()
    except JobDoesNotExistError:
        pass
    created_at = get_datetime()
    job = JobDocument(
        pk=job_info["job_id"],
        type=job_info["type"],
        dataset=job_info["params"]["dataset"],
        revision=job_info["params"]["revision"],
        config=job_info["params"]["config"],
        split=job_info["params"]["split"],
        unicity_id=job_info["job_id"],
        namespace="user",
        priority=job_info["priority"],
        status=Status.STARTED,
        created_at=created_at,
        started_at=created_at + timedelta(microseconds=1),
        difficulty=job_info["difficulty"],
    )
    job.save()
    yield job
    job.delete()


@fixture
def set_long_running_job_in_queue(
    app_config: AppConfig, queue_mongo_resource: QueueMongoResource
) -> Iterator[JobDocument]:
    job_info = get_job_info("long")
    try:
        JobDocument.get(job_id=job_info["job_id"]).delete()
    except JobDoesNotExistError:
        pass
    created_at = get_datetime() - timedelta(days=1)
    last_heartbeat = get_datetime() - timedelta(seconds=app_config.worker.heartbeat_interval_seconds)
    job = JobDocument(
        pk=job_info["job_id"],
        type=job_info["type"],
        dataset=job_info["params"]["dataset"],
        revision=job_info["params"]["revision"],
        config=job_info["params"]["config"],
        split=job_info["params"]["split"],
        unicity_id=job_info["job_id"],
        namespace="user",
        priority=job_info["priority"],
        status=Status.STARTED,
        created_at=created_at,
        started_at=created_at + timedelta(milliseconds=1),
        last_heartbeat=last_heartbeat,
        difficulty=job_info["difficulty"],
    )
    job.save()
    yield job
    job.delete()


@fixture
def set_zombie_job_in_queue(queue_mongo_resource: QueueMongoResource) -> Iterator[JobDocument]:
    if not queue_mongo_resource.is_available():
        raise RuntimeError("Mongo resource is not available")
    job_info = get_job_info("zombie")
    try:
        JobDocument.get(job_id=job_info["job_id"]).delete()
    except JobDoesNotExistError:
        pass
    created_at = get_datetime() - timedelta(days=1)
    job = JobDocument(
        pk=job_info["job_id"],
        type=job_info["type"],
        dataset=job_info["params"]["dataset"],
        revision=job_info["params"]["revision"],
        config=job_info["params"]["config"],
        split=job_info["params"]["split"],
        unicity_id=job_info["job_id"],
        namespace="user",
        priority=job_info["priority"],
        status=Status.STARTED,
        created_at=created_at,
        started_at=created_at + timedelta(milliseconds=1),
        last_heartbeat=created_at + timedelta(milliseconds=2),
        difficulty=job_info["difficulty"],
    )
    job.save()
    yield job
    job.delete()


@fixture
def set_terminated_job_in_queue(queue_mongo_resource: QueueMongoResource) -> Iterator[JobDocument]:
    """Simulate a job that received SIGTERM (has terminated_at) but didn't finish before SIGKILL.
    The job has no heartbeat after termination, mimicking the real-world scenario where
    SIGKILL arrived before the job could complete or update its heartbeat."""
    if not queue_mongo_resource.is_available():
        raise RuntimeError("Mongo resource is not available")
    job_info = get_job_info("terminated")
    try:
        JobDocument.get(job_id=job_info["job_id"]).delete()
    except JobDoesNotExistError:
        pass
    now = get_datetime()
    terminated_at = now - timedelta(seconds=20)  # terminated 20 seconds ago
    last_heartbeat = terminated_at - timedelta(seconds=1)  # last heartbeat was before SIGTERM
    job = JobDocument(
        pk=job_info["job_id"],
        type=job_info["type"],
        dataset=job_info["params"]["dataset"],
        revision=job_info["params"]["revision"],
        config=job_info["params"]["config"],
        split=job_info["params"]["split"],
        unicity_id=job_info["job_id"],
        namespace="user",
        priority=job_info["priority"],
        status=Status.STARTED,
        created_at=now - timedelta(days=1),
        started_at=now - timedelta(days=1) + timedelta(milliseconds=1),
        last_heartbeat=last_heartbeat,
        terminated_at=terminated_at,
        difficulty=job_info["difficulty"],
    )
    job.save()
    yield job
    job.delete()


@fixture
def job_runner_factory(
    app_config: AppConfig,
    libraries_resource: LibrariesResource,
    parquet_metadata_directory: StrPath,
    statistics_cache_directory: StrPath,
    tmp_path: Path,
) -> JobRunnerFactory:
    storage_client = StorageClient(
        protocol="file",
        storage_root=str(tmp_path / "assets"),
        base_url=app_config.assets.base_url,
        overwrite=True,  # all the job runners will overwrite the files
    )
    return JobRunnerFactory(
        app_config=app_config,
        hf_datasets_cache=libraries_resource.hf_datasets_cache,
        parquet_metadata_directory=parquet_metadata_directory,
        statistics_cache_directory=statistics_cache_directory,
        storage_client=storage_client,
    )


@fixture
def executor(
    app_config: AppConfig,
    worker_state_file_path: str,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
) -> Iterator[WorkerExecutor]:
    worker_executor = WorkerExecutor(app_config, state_file_path=worker_state_file_path)
    yield worker_executor
    worker_executor.stop()


def test_the_executor_does_not_import_the_job_runners() -> None:
    # they would double the memory of the executor process, which only supervises the loop
    code = (
        "import sys, worker.main;"
        " print(sorted(m for m in sys.modules if m.startswith(('worker.job_runners', 'worker.job_runner_factory'))))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.splitlines()[-1] == "[]"  # fitz prints a deprecation warning before


def test_executor_get_state(
    executor: WorkerExecutor,
    set_worker_state: WorkerState,
) -> None:
    assert executor.get_state() == set_worker_state


def test_executor_get_empty_state(
    executor: WorkerExecutor,
) -> None:
    assert executor.get_state() is None


def test_executor_heartbeat(
    executor: WorkerExecutor,
    set_just_started_job_in_queue: JobDocument,
    set_worker_state: WorkerState,
) -> None:
    current_job = set_just_started_job_in_queue
    assert current_job.last_heartbeat is None
    executor.heartbeat()
    current_job.reload()
    assert current_job.last_heartbeat is not None
    last_heartbeat_datetime = pytz.UTC.localize(current_job.last_heartbeat)
    assert last_heartbeat_datetime >= get_datetime() - timedelta(seconds=1)


def test_executor_kill_stuck_jobs(
    executor: WorkerExecutor,
    set_just_started_job_in_queue: JobDocument,
    set_long_running_job_in_queue: JobDocument,
    set_zombie_job_in_queue: JobDocument,
    tmp_dataset_repo_factory: Callable[[str], str],
) -> None:
    zombie = set_zombie_job_in_queue
    normal_job = set_just_started_job_in_queue
    tmp_dataset_repo_factory(zombie.dataset)
    executor.kill_stuck_jobs()
    assert JobDocument.objects(pk=zombie.pk).count() == 0
    assert JobDocument.objects(pk=normal_job.pk).get().status == Status.STARTED
    response = CachedResponseDocument.objects()[0]
    expected_error = {
        "error": "Job manager crashed while running this job (missing heartbeats).",
    }
    assert response.http_status == HTTPStatus.NOT_IMPLEMENTED
    assert response.error_code == "JobManagerCrashedError"
    assert response.dataset == zombie.dataset
    assert response.config == zombie.config
    assert response.split == zombie.split
    assert response.content == expected_error
    assert response.details == expected_error


@pytest.mark.asyncio
def test_executor_start(
    executor: WorkerExecutor,
    set_just_started_job_in_queue: JobDocument,
    set_zombie_job_in_queue: JobDocument,
    tmp_dataset_repo_factory: Callable[[str], str],
) -> None:
    zombie = set_zombie_job_in_queue
    tmp_dataset_repo_factory(zombie.dataset)
    # tmp_dataset_repo_factory(zombie.dataset)
    with patch.object(executor, "heartbeat", wraps=executor.heartbeat) as heartbeat_mock:
        with patch.object(executor, "kill_stuck_jobs", wraps=executor.kill_stuck_jobs) as kill_stuck_jobs_mock:
            with (
                patch("worker.executor.START_WORKER_LOOP_PATH", __file__),
                patch.dict(os.environ, {"WORKER_TEST_TIME": str(_TIME)}),
            ):
                executor.start()
    current_job = set_just_started_job_in_queue
    assert current_job is not None
    assert str(current_job.pk) == get_job_info()["job_id"]
    assert heartbeat_mock.call_count > 0
    assert JobDocument.objects(pk=set_just_started_job_in_queue.pk).get().last_heartbeat is not None
    assert kill_stuck_jobs_mock.call_count > 0
    assert JobDocument.objects(pk=set_zombie_job_in_queue.pk).count() == 0


def test_executor_kill_terminated_jobs(
    executor: WorkerExecutor,
    set_terminated_job_in_queue: JobDocument,
    tmp_dataset_repo_factory: Callable[[str], str],
) -> None:
    """Test that kill_stuck_jobs() detects jobs that received SIGTERM but didn't finish before SIGKILL."""
    terminated_job = set_terminated_job_in_queue
    tmp_dataset_repo_factory(terminated_job.dataset)

    # Verify the job is in the expected state before the test
    terminated_job.reload()
    assert terminated_job.terminated_at is not None
    assert terminated_job.status == Status.STARTED

    # Run kill_stuck_jobs (which now handles both zombies and terminated jobs)
    executor.kill_stuck_jobs()

    # Job should be deleted (stuck)
    assert JobDocument.objects(pk=terminated_job.pk).count() == 0

    # Verify the cached error has the correct SIGTERM message
    responses = CachedResponseDocument.objects()
    assert len(responses) == 1
    response = responses[0]
    expected_message = "The worker was restarted while running this job. The job will be retried later."
    expected_error = {"error": expected_message}
    assert response.http_status == HTTPStatus.NOT_IMPLEMENTED
    assert response.error_code == "JobManagerTerminatedError"
    assert response.dataset == terminated_job.dataset
    assert response.config == terminated_job.config
    assert response.split == terminated_job.split
    assert response.content == expected_error
    assert response.details == expected_error


def test_executor_sigterm_stop_records_termination(
    executor: WorkerExecutor,
    set_just_started_job_in_queue: JobDocument,
    set_worker_state: WorkerState,
) -> None:
    """Test that sigterm_stop() records the termination timestamp on the current job."""
    job = set_just_started_job_in_queue
    job.reload()
    assert job.terminated_at is None

    # Call sigterm_stop (simulating SIGTERM signal)
    # We need to create a mock web_app_executor to avoid the alive check error
    with patch.object(executor, "is_webapp_alive", return_value=True):
        executor.sigterm_stop(web_app_executor=None)  # type: ignore[arg-type]

    # The job should now have terminated_at set
    job.reload()
    assert job.terminated_at is not None

    # Also verify the state file was read (no exception raised)
    assert executor.get_state() is not None


@pytest.mark.parametrize("set_worker_state", [get_job_info(), None], ids=["busy", "idle"], indirect=True)
def test_executor_sigterm_stop_creates_sigterm_file(
    app_config: AppConfig,
    executor: WorkerExecutor,
    job_runner_factory: JobRunnerFactory,
    set_just_started_job_in_queue: JobDocument,
    set_worker_state: WorkerState,
    worker_state_file_path: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test that sigterm_stop() creates a 'sigterm' file next to the state file directory.

    An idle worker loop must stop too, else it starts a job that the SIGKILL interrupts.
    """
    sigterm_file_path = os.path.join(os.path.dirname(worker_state_file_path), "sigterm")

    # Verify the sigterm file does not exist before calling sigterm_stop
    assert not os.path.exists(sigterm_file_path)

    # Call sigterm_stop (simulating SIGTERM signal)
    with patch.object(executor, "is_webapp_alive", return_value=True):
        executor.sigterm_stop(web_app_executor=None)  # type: ignore[arg-type]

    # Verify the sigterm file was created
    assert os.path.exists(sigterm_file_path)

    # Make sure the loop stops gracefully
    caplog.set_level(logging.WARNING)
    Loop(job_runner_factory=job_runner_factory, app_config=app_config, state_file_path=worker_state_file_path).run()
    assert "gracefully" in caplog.text

    # Cleanup
    os.remove(sigterm_file_path)


@pytest.mark.parametrize(
    "bad_worker_loop_type", ["start_worker_loop_that_crashes", "start_worker_loop_that_times_out"]
)
def test_executor_raises_on_bad_worker(executor: WorkerExecutor, bad_worker_loop_type: str) -> None:
    with patch.dict(os.environ, {"WORKER_LOOP_TYPE": bad_worker_loop_type}):
        with (
            patch("worker.executor.START_WORKER_LOOP_PATH", __file__),
            patch.dict(os.environ, {"WORKER_TEST_TIME": str(_TIME)}),
        ):
            with pytest.raises((ProcessExitedWithError, TimeoutExpired)):
                executor.start()


def test_executor_stops_on_long_job(
    executor: WorkerExecutor,
    tmp_dataset_repo_factory: Callable[[str], str],
    set_long_running_job_in_queue: JobDocument,
    set_just_started_job_in_queue: JobDocument,
) -> None:
    long_job = set_long_running_job_in_queue
    tmp_dataset_repo_factory(long_job.dataset)
    with patch.dict(os.environ, {"WORKER_LOOP_TYPE": "start_worker_loop_with_long_job"}):
        with patch.object(executor, "max_seconds_without_heartbeat_for_zombies", -1):  # don't kill normal_job
            with patch.object(
                executor, "kill_long_job_interval_seconds", 0.1
            ):  # make sure it has the time to kill the job
                with (
                    patch("worker.executor.START_WORKER_LOOP_PATH", __file__),
                    patch.dict(os.environ, {"WORKER_TEST_TIME": str(_TIME)}),
                ):
                    executor.start()

    assert long_job is not None
    assert str(long_job.pk) == get_job_info("long")["job_id"]
    assert JobDocument.objects(pk=long_job.pk).count() == 0, "must be deleted because too long"

    responses = CachedResponseDocument.objects(error_code="JobManagerExceededMaximumDurationError")
    assert len(responses) == 1
    response = responses[0]
    expected_error = {
        "error": "Job manager was killed while running this job (job exceeded maximum duration).",
    }
    assert response.http_status == HTTPStatus.NOT_IMPLEMENTED
    assert response.error_code == "JobManagerExceededMaximumDurationError"
    assert response.dataset == long_job.dataset
    assert response.config == long_job.config
    assert response.split == long_job.split
    assert response.content == expected_error
    assert response.details == expected_error


@pytest.mark.parametrize("kill_job_memory_pct,killed", [(0, True), (90, False)])
def test_kill_long_job_leaves_the_long_jobs_of_a_job_child_to_the_loop(
    executor: WorkerExecutor,
    worker_state_file_path: str,
    set_just_started_job_in_queue: JobDocument,
    kill_job_memory_pct: int,
    killed: bool,
) -> None:
    executor.app_config = replace(
        executor.app_config, worker=replace(executor.app_config.worker, kill_job_memory_pct=kill_job_memory_pct)
    )
    last_updated = get_datetime() - timedelta(seconds=executor.max_job_duration_seconds + 1)
    write_worker_state(WorkerState(current_job_info=get_job_info(), last_updated=last_updated), worker_state_file_path)
    worker_loop_executor = Mock()

    with patch("worker.executor.JobManager") as job_manager_class:
        executor.kill_long_job(worker_loop_executor)

    assert worker_loop_executor.stop.called is killed
    assert job_manager_class.return_value.set_exceeded_maximum_duration.called is killed


@pytest.mark.parametrize(
    "job_is_started,result_is_saved,expected_error_code",
    [
        (True, False, "JobManagerExceededMaximumDurationError"),
        # the loop was stuck after the job saved its result (eg. in finish_job)
        (True, True, None),
        # the state is older than the end of the job
        (False, True, None),
    ],
)
def test_kill_long_job_does_not_overwrite_a_saved_result(
    executor: WorkerExecutor,
    worker_state_file_path: str,
    set_long_running_job_in_queue: JobDocument,
    job_is_started: bool,
    result_is_saved: bool,
    expected_error_code: Optional[str],
) -> None:
    long_job = set_long_running_job_in_queue
    job_info = long_job.info()
    if result_is_saved:
        upsert_response(
            kind=long_job.type,
            dataset=long_job.dataset,
            config=long_job.config,
            split=long_job.split,
            dataset_git_revision=long_job.revision,
            content={"config_names": []},
            http_status=HTTPStatus.OK,
        )
    if not job_is_started:
        Queue().finish_job(job_id=job_info["job_id"])
    last_updated = get_datetime() - timedelta(seconds=executor.max_job_duration_seconds + 1)
    write_worker_state(
        WorkerState(current_job_info=job_info, last_updated=last_updated, results_saved=result_is_saved),
        worker_state_file_path,
    )

    executor.kill_long_job(Mock())

    response = get_response(kind=long_job.type, dataset=long_job.dataset, config=long_job.config, split=long_job.split)
    assert response["error_code"] == expected_error_code
    assert JobDocument.objects(pk=long_job.pk).count() == 0


def test_get_state_gives_back_the_types_of_the_job_info(executor: WorkerExecutor, worker_state_file_path: str) -> None:
    # the loop writes the state as JSON, where the dates of the job are strings: kill_long_job then failed to compute
    # the duration of the job, and the job stayed started
    started_at = get_datetime()
    job_info = get_job_info()
    job_info["started_at"] = started_at
    job_info["created_at"] = started_at - timedelta(seconds=1)
    job_info["first_job_created_at"] = None
    write_worker_state(WorkerState(current_job_info=job_info, last_updated=get_datetime()), worker_state_file_path)

    worker_state = executor.get_state()

    assert worker_state is not None
    assert worker_state["current_job_info"] == job_info
    assert isinstance(worker_state["current_job_info"]["started_at"], datetime)
    assert worker_state["current_job_info"]["priority"] is Priority.LOW


def test_executor_web_app_answers_after_a_pipe_buffer_of_logs(
    executor: WorkerExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    # uvicorn logs the full URL of each request to its stdout: these long URLs write more than a 64 KiB pipe
    # buffer, which blocked the web app while nobody read its stdout.
    monkeypatch.setenv("WORKER_UVICORN_NUM_WORKERS", "1")  # as in prod, and it starts twice as fast
    with executor._create_web_app_executor() as web_app:
        url = f"http://{web_app.host}:{web_app.port}/healthcheck?padding={'x' * 4_096}"
        for _ in range(64):
            with urlopen(url, timeout=5) as response:
                assert response.status == HTTPStatus.OK


if __name__ == "__main__":
    worker_loop_type = os.environ.get("WORKER_LOOP_TYPE", "start_worker_loop")
    if worker_loop_type == "start_worker_loop_that_crashes":
        start_worker_loop_that_crashes()
    elif worker_loop_type == "start_worker_loop_that_times_out":
        start_worker_loop_that_times_out()
    elif worker_loop_type == "start_worker_loop_with_long_job":
        start_worker_loop_with_long_job()
    else:
        start_worker_loop()


def test_every_keeps_running_after_a_transient_database_error() -> None:
    results: Iterator[Optional[Exception]] = iter([AutoReconnect("primary stepped down"), None])

    def func() -> bool:
        result = next(results)
        if result is not None:
            raise result
        return False

    asyncio.run(every(func, seconds=0, stop_on=False))  # returns at False, after the error


def test_every_raises_the_other_errors() -> None:
    def func() -> None:
        raise ValueError("not a database error")

    with pytest.raises(ValueError):
        asyncio.run(every(func, seconds=0))
