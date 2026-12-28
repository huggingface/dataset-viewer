from collections.abc import Iterator
from http import HTTPStatus
from typing import Any

import pytest
import requests
from libcommon.dtos import JobInfo, Priority, Status
from libcommon.exceptions import SplitNamesFromStreamingError, StreamingRowsError
from libcommon.orchestrator import DatasetBackfillPlan
from libcommon.processing_graph import processing_graph
from libcommon.queue.jobs import JobDocument, Queue
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import CachedResponseDocument, get_response, get_response_metadata, upsert_response

from worker.config import AppConfig
from worker.dtos import CompleteJobResult, JobResult, ShortcutJobResult
from worker.job_manager import JobManager
from worker.job_runners.dataset.dataset_job_runner import DatasetJobRunner

JOB_TYPE = "dataset-config-names"
JOB_TYPE_2 = "dataset-info"
JOB_WITH_SHORTCUTS_TYPE = "dataset-init"


@pytest.fixture(autouse=True)
def prepare_and_clean_mongo(
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
) -> None:
    # prepare the database before each test, and clean it afterwards
    pass


class DummyJobRunner(DatasetJobRunner):
    @staticmethod
    def get_job_type() -> str:
        return JOB_TYPE

    def compute(self) -> Iterator[CompleteJobResult]:
        yield CompleteJobResult({"config_names": [{"dataset": self.dataset, "config": "default"}]})


class DummyJobRunnerWithShortcuts(DatasetJobRunner):
    @staticmethod
    def get_job_type() -> str:
        return JOB_WITH_SHORTCUTS_TYPE

    def compute(self) -> Iterator[JobResult]:
        yield ShortcutJobResult(
            {"config_names": [{"dataset": self.dataset, "config": "default"}]},
            {"dataset": self.dataset, "kind": "dataset-config-names", "config": None, "split": None},
        )
        yield JobResult({"key": "value"}, progress=0.5)
        yield JobResult({"key": "value"}, progress=1.0)


def test_check_type(
    app_config: AppConfig,
) -> None:
    job_id = "job_id"
    dataset = "dataset"
    revision = "revision"
    config = None
    split = None

    job_info = JobInfo(
        job_id=job_id,
        type=JOB_TYPE_2,
        params={
            "dataset": dataset,
            "revision": revision,
            "config": config,
            "split": split,
        },
        priority=Priority.NORMAL,
        difficulty=50,
        started_at=None,
    )
    with pytest.raises(ValueError):
        job_runner = DummyJobRunner(
            job_info=job_info,
            app_config=app_config,
        )
        JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)

    job_info = JobInfo(
        job_id=job_id,
        type=JOB_TYPE,
        params={
            "dataset": dataset,
            "revision": revision,
            "config": config,
            "split": split,
        },
        priority=Priority.NORMAL,
        difficulty=50,
        started_at=None,
    )
    job_runner = DummyJobRunner(
        job_info=job_info,
        app_config=app_config,
    )
    JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)


@pytest.mark.parametrize(
    "priority",
    [
        Priority.LOW,
        Priority.NORMAL,
    ],
)
def test_run_job_and_finish(priority: Priority, app_config: AppConfig) -> None:
    queue = Queue()
    assert JobDocument.objects().count() == 0
    queue.add_job(
        job_type=JOB_TYPE,
        dataset="dataset",
        revision="revision",
        config=None,
        split=None,
        priority=priority,
        difficulty=50,
    )
    job_info = queue.start_job()
    assert job_info["priority"] == priority

    job_runner = DummyJobRunner(
        job_info=job_info,
        app_config=app_config,
    )

    job_manager = JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)
    assert job_manager.priority == priority

    job_result = list(job_manager.run_job())[0]
    assert job_result["is_success"]
    assert job_result["output"] is not None
    assert job_result["output"]["content"] == {"config_names": [{"dataset": "dataset", "config": "default"}]}
    assert job_result["duration"] is not None
    assert job_result["duration"] > 0

    job_manager.save_job_result(job_result)
    job_manager.finish()

    # check that the job has been finished and deleted
    assert JobDocument.objects(pk=job_info["job_id"]).count() == 0

    # check that the cache entry has have been created
    cached_response = get_response(kind=JOB_TYPE, dataset="dataset", config=None, split=None)
    assert cached_response is not None
    assert cached_response["http_status"] == HTTPStatus.OK
    assert cached_response["error_code"] is None
    assert cached_response["content"] == {"config_names": [{"dataset": "dataset", "config": "default"}]}
    assert cached_response["dataset_git_revision"] == "revision"
    assert cached_response["job_runner_version"] == processing_graph.get_processing_step(JOB_TYPE).job_runner_version
    assert cached_response["progress"] == 1.0

    cached_entry_metadata = get_response_metadata(kind=JOB_TYPE, dataset="dataset", config=None, split=None)
    assert cached_entry_metadata is not None
    assert cached_entry_metadata["failed_runs"] == 0

    # check children jobs
    child = processing_graph.get_children(JOB_TYPE).pop()
    dataset_child_jobs = queue.get_dump_with_status(job_type=child.job_type, status=Status.WAITING)
    assert len(dataset_child_jobs) == 1
    assert dataset_child_jobs[0]["dataset"] == "dataset"
    assert dataset_child_jobs[0]["revision"] == "revision"
    assert dataset_child_jobs[0]["priority"] is priority.value


def test_run_job_and_finish_with_shortcuts(app_config: AppConfig) -> None:
    queue = Queue()
    assert JobDocument.objects().count() == 0
    queue.add_job(
        job_type=JOB_WITH_SHORTCUTS_TYPE,
        dataset="dataset",
        revision="revision",
        config=None,
        split=None,
        priority=Priority.NORMAL,
        difficulty=50,
    )
    job_info = queue.start_job()

    job_runner = DummyJobRunnerWithShortcuts(
        job_info=job_info,
        app_config=app_config,
    )

    job_manager = JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)

    job_results = job_manager.run_job()
    for job_result in job_results:
        job_manager.save_job_result(job_result)
    job_manager.finish()

    # check that the job has been finished and deleted
    assert JobDocument.objects(pk=job_info["job_id"]).count() == 0

    # check that the cache entry has been created
    cached_response = get_response(kind=JOB_WITH_SHORTCUTS_TYPE, dataset="dataset", config=None, split=None)
    assert cached_response is not None
    assert cached_response["http_status"] == HTTPStatus.OK
    assert cached_response["error_code"] is None
    assert cached_response["content"] == {"key": "value"}
    assert cached_response["dataset_git_revision"] == "revision"
    assert (
        cached_response["job_runner_version"]
        == processing_graph.get_processing_step(JOB_WITH_SHORTCUTS_TYPE).job_runner_version
    )
    assert cached_response["progress"] == 1.0

    cached_entry_metadata = get_response_metadata(
        kind=JOB_WITH_SHORTCUTS_TYPE, dataset="dataset", config=None, split=None
    )
    assert cached_entry_metadata is not None
    assert cached_entry_metadata["failed_runs"] == 0

    # check that the shortcut cache entry has been created
    cached_response = get_response(kind=JOB_TYPE, dataset="dataset", config=None, split=None)
    assert cached_response is not None
    shortcut_entry = CachedResponseDocument.objects(kind=JOB_TYPE, dataset="dataset").get()
    assert shortcut_entry.first_job_created_at is not None
    assert shortcut_entry.first_job_created_at == job_info.get("first_job_created_at")
    assert cached_response["http_status"] == HTTPStatus.OK
    assert cached_response["error_code"] is None
    assert cached_response["content"] == {"config_names": [{"dataset": "dataset", "config": "default"}]}
    assert cached_response["dataset_git_revision"] == "revision"
    assert (
        cached_response["job_runner_version"]
        == processing_graph.get_processing_step(JOB_WITH_SHORTCUTS_TYPE).job_runner_version
    )
    assert cached_response["progress"] == 1.0

    cached_entry_metadata = get_response_metadata(
        kind=JOB_WITH_SHORTCUTS_TYPE, dataset="dataset", config=None, split=None
    )
    assert cached_entry_metadata is not None
    assert cached_entry_metadata["failed_runs"] == 0

    # the backfill doesn't see the shortcut entry as outdated by its parent
    plan = DatasetBackfillPlan(dataset="dataset", revision="revision")
    assert not any(
        artifact_state.processing_step.name == JOB_TYPE
        for artifact_state in plan.cache_status.cache_is_outdated_by_parent.values()
    )

    # check children jobs
    children = processing_graph.get_children(JOB_WITH_SHORTCUTS_TYPE)
    assert any(child.job_type == JOB_TYPE for child in children)
    assert len(children) > 1
    # dataset-config-names is done using a shortcut but not others like dataset-filetypes
    dataset_child_jobs = queue.get_dump_with_status(job_type=JOB_TYPE, status=Status.WAITING)
    assert len(dataset_child_jobs) == 0
    for child in children:
        if child.job_type != JOB_TYPE:
            dataset_child_jobs = queue.get_dump_with_status(job_type=child.job_type, status=Status.WAITING)
            assert len(dataset_child_jobs) == 1
    # dataset-config-names children should be in the queue
    children = processing_graph.get_children(JOB_TYPE)
    for child in children:
        dataset_child_jobs = queue.get_dump_with_status(job_type=child.job_type, status=Status.WAITING)
        assert len(dataset_child_jobs) == 1


def test_job_runner_set_stuck(app_config: AppConfig) -> None:
    dataset = "dataset"
    revision = "revision"
    message = "I'm crashed :("
    reason = "crashed"
    failed_runs = 2

    upsert_response(
        kind="dataset-config-names",
        dataset=dataset,
        config=None,
        split=None,
        content={},
        dataset_git_revision=revision,
        job_runner_version=processing_graph.get_processing_step("dataset-config-names").job_runner_version,
        progress=1.0,
        http_status=HTTPStatus.OK,
        failed_runs=failed_runs,
    )

    queue = Queue()
    assert JobDocument.objects().count() == 0
    queue.add_job(
        job_type="dataset-config-names",
        dataset=dataset,
        revision=revision,
        priority=Priority.NORMAL,
        difficulty=50,
    )
    job_info = queue.start_job()

    job_runner = DummyJobRunner(
        job_info=job_info,
        app_config=app_config,
    )

    job_manager = JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)

    job_manager.set_stuck(message=message, reason=reason)
    response = CachedResponseDocument.objects()[0]
    expected_error = {"error": message}
    assert response.http_status == HTTPStatus.NOT_IMPLEMENTED
    assert response.error_code == "JobManagerCrashedError"
    assert response.dataset == dataset
    assert response.dataset_git_revision == revision
    assert response.content == expected_error
    assert response.details == expected_error
    assert response.failed_runs == failed_runs + 1
    # TODO: check if it stores the correct dataset git sha and job version when it's implemented


@pytest.mark.parametrize(
    "content",
    [
        # BSON refuses the NULL byte in a key
        {"frequencies": {"a\x00b": 1}},
        # BSON only stores signed integers of up to 8 bytes (meteorjson, which checks the size before, refuses 2**64)
        {"rows": [{"row": {"id": 2**63}}]},
        # the server refuses a document over 16 MiB that the driver lets through
        {"text": "a" * (16 * 1024 * 1024 - 100)},
    ],
)
def test_save_job_result_not_storable(app_config: AppConfig, content: dict[str, Any]) -> None:
    queue = Queue()
    queue.add_job(
        job_type=JOB_TYPE,
        dataset="dataset",
        revision="revision",
        config=None,
        split=None,
        priority=Priority.NORMAL,
        difficulty=50,
    )
    job_info = queue.start_job()
    job_manager = JobManager(
        job_info=job_info, app_config=app_config, job_runner=DummyJobRunner(job_info=job_info, app_config=app_config)
    )

    job_manager.save_job_result(
        {
            "job_info": job_info,
            "job_runner_version": job_manager.job_runner_version,
            "is_success": True,
            "output": {
                "content": content,
                "http_status": HTTPStatus.OK,
                "error_code": None,
                "details": None,
                "progress": 1.0,
            },
            "duration": 1.0,
        }
    )
    job_manager.finish()

    assert JobDocument.objects(pk=job_info["job_id"]).count() == 0
    response = CachedResponseDocument.objects(kind=JOB_TYPE, dataset="dataset").get()
    assert response.http_status == HTTPStatus.NOT_IMPLEMENTED
    assert response.error_code == "ResponseNotStorableError"
    assert response.content == {"error": "The response could not be stored in the cache."}
    assert response.failed_runs == 1


class FailingJobRunner(DatasetJobRunner):
    error: Exception

    @staticmethod
    def get_job_type() -> str:
        return JOB_TYPE

    def compute(self) -> Iterator[CompleteJobResult]:
        raise self.error


def raised_from(error: Exception, cause: Exception) -> Exception:
    try:
        raise error from cause
    except Exception as err:
        return err


@pytest.mark.parametrize(
    "error,expected_error_code",
    [
        (requests.exceptions.ConnectionError("Failed to resolve 'huggingface.co'"), "HfHubError"),
        # a job runner wrapped the network error in an error of its step
        (raised_from(SplitNamesFromStreamingError("Cannot get the split names"), TimeoutError()), "HfHubError"),
        (ValueError("The TAR archives of the dataset should be in WebDataset format"), "UnexpectedError"),
        # already retried
        (raised_from(StreamingRowsError("Cannot load the dataset split"), TimeoutError()), "StreamingRowsError"),
    ],
)
def test_run_job_retries_the_network_errors(app_config: AppConfig, error: Exception, expected_error_code: str) -> None:
    queue = Queue()
    queue.add_job(
        job_type=JOB_TYPE,
        dataset="dataset",
        revision="revision",
        config=None,
        split=None,
        priority=Priority.NORMAL,
        difficulty=50,
    )
    job_info = queue.start_job()
    job_runner = FailingJobRunner(job_info=job_info, app_config=app_config)
    job_runner.error = error
    job_manager = JobManager(job_info=job_info, app_config=app_config, job_runner=job_runner)

    job_result = list(job_manager.run_job())[0]
    assert not job_result["is_success"]
    assert job_result["output"] is not None
    assert job_result["output"]["error_code"] == expected_error_code
