# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Optional
from unittest.mock import patch

import pytest
import pytz
from pymongo.collection import Collection
from pymongo.database import Database

from libcommon.constants import QUEUE_STARTED_JOB_UNICITY_INDEX_NAME, QUEUE_TTL_SECONDS
from libcommon.dtos import JobInfo, Priority, Status, WorkerSize
from libcommon.queue.dataset_blockages import DATASET_STATUS_NORMAL, block_dataset
from libcommon.queue.jobs import (
    FAIRNESS_CACHE_TTL_SECONDS,
    AlreadyStartedJobError,
    EmptyQueueError,
    JobDocument,
    JobDoesNotExistError,
    NoWaitingJobError,
    Queue,
)
from libcommon.queue.lock import Lock
from libcommon.queue.metrics import JobTotalMetricDocument, WorkerSizeJobsCountDocument
from libcommon.queue.past_jobs import JOB_DURATION_MIN_SECONDS, PastJobDocument
from libcommon.resources import QueueMongoResource
from libcommon.utils import get_datetime


def assert_metric_jobs_per_type(
    job_type: str, status: str, total: int, dataset_status: str = DATASET_STATUS_NORMAL
) -> None:
    metric = JobTotalMetricDocument.objects(job_type=job_type, status=status, dataset_status=dataset_status).first()
    assert metric is not None
    assert metric.total == total


def assert_metric_jobs_per_worker(worker_size: str, jobs_count: int) -> None:
    metric = WorkerSizeJobsCountDocument.objects(worker_size=worker_size).first()
    assert metric is not None, metric
    assert metric.jobs_count == jobs_count, metric.jobs_count


def get_metrics_per_worker() -> dict[str, int]:
    return {metric.worker_size.value: metric.jobs_count for metric in WorkerSizeJobsCountDocument.objects()}


def assert_past_jobs_number(count: int) -> None:
    assert PastJobDocument.objects().count() == count


def get_old_datetime() -> datetime:
    # Beware: the TTL index is set to 10 minutes. So it will delete the finished jobs after 10 minutes.
    # We have to use a datetime that is not older than 10 minutes.
    return get_datetime() - timedelta(seconds=(QUEUE_TTL_SECONDS / 2))


def get_future_datetime() -> datetime:
    return get_datetime() + timedelta(seconds=JOB_DURATION_MIN_SECONDS * 2)


@pytest.fixture(autouse=True)
def queue_mongo_resource_autouse(queue_mongo_resource: QueueMongoResource) -> QueueMongoResource:
    return queue_mongo_resource


def test_add_job() -> None:
    test_type = "test_type"
    test_dataset = "test_dataset"
    test_revision = "test_revision"
    test_difficulty = 50

    # get the queue
    queue = Queue()
    assert JobTotalMetricDocument.objects().count() == 0
    assert WorkerSizeJobsCountDocument.objects().count() == 0
    assert_past_jobs_number(0)

    # add a job
    job1 = queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)

    # a second call adds a second waiting job
    job2 = queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    assert queue.is_job_in_process(job_type=test_type, dataset=test_dataset, revision=test_revision)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=2)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=2)

    # get and start a job the second one should have been picked
    job_info = queue.start_job()
    assert job2.reload().status == Status.STARTED
    assert job_info["type"] == test_type
    assert job_info["params"]["dataset"] == test_dataset
    assert job_info["params"]["revision"] == test_revision
    assert job_info["params"]["config"] is None
    assert job_info["params"]["split"] is None
    # it should have deleted the other waiting jobs for the same unicity_id
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # and the first job should have been deleted
    assert JobDocument.objects(pk=job1.pk).count() == 0
    assert queue.is_job_in_process(job_type=test_type, dataset=test_dataset, revision=test_revision)
    # adding the job while the first one has not finished yet adds another waiting job
    # (there are no limits to the number of waiting jobs)
    job3 = queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    assert job3.status == Status.WAITING
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)

    with pytest.raises(EmptyQueueError):
        # but: it's not possible to start two jobs with the same arguments
        queue.start_job()
    # finish the first job
    assert_past_jobs_number(0)
    queue.finish_job(job_id=job_info["job_id"])
    assert_past_jobs_number(0)
    # ^ the duration is too short, it's ignored

    # the queue is not empty
    assert queue.is_job_in_process(job_type=test_type, dataset=test_dataset, revision=test_revision)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=0)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)

    # process the third job
    job_info = queue.start_job()
    other_job_id = ("1" if job_info["job_id"][0] == "0" else "0") + job_info["job_id"][1:]
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # trying to finish another job fails silently (with a log)
    queue.finish_job(job_id=other_job_id)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # finish it (but changing the start date, so that an entry is created in pastJobs)
    with patch("libcommon.queue.jobs.get_datetime", get_future_datetime):
        queue.finish_job(job_id=job_info["job_id"])
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=0)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # the queue is empty
    assert not queue.is_job_in_process(job_type=test_type, dataset=test_dataset, revision=test_revision)
    with pytest.raises(EmptyQueueError):
        # an error is raised if we try to start a job
        queue.start_job()

    # one long finished job
    assert_past_jobs_number(1)


def test_finish_job_blocked() -> None:
    test_type = "test_type"
    test_dataset = "test_dataset"
    test_revision = "test_revision"
    test_difficulty = 50

    queue = Queue()
    assert WorkerSizeJobsCountDocument.objects().count() == 0

    queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    queue.add_job(job_type="test_type2", dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    queue.add_job(job_type="test_type3", dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    queue.add_job(job_type="test_type4", dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)

    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=4)

    job_info = queue.start_job()
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=3)

    with patch("libcommon.queue.jobs.create_past_job", return_value=True):
        queue.finish_job(job_id=job_info["job_id"])
        assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # the waiting jobs of the blocked dataset have been deleted, not only hidden from the metrics
    assert JobDocument.objects(dataset=test_dataset).count() == 0
    assert_metric_jobs_per_type(job_type="test_type2", status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type="test_type3", status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type="test_type4", status=Status.WAITING, total=0)


@pytest.mark.parametrize(
    "jobs_ids,job_ids_to_delete,expected_deleted_number",
    [
        (["a", "b"], ["a", "b"], 1),
        (["a", "b"], ["b"], 1),
        (["a"], ["a", "b"], 0),
    ],
)
def test_delete_waiting_jobs_by_job_id(
    jobs_ids: list[str], job_ids_to_delete: list[str], expected_deleted_number: int
) -> None:
    test_type = "test_type"
    test_difficulty = 50
    queue = Queue()

    # we cannot really set job_id, so, we create jobs and get their job id, using dataset as a proxy
    real_job_ids_to_delete = []
    waiting_jobs = 0
    all_jobs = sorted(list(set(jobs_ids + job_ids_to_delete)))  # ensure always 'a' is first started
    for job_id in all_jobs:
        job = queue.add_job(job_type=test_type, dataset=job_id, revision="test_revision", difficulty=test_difficulty)
        waiting_jobs += 1
        assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=waiting_jobs)
        assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=waiting_jobs)
        if job_id in job_ids_to_delete:
            real_job_id = job.info()["job_id"]
            real_job_ids_to_delete.append(real_job_id)
        if job_id not in jobs_ids:
            # delete the job, in order to simulate that it did never exist (we just wanted a valid job_id)
            job.delete()
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=len(all_jobs))
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=len(all_jobs))

    queue.start_job()
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=len(all_jobs) - 1)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=len(all_jobs) - 1)
    deleted_number = queue.delete_waiting_jobs_by_job_id(job_ids=real_job_ids_to_delete)
    assert deleted_number == expected_deleted_number


def test_delete_waiting_jobs_by_job_id_wrong_format() -> None:
    queue = Queue()

    assert queue.delete_waiting_jobs_by_job_id(job_ids=["not_a_valid_job_id"]) == 0
    assert JobTotalMetricDocument.objects().count() == 0


def test_delete_waiting_jobs_by_job_id_blocked() -> None:
    queue = Queue()
    job = queue.add_job(job_type="test_type", dataset="dataset", revision="test_revision", difficulty=50)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)
    assert queue.delete_waiting_jobs_by_job_id(job_ids=[job.info()["job_id"]]) == 1
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    job = queue.add_job(job_type="test_type", dataset="dataset", revision="test_revision", difficulty=100)
    block_dataset("dataset")
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)
    assert queue.delete_waiting_jobs_by_job_id(job_ids=[job.info()["job_id"]]) == 1
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)


def test_update_job_priority() -> None:
    test_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    job = queue.add_job(
        job_type=test_type, dataset="test_dataset", revision="test_revision", difficulty=test_difficulty
    )
    job_id = job.info()["job_id"]
    assert job.priority == Priority.LOW

    updated_job = queue.update_job(job_id=job_id, priority=Priority.HIGH)
    assert updated_job.priority == Priority.HIGH
    assert JobDocument.get(job_id).priority == Priority.HIGH
    # the other fields are left untouched
    assert updated_job.dataset == "test_dataset"
    assert updated_job.status == Status.WAITING
    assert updated_job.difficulty == test_difficulty
    # a change of priority does not change the metrics
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)
    # the job is still the one that gets started
    assert queue.start_job()["job_id"] == job_id


def test_promote_jobs() -> None:
    queue = Queue()
    preview_type, other_type = "preview_type", "other_type"
    dataset, revision = "dataset", "revision"

    def add_job(job_type: str, dataset: str, priority: Priority, config: str) -> str:
        job = queue.add_job(
            job_type=job_type,
            dataset=dataset,
            revision=revision,
            config=config,
            split=None,
            difficulty=50,
            priority=priority,
        )
        return job.info()["job_id"]

    older_normal = add_job(preview_type, "other_dataset", Priority.NORMAL, "config")
    older_other_type = add_job(other_type, dataset, Priority.NORMAL, "config")
    started = add_job(preview_type, dataset, Priority.NORMAL, "started")
    JobDocument.objects(pk=started).update(status=Status.STARTED)
    normal = add_job(preview_type, dataset, Priority.NORMAL, "normal")
    low = add_job(preview_type, dataset, Priority.LOW, "low")
    metrics_before = get_metrics_per_worker()

    assert queue.promote_jobs(dataset=dataset, job_types=[preview_type]) == 3

    priorities = {str(job.pk): job.priority for job in JobDocument.objects()}
    assert priorities == {
        older_normal: Priority.NORMAL,
        older_other_type: Priority.NORMAL,
        started: Priority.HIGH,
        normal: Priority.HIGH,
        low: Priority.HIGH,
    }
    assert get_metrics_per_worker() == metrics_before
    # the promoted waiting jobs are started before the older NORMAL jobs
    assert {queue.start_job()["job_id"], queue.start_job()["job_id"]} == {normal, low}
    # nothing left to promote
    assert queue.promote_jobs(dataset=dataset, job_types=[preview_type]) == 0


def test_promote_jobs_of_a_config_to_normal() -> None:
    queue = Queue()
    job_type, dataset = "job_type", "dataset"

    def add_job(config: str, priority: Priority, split: Optional[str] = None) -> str:
        job = queue.add_job(
            job_type=job_type,
            dataset=dataset,
            revision="revision",
            config=config,
            split=split,
            difficulty=50,
            priority=priority,
        )
        return job.info()["job_id"]

    low = add_job("config", Priority.LOW)
    split = add_job("config", Priority.LOW, split="split")
    other_split = add_job("config", Priority.LOW, split="other_split")
    other_config = add_job("other_config", Priority.LOW)
    high = add_job("high", Priority.HIGH)

    assert (
        queue.promote_jobs(
            dataset=dataset, job_types=[job_type], config="config", split="split", priority=Priority.NORMAL
        )
        == 2
    )
    assert queue.promote_jobs(dataset=dataset, job_types=[job_type], config="high", priority=Priority.NORMAL) == 0

    priorities = {str(job.pk): job.priority for job in JobDocument.objects()}
    assert priorities == {
        low: Priority.NORMAL,
        split: Priority.NORMAL,
        other_split: Priority.LOW,
        other_config: Priority.LOW,
        high: Priority.HIGH,
    }


def test_update_job_difficulty() -> None:
    test_type = "test_type"
    queue = Queue()
    job = queue.add_job(job_type=test_type, dataset="test_dataset", revision="test_revision", difficulty=50)
    job_id = job.info()["job_id"]
    assert job.difficulty == 50
    assert job.worker_size == WorkerSize.medium
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)

    updated_job = queue.update_job(job_id=job_id, difficulty=80)
    assert updated_job.difficulty == 80
    assert updated_job.priority == Priority.LOW
    # the worker size is derived from the difficulty: it has been updated, in the document and in the metrics
    assert updated_job.worker_size == WorkerSize.heavy
    assert JobDocument.get(job_id).worker_size == WorkerSize.heavy
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.heavy, jobs_count=1)

    # the metrics of the worker sizes only count the waiting jobs: a started job does not move anymore
    queue.start_job()
    assert_metric_jobs_per_worker(worker_size=WorkerSize.heavy, jobs_count=0)
    updated_job = queue.update_job(job_id=job_id, difficulty=10)
    assert updated_job.status == Status.STARTED
    assert updated_job.difficulty == 10
    assert updated_job.worker_size == WorkerSize.light
    assert JobDocument.get(job_id).worker_size == WorkerSize.light
    assert_metric_jobs_per_worker(worker_size=WorkerSize.heavy, jobs_count=0)
    assert all(metric.jobs_count >= 0 for metric in WorkerSizeJobsCountDocument.objects())


def test_update_job_difficulty_of_blocked_dataset() -> None:
    # the jobs of the blocked datasets are not counted in the worker size metrics (see increase_metric), so
    # updating the difficulty of such a job leaves the metrics untouched
    queue = Queue()
    block_dataset("blocked_dataset")
    job = queue.add_job(
        job_type="test_type",
        dataset="blocked_dataset",
        revision="test_revision",
        config="config",
        split=None,
        difficulty=50,
    )
    metrics_before = get_metrics_per_worker()

    updated_job = queue.update_job(job_id=job.info()["job_id"], difficulty=80)
    assert updated_job.status == Status.WAITING
    assert updated_job.difficulty == 80
    assert updated_job.worker_size == WorkerSize.heavy
    assert get_metrics_per_worker() == metrics_before


def test_update_job_does_nothing_if_no_change() -> None:
    test_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    job = queue.add_job(
        job_type=test_type, dataset="test_dataset", revision="test_revision", difficulty=test_difficulty
    )
    updated_job = queue.update_job(job_id=job.info()["job_id"], priority=Priority.LOW, difficulty=test_difficulty)
    assert updated_job.priority == Priority.LOW
    assert updated_job.difficulty == test_difficulty
    assert updated_job.status == Status.WAITING
    assert JobDocument.objects().count() == 1
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)


def test_update_or_delete_job_that_does_not_exist() -> None:
    # a valid job id, that does not exist in the queue
    job_id = "5f9a6b3d71b4c8c0b8e0d123"
    queue = Queue()
    with pytest.raises(JobDoesNotExistError):
        queue.update_job(job_id=job_id, priority=Priority.HIGH)
    with pytest.raises(JobDoesNotExistError):
        queue.update_job(job_id=job_id, difficulty=50)
    with pytest.raises(JobDoesNotExistError):
        queue.delete_job(job_id=job_id)
    assert JobDocument.objects().count() == 0
    assert JobTotalMetricDocument.objects().count() == 0


def test_delete_waiting_job() -> None:
    test_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    job = queue.add_job(
        job_type=test_type, dataset="test_dataset", revision="test_revision", difficulty=test_difficulty
    )
    job_id = job.info()["job_id"]
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=1)

    # the job id is part of the dumps, so that the admin UI can act on the job
    assert queue.get_dataset_pending_jobs_for_type(dataset="test_dataset", job_type=test_type)[0]["job_id"] == job_id

    deleted_job = queue.delete_job(job_id=job_id)
    assert deleted_job.dataset == "test_dataset"
    assert JobDocument.objects().count() == 0
    assert queue.get_dataset_pending_jobs_for_type(dataset="test_dataset", job_type=test_type) == []
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)

    # deleting twice raises: the job does not exist anymore, and the metrics are not decreased twice
    with pytest.raises(JobDoesNotExistError):
        queue.delete_job(job_id=job_id)
    assert_metric_jobs_per_type(job_type=test_type, status=Status.WAITING, total=0)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)


def test_delete_started_job() -> None:
    test_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(job_type=test_type, dataset="test_dataset", revision="test_revision", difficulty=test_difficulty)
    job_id = queue.start_job()["job_id"]
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=1)

    # a started job can be deleted from the queue: the worker is not interrupted, but it won't be able to
    # finish the job anymore (finish_job is a no-op, and it does not decrease the metrics twice)
    deleted_job = queue.delete_job(job_id=job_id)
    assert deleted_job.status == Status.STARTED
    assert JobDocument.objects().count() == 0
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=0)
    assert queue.finish_job(job_id=job_id) is None
    assert_metric_jobs_per_type(job_type=test_type, status=Status.STARTED, total=0)


def check_job(queue: Queue, expected_dataset: str, expected_split: str, expected_priority: Priority) -> None:
    job_info = queue.start_job()
    assert job_info["params"]["dataset"] == expected_dataset
    assert job_info["params"]["split"] == expected_split
    assert job_info["priority"] == expected_priority


def test_priority_logic_creation_order() -> None:
    test_type = "test_type"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=test_type,
        dataset="dataset1",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="dataset1",
        revision=test_revision,
        config="config",
        split="split2",
        difficulty=test_difficulty,
    )
    check_job(queue=queue, expected_dataset="dataset1", expected_split="split1", expected_priority=Priority.LOW)
    check_job(queue=queue, expected_dataset="dataset1", expected_split="split2", expected_priority=Priority.LOW)
    with pytest.raises(EmptyQueueError):
        queue.start_job()


def test_priority_logic_started_jobs_per_dataset_order() -> None:
    test_type = "test_type"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=test_type,
        dataset="dataset1",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="dataset1",
        revision=test_revision,
        config="config",
        split="split2",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="dataset2",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    check_job(queue=queue, expected_dataset="dataset1", expected_split="split1", expected_priority=Priority.LOW)
    check_job(queue=queue, expected_dataset="dataset2", expected_split="split1", expected_priority=Priority.LOW)
    # ^ before, even if the creation date is after, because the dataset is different and has no started job
    check_job(queue=queue, expected_dataset="dataset1", expected_split="split2", expected_priority=Priority.LOW)
    with pytest.raises(EmptyQueueError):
        queue.start_job()


def test_priority_logic_started_jobs_per_namespace_order() -> None:
    test_type = "test_type"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=test_type,
        dataset="org1/dataset1",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="org1/dataset2",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="org2/dataset2",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="no_org_dataset3",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    check_job(queue=queue, expected_dataset="org1/dataset1", expected_split="split1", expected_priority=Priority.LOW)
    check_job(queue=queue, expected_dataset="org2/dataset2", expected_split="split1", expected_priority=Priority.LOW)
    # ^ before, even if the creation date is after, because the namespace is different and has no started job
    check_job(queue=queue, expected_dataset="no_org_dataset3", expected_split="split1", expected_priority=Priority.LOW)
    check_job(queue=queue, expected_dataset="org1/dataset2", expected_split="split1", expected_priority=Priority.LOW)
    with pytest.raises(EmptyQueueError):
        queue.start_job()


def test_priority_logic_priority_order() -> None:
    test_type = "test_type"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=test_type,
        dataset="dataset1",
        revision=test_revision,
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="dataset2",
        revision=test_revision,
        config="config",
        split="split1",
        priority=Priority.NORMAL,
        difficulty=test_difficulty,
    )
    queue.add_job(
        job_type=test_type,
        dataset="dataset3",
        revision=test_revision,
        config="config",
        split="split1",
        priority=Priority.HIGH,
        difficulty=test_difficulty,
    )
    check_job(queue=queue, expected_dataset="dataset3", expected_split="split1", expected_priority=Priority.HIGH)
    # ^ before, even if the creation date is after, because the priority is higher
    check_job(queue=queue, expected_dataset="dataset2", expected_split="split1", expected_priority=Priority.NORMAL)
    # ^ before, even if the creation date is after, because the priority is higher
    check_job(queue=queue, expected_dataset="dataset1", expected_split="split1", expected_priority=Priority.LOW)
    with pytest.raises(EmptyQueueError):
        queue.start_job()


@pytest.mark.parametrize(
    "difficulty_min,difficulty_max,should_raise",
    [
        (None, None, False),
        (None, 60, False),
        (40, None, False),
        (40, 60, False),
        (40, 50, False),
        (50, 50, True),
        (50, 60, True),
        (None, 40, True),
        (60, None, True),
        (60, 60, True),
        (40, 40, True),
        (55, 60, True),
        (40, 45, True),
    ],
)
def test_difficulty(difficulty_min: Optional[int], difficulty_max: Optional[int], should_raise: bool) -> None:
    job_type = "test_type"
    test_dataset = "test_dataset"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=job_type,
        dataset=test_dataset,
        revision=test_revision,
        config=None,
        split=None,
        difficulty=test_difficulty,
    )
    assert queue.is_job_in_process(
        job_type=job_type, dataset=test_dataset, revision=test_revision, config=None, split=None
    )
    if should_raise:
        with pytest.raises(EmptyQueueError):
            queue.start_job(difficulty_max=difficulty_max, difficulty_min=difficulty_min)
    else:
        job_info = queue.start_job(difficulty_max=difficulty_max, difficulty_min=difficulty_min)
        assert job_info["params"]["dataset"] == test_dataset


@pytest.mark.parametrize(
    "difficulty,expected_worker_size",
    [
        (0, WorkerSize.light),
        (40, WorkerSize.light),
        (41, WorkerSize.medium),
        (70, WorkerSize.medium),
        (71, WorkerSize.heavy),
    ],
)
def test_worker_size_is_set_on_creation(difficulty: int, expected_worker_size: WorkerSize) -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="test_dataset", revision="test_revision", difficulty=difficulty)
    queue.create_jobs(
        [
            {
                "job_id": "unused",
                "type": "test_type",
                "params": {"dataset": "test_dataset2", "revision": "test_revision", "config": None, "split": None},
                "priority": Priority.NORMAL,
                "difficulty": difficulty,
                "started_at": None,
            }
        ]
    )
    assert {job.worker_size for job in JobDocument.objects()} == {expected_worker_size}


def test_create_jobs_sets_first_job_created_at() -> None:
    job_info: JobInfo = {
        "job_id": "unused",
        "type": "root_type",
        "params": {"dataset": "test_dataset", "revision": "test_revision", "config": None, "split": None},
        "priority": Priority.NORMAL,
        "difficulty": 50,
        "started_at": None,
    }
    # the parent of the child was queued before the field existed
    Queue().create_jobs([job_info, {**job_info, "type": "child_type", "first_job_created_at": None}])
    root_job = JobDocument.objects(type="root_type").get()
    assert root_job.first_job_created_at == root_job.created_at
    assert JobDocument.objects(type="child_type").get().first_job_created_at is None


def test_next_waiting_job_skips_namespaces_with_started_jobs() -> None:
    # A namespace with a started job and an old backlog must not hide a newer job of another namespace,
    # and the query must not walk the backlog (it is excluded by the index bounds, not filtered key by key).
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    for i in range(3):
        queue.add_job(job_type="test_type", dataset=f"busy/dataset{i}", revision="rev", difficulty=50)
    queue.start_job(**medium)
    # ^ starts busy/dataset0
    queue.add_job(job_type="test_type", dataset="other/dataset", revision="rev", difficulty=50)
    queue.add_job(job_type="test_type", dataset="light/dataset", revision="rev", difficulty=10)
    job_info = queue.start_job(**medium)
    assert job_info["params"]["dataset"] == "other/dataset"
    # only the busy namespace is left: the fallback picks its oldest waiting job
    job_info = queue.start_job(**medium)
    assert job_info["params"]["dataset"] == "busy/dataset1"


def pick_namespaces_in_order(monkeypatch: pytest.MonkeyPatch, reverse: bool) -> None:
    monkeypatch.setattr(
        "libcommon.queue.jobs.random.sample",
        lambda population, k: sorted(population, reverse=reverse)[:k],
    )


def test_next_waiting_job_is_the_oldest_of_a_random_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    # all the workers of a size must not pick the same job: the namespace is picked at random, not the oldest job
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    for dataset in ["a/dataset", "b/dataset", "c/dataset0", "c/dataset1"]:
        queue.add_job(job_type="test_type", dataset=dataset, revision="rev", difficulty=50)
    pick_namespaces_in_order(monkeypatch, reverse=True)
    assert queue.start_job(**medium)["params"]["dataset"] == "c/dataset0"
    assert queue.start_job(**medium)["params"]["dataset"] == "b/dataset"
    assert queue.start_job(**medium)["params"]["dataset"] == "a/dataset"
    # only the namespace with a started job is left
    assert queue.start_job(**medium)["params"]["dataset"] == "c/dataset1"


def test_next_waiting_job_tries_another_namespace_when_the_picked_one_has_no_job_anymore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = Queue(fairness_cache_ttl_seconds=60)
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    for dataset in ["a/dataset0", "a/dataset1", "b/dataset"]:
        queue.add_job(job_type="test_type", dataset=dataset, revision="rev", difficulty=50)
    pick_namespaces_in_order(monkeypatch, reverse=False)
    assert queue.start_job(**medium)["params"]["dataset"] == "a/dataset0"
    queue.delete_dataset_waiting_jobs("b/dataset")
    pick_namespaces_in_order(monkeypatch, reverse=True)
    # the cached namespaces are still a and b, and a has no started job in the cache: b is tried first, then a
    assert queue.start_job(**medium)["params"]["dataset"] == "a/dataset1"


def test_fairness_cache_avoids_the_database_until_it_expires() -> None:
    queue = Queue(fairness_cache_ttl_seconds=FAIRNESS_CACHE_TTL_SECONDS)
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    queue.add_job(job_type="test_type", dataset="dataset", revision="rev", difficulty=50)
    with patch("libcommon.queue.jobs.time") as time_mock:
        time_mock.monotonic.return_value = 1000.0
        assert queue.start_job(**medium)["params"]["dataset"] == "dataset"
        # ^ fills the cache for the three priorities: HIGH and NORMAL have no waiting job
        with (
            patch.object(Collection, "find", side_effect=AssertionError("query")),
            patch.object(Collection, "distinct", side_effect=AssertionError("distinct")),
            patch.object(Database, "command", side_effect=AssertionError("command")),
        ):
            for priority in [Priority.HIGH, Priority.NORMAL]:
                with pytest.raises(EmptyQueueError):
                    queue._get_next_waiting_job_for_priority(priority=priority, **medium)
            time_mock.monotonic.return_value = 1000.0 + FAIRNESS_CACHE_TTL_SECONDS
            with pytest.raises(AssertionError):
                queue._get_next_waiting_job_for_priority(priority=Priority.HIGH, **medium)
        queue.add_job(job_type="test_type", dataset="dataset2", revision="rev", difficulty=50, priority=Priority.HIGH)
        assert queue.start_job(**medium)["params"]["dataset"] == "dataset2"


def test_next_waiting_job_is_a_preview_job_first() -> None:
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    queue.add_job(job_type="config-parquet-and-info", dataset="a/dataset", revision="rev", difficulty=50)
    queue.add_job(job_type="config-split-names", dataset="a/dataset", revision="rev", difficulty=50)
    assert queue.start_job(**medium)["type"] == "config-split-names"


def test_next_waiting_job_is_a_non_preview_job_when_no_preview_job_waits() -> None:
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    queue.add_job(job_type="config-parquet-and-info", dataset="a/dataset", revision="rev", difficulty=50)
    queue.add_job(job_type="split-first-rows", dataset="b/dataset", revision="rev", difficulty=10)
    # ^ another worker size
    assert queue.start_job(**medium)["type"] == "config-parquet-and-info"


def test_next_waiting_job_is_of_the_highest_priority_before_a_preview_job() -> None:
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    queue.add_job(
        job_type="config-split-names", dataset="a/dataset", revision="rev", difficulty=50, priority=Priority.NORMAL
    )
    queue.add_job(
        job_type="config-parquet-and-info", dataset="b/dataset", revision="rev", difficulty=50, priority=Priority.HIGH
    )
    assert queue.start_job(**medium)["type"] == "config-parquet-and-info"
    assert queue.start_job(**medium)["type"] == "config-split-names"


def test_next_waiting_job_is_a_preview_job_first_without_breaking_the_namespace_fairness() -> None:
    # a namespace with many preview jobs does not take the workers from a namespace with only other jobs
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    for i in range(5):
        queue.add_job(job_type="config-split-names", dataset=f"busy/dataset{i}", revision="rev", difficulty=50)
    queue.add_job(job_type="config-parquet-and-info", dataset="other/dataset", revision="rev", difficulty=50)
    started_namespaces = {queue.start_job(**medium)["params"]["dataset"].split("/")[0] for _ in range(2)}
    assert started_namespaces == {"busy", "other"}


def test_next_waiting_job_is_a_preview_job_first_among_the_namespaces_with_started_jobs() -> None:
    queue = Queue()
    medium = {"difficulty_min": 40, "difficulty_max": 70}
    queue.add_job(job_type="config-parquet-and-info", dataset="a/dataset0", revision="rev", difficulty=50)
    assert queue.start_job(**medium)["params"]["dataset"] == "a/dataset0"
    queue.add_job(job_type="config-parquet-metadata", dataset="a/dataset1", revision="rev", difficulty=50)
    queue.add_job(job_type="split-first-rows", dataset="a/dataset2", revision="rev", difficulty=50)
    assert queue.start_job(**medium)["type"] == "split-first-rows"


def test_backfill_missing_worker_size() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="test_dataset", revision="test_revision", difficulty=20)
    queue.add_job(job_type="test_type", dataset="test_dataset2", revision="test_revision", difficulty=90)
    JobDocument.objects().update(unset__worker_size=1)
    assert all(job.worker_size is None for job in JobDocument.objects())
    assert queue.backfill_missing_worker_size() == 2
    assert {job.dataset: job.worker_size for job in JobDocument.objects()} == {
        "test_dataset": WorkerSize.light,
        "test_dataset2": WorkerSize.heavy,
    }
    assert queue.backfill_missing_worker_size() == 0


def test_get_jobs_total_by_type_status_and_dataset_status() -> None:
    test_type = "test_type"
    test_other_type = "test_other_type"
    test_dataset = "test_dataset"
    test_revision = "test_revision"
    test_difficulty = 50
    queue = Queue()

    assert queue.get_jobs_total_by_type_status_and_dataset_status() == {}
    queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    assert queue.get_jobs_total_by_type_status_and_dataset_status() == {
        (test_type, "waiting", DATASET_STATUS_NORMAL): 1
    }
    queue.add_job(job_type=test_other_type, dataset=test_dataset, revision=test_revision, difficulty=test_difficulty)
    assert queue.get_jobs_total_by_type_status_and_dataset_status() == {
        (test_type, "waiting", DATASET_STATUS_NORMAL): 1,
        (test_other_type, "waiting", DATASET_STATUS_NORMAL): 1,
    }


def test_get_jobs_count_by_worker_size() -> None:
    test_type = "test_type"
    test_other_type = "test_other_type"
    test_dataset = "test_dataset"
    test_blocked_dataset = "blocked_dataset"
    test_revision = "test_revision"
    queue = Queue()

    assert queue.get_jobs_count_by_worker_size() == {"heavy": 0, "medium": 0, "light": 0}
    block_dataset(test_blocked_dataset)
    queue.add_job(job_type=test_type, dataset=test_blocked_dataset, revision=test_revision, difficulty=50)
    assert queue.get_jobs_count_by_worker_size() == {"heavy": 0, "medium": 0, "light": 0}
    queue.add_job(job_type=test_type, dataset=test_dataset, revision=test_revision, difficulty=50)
    assert queue.get_jobs_count_by_worker_size() == {"heavy": 0, "medium": 1, "light": 0}
    queue.add_job(job_type=test_other_type, dataset=test_dataset, revision=test_revision, difficulty=10)
    assert queue.get_jobs_count_by_worker_size() == {"heavy": 0, "medium": 1, "light": 1}
    block_dataset(test_dataset)
    assert queue.get_jobs_count_by_worker_size() == {"heavy": 0, "medium": 0, "light": 0}


def test_get_dataset_pending_jobs_for_type() -> None:
    queue = Queue()
    test_type = "test_type"
    test_difficulty = 50
    test_another_type = "test_another_type"
    test_dataset = "test_dataset"
    test_another_dataset = "test_another_dataset"
    test_revision = "test_revision"
    test_configs_waiting = ["test_config_waiting_1", "test_config_waiting_2"]
    test_configs_started = ["test_config_started_1", "test_config_started_2"]
    test_configs_finished = ["test_config_finished_1", "test_config_finished_2"]
    for config in test_configs_finished:
        for dataset in [test_dataset, test_another_dataset]:
            for job_type in [test_type, test_another_type]:
                queue.add_job(
                    job_type=job_type,
                    dataset=dataset,
                    revision=test_revision,
                    config=config,
                    split=None,
                    difficulty=test_difficulty,
                )
                job_info = queue.start_job()
                queue.finish_job(job_info["job_id"])
    for config in test_configs_started:
        for dataset in [test_dataset, test_another_dataset]:
            for job_type in [test_type, test_another_type]:
                queue.add_job(
                    job_type=job_type,
                    dataset=dataset,
                    revision=test_revision,
                    config=config,
                    split=None,
                    difficulty=test_difficulty,
                )
                job_info = queue.start_job()
    for config in test_configs_waiting:
        for dataset in [test_dataset, test_another_dataset]:
            for job_type in [test_type, test_another_type]:
                queue.add_job(
                    job_type=job_type,
                    dataset=dataset,
                    revision=test_revision,
                    config=config,
                    split=None,
                    difficulty=test_difficulty,
                )
    result = queue.get_dataset_pending_jobs_for_type(dataset=test_dataset, job_type=test_type)
    assert len(result) == len(test_configs_waiting) + len(test_configs_started)
    for r in result:
        assert r["dataset"] == test_dataset
        assert r["type"] == test_type
        assert r["status"] in [Status.WAITING.value, Status.STARTED.value]


def test_queue_heartbeat() -> None:
    job_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    job = queue.add_job(
        job_type=job_type,
        dataset="dataset1",
        revision="revision",
        config="config",
        split="split1",
        difficulty=test_difficulty,
    )
    queue.start_job()
    assert job.last_heartbeat is None
    queue.heartbeat(job.pk)
    job.reload()
    assert job.last_heartbeat is not None
    last_heartbeat_datetime = pytz.UTC.localize(job.last_heartbeat)
    assert last_heartbeat_datetime >= get_datetime() - timedelta(seconds=1)


def test_queue_get_zombies() -> None:
    job_type = "test_type"
    test_difficulty = 50
    queue = Queue()
    with patch("libcommon.queue.jobs.get_datetime", get_old_datetime):
        zombie = queue.add_job(
            job_type=job_type,
            dataset="dataset1",
            revision="revision",
            config="config",
            split="split1",
            difficulty=test_difficulty,
        )
        queue.start_job()
    queue.add_job(
        job_type=job_type,
        dataset="dataset1",
        revision="revision",
        config="config",
        split="split2",
        difficulty=test_difficulty,
    )
    queue.start_job()
    assert queue.get_zombies(max_seconds_without_heartbeat=10) == [zombie.reload().info()]
    assert queue.get_zombies(max_seconds_without_heartbeat=-1) == []
    assert queue.get_zombies(max_seconds_without_heartbeat=0) == []
    assert queue.get_zombies(max_seconds_without_heartbeat=9999999) == []


def test_delete_dataset_waiting_jobs() -> None:
    """
    Test that delete_dataset_waiting_jobs deletes all the waiting jobs for a dataset

    -> deletes at several levels (dataset, config, split)
    -> deletes waiting jobs, but not started jobs
    -> remove locks
    -> does not delete, and does not remove locks, for other datasets
    """
    dataset = "dataset"
    other_dataset = "other_dataset"
    job_type_1 = "job_type_1"
    job_type_2 = "job_type_2"
    job_type_3 = "job_type_3"
    job_type_4 = "job_type_4"
    revision = "dataset_git_revision"
    difficulty = 50
    queue = Queue()
    queue.add_job(
        job_type=job_type_1,
        dataset=dataset,
        revision=revision,
        config=None,
        split=None,
        difficulty=difficulty,
    )
    queue.add_job(
        job_type=job_type_1,
        dataset=other_dataset,
        revision=revision,
        config=None,
        split=None,
        difficulty=difficulty,
    )
    queue.add_job(
        job_type=job_type_2,
        dataset=dataset,
        revision=revision,
        config=None,
        split=None,
        difficulty=difficulty,
    )
    queue.add_job(
        job_type=job_type_3,
        dataset=dataset,
        revision=revision,
        config="config",
        split=None,
        difficulty=difficulty,
    )
    queue.add_job(
        job_type=job_type_4,
        dataset=dataset,
        revision=revision,
        config="config",
        split="split",
        difficulty=difficulty,
    )
    queue.add_job(
        job_type=job_type_2,
        dataset=other_dataset,
        revision=revision,
        config=None,
        split=None,
        difficulty=difficulty,
    )
    started_job_info_1 = queue.start_job()
    assert started_job_info_1["params"]["dataset"] == dataset
    assert started_job_info_1["type"] == job_type_1
    started_job_info_2 = queue.start_job()
    assert started_job_info_2["params"]["dataset"] == other_dataset
    assert started_job_info_2["type"] == job_type_1

    assert queue.delete_dataset_waiting_jobs(dataset=dataset) == 3

    assert JobDocument.objects().count() == 3
    assert JobDocument.objects(dataset=dataset).count() == 1
    assert JobDocument.objects(dataset=other_dataset).count() == 2
    assert JobDocument.objects(dataset=other_dataset, status=Status.STARTED).count() == 1
    assert JobDocument.objects(dataset=other_dataset, status=Status.WAITING).count() == 1


DATASET_1 = "dataset_1"
DATASET_2 = "dataset_2"
DATASET_3 = "dataset_3"
JOB_TYPE_1 = "job_type_1"
JOB_TYPE_2 = "job_type_2"
JOB_TYPE_3 = "job_type_3"
ALL_JOB_TYPES = {JOB_TYPE_1, JOB_TYPE_2, JOB_TYPE_3}
JOB_TYPE_4 = "job_type_4"


def create_jobs(queue: Queue) -> None:
    for dataset in [DATASET_1, DATASET_2]:
        for job_type in ALL_JOB_TYPES:
            queue.add_job(
                job_type=job_type,
                dataset=dataset,
                revision="dataset_git_revision",
                config=None,
                split=None,
                difficulty=50,
            )


@pytest.mark.parametrize(
    "dataset,job_types,expected_job_types",
    [
        (DATASET_1, None, ALL_JOB_TYPES),
        (DATASET_1, [JOB_TYPE_1], {JOB_TYPE_1}),
        (DATASET_1, [JOB_TYPE_1, JOB_TYPE_2], {JOB_TYPE_1, JOB_TYPE_2}),
        (DATASET_1, [JOB_TYPE_1, JOB_TYPE_4], {JOB_TYPE_1}),
        (DATASET_2, None, ALL_JOB_TYPES),
        (DATASET_3, None, set()),
    ],
)
def test_get_pending_jobs_df_and_has_pending_jobs(
    dataset: str,
    job_types: Optional[list[str]],
    expected_job_types: set[str],
) -> None:
    queue = Queue()
    create_jobs(queue)

    assert queue.has_pending_jobs(dataset=dataset, job_types=job_types) == bool(expected_job_types)

    df = queue.get_pending_jobs_df(dataset=dataset, job_types=job_types)
    assert len(df) == len(expected_job_types)
    if expected_job_types:
        assert df["dataset"].unique() == [dataset]
        assert set(df["type"].unique()) == set(expected_job_types)


@pytest.mark.parametrize(
    "datasets,blocked_datasets,expected_started_dataset",
    [
        ([], [], None),
        ([], ["dataset"], None),
        (["dataset"], [], "dataset"),
        (["dataset"], ["dataset"], None),
        (["dataset", "dataset"], [], "dataset"),
        (["dataset", "dataset"], ["dataset"], None),
        (["dataset1", "dataset2"], [], "dataset1"),
        (["dataset1", "dataset2"], ["dataset1"], "dataset2"),
        (["dataset1", "dataset2"], ["dataset1", "dataset2"], None),
    ],
)
def test_rate_limited_dataset(
    datasets: list[str],
    blocked_datasets: list[str],
    expected_started_dataset: Optional[str],
) -> None:
    queue = Queue()
    for dataset in datasets:
        queue.add_job(job_type="test_type", dataset=dataset, revision="test_revision", difficulty=50)
    for blocked_dataset in blocked_datasets:
        block_dataset(blocked_dataset)

    if expected_started_dataset:
        job_info = queue.start_job()
        assert job_info["params"]["dataset"] == expected_started_dataset
    else:
        with pytest.raises(EmptyQueueError):
            queue.start_job()


def test_start_job_ignores_a_lock_left_by_a_dead_worker() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    job = JobDocument.objects(dataset="dataset").get()
    # a worker of the previous version killed while it started this job
    Lock(key=job.unicity_id, owner="dead-worker", updated_at=get_datetime()).save()

    assert queue.start_job()["params"]["dataset"] == "dataset"


def test_start_job_twice_starts_it_once() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    # two workers selected the same job
    selected_job = queue.get_next_waiting_job()

    started_job = queue._start_newest_job_and_delete_others(job=selected_job)
    assert started_job.status == Status.STARTED
    assert started_job.started_at is not None
    with pytest.raises(NoWaitingJobError):
        queue._start_newest_job_and_delete_others(job=selected_job)

    assert JobDocument.objects(status=Status.STARTED).count() == 1
    assert_metric_jobs_per_type(job_type="test_type", status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type="test_type", status=Status.STARTED, total=1)


def test_start_job_concurrently_starts_one_job_per_unicity_id() -> None:
    queue = Queue()
    for _ in range(3):
        queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    selected_job = queue.get_next_waiting_job()

    def start() -> str:
        try:
            return str(queue._start_newest_job_and_delete_others(job=selected_job).pk)
        except (AlreadyStartedJobError, NoWaitingJobError) as err:
            return type(err).__name__

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(lambda _: start(), range(10)))

    started_job_ids = [result for result in results if result not in {"AlreadyStartedJobError", "NoWaitingJobError"}]
    assert len(started_job_ids) == 1
    assert [str(job.pk) for job in JobDocument.objects(status=Status.STARTED)] == started_job_ids
    assert_metric_jobs_per_type(job_type="test_type", status=Status.STARTED, total=1)


def test_start_job_starts_the_newest_job_and_deletes_the_older_ones() -> None:
    queue = Queue()
    older_job = queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    newest_job = queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    # the older job is the one selected: created_at can be inherited
    older_job.update(created_at=get_datetime() - timedelta(days=1))

    job_info = queue.start_job()

    assert job_info["job_id"] == str(newest_job.pk)
    assert JobDocument.objects(pk=older_job.pk).count() == 0
    assert_metric_jobs_per_type(job_type="test_type", status=Status.WAITING, total=0)
    assert_metric_jobs_per_type(job_type="test_type", status=Status.STARTED, total=1)
    assert_metric_jobs_per_worker(worker_size=WorkerSize.medium, jobs_count=0)


def test_start_job_starts_only_a_job_in_the_difficulty_range_of_the_worker() -> None:
    queue = Queue()
    light_job = queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=20)
    # the same artifact queued later for a bigger worker (min_difficulty)
    medium_job = queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=41)

    # a light worker selected the older job
    started_job = queue._start_newest_job_and_delete_others(job=light_job, difficulty_min=0, difficulty_max=40)

    assert started_job.pk == light_job.pk
    assert medium_job.reload().status == Status.WAITING


def test_start_job_keeps_a_job_queued_while_it_starts() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    selected_job = queue.get_next_waiting_job()
    jobs_queued_while_starting: list[JobDocument] = []

    def queue_another_job(**kwargs: object) -> None:
        jobs_queued_while_starting.append(
            queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
        )

    with patch("libcommon.queue.jobs.update_metrics_for_type", side_effect=queue_another_job):
        queue._start_newest_job_and_delete_others(job=selected_job)

    assert jobs_queued_while_starting[0].reload().status == Status.WAITING


def test_start_job_with_a_started_job_of_the_same_unicity_id() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    queue.start_job()
    waiting_job = queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)

    with pytest.raises(AlreadyStartedJobError):
        queue._start_newest_job_and_delete_others(job=waiting_job)

    assert waiting_job.reload().status == Status.WAITING
    assert_metric_jobs_per_type(job_type="test_type", status=Status.WAITING, total=1)
    assert_metric_jobs_per_type(job_type="test_type", status=Status.STARTED, total=1)


def test_start_job_without_the_started_job_unicity_index() -> None:
    queue = Queue()
    queue.add_job(job_type="test_type", dataset="dataset", revision="revision", difficulty=50)
    JobDocument._get_collection().drop_index(QUEUE_STARTED_JOB_UNICITY_INDEX_NAME)
    selected_job = queue.get_next_waiting_job()

    queue._start_newest_job_and_delete_others(job=selected_job)
    # the update on the waiting status still starts a job only once
    with pytest.raises(NoWaitingJobError):
        queue._start_newest_job_and_delete_others(job=selected_job)
    assert JobDocument.objects(status=Status.STARTED).count() == 1


def test_start_job_of_revision_starts_the_oldest_matching_job() -> None:
    queue = Queue()

    def add_job(
        job_type: str,
        config: str,
        revision: str = "revision",
        priority: Priority = Priority.NORMAL,
        difficulty: int = 50,
    ) -> JobDocument:
        return queue.add_job(
            job_type=job_type,
            dataset="dataset",
            revision=revision,
            difficulty=difficulty,
            config=config,
            priority=priority,
        )

    add_job("other_type", config="other type")
    add_job("next_type", config="other revision", revision="other_revision")
    add_job("next_type", config="low priority", priority=Priority.LOW)
    add_job("next_type", config="heavy", difficulty=80)
    newer_job = add_job("next_type", config="newer")
    older_job = add_job("next_type", config="older")
    older_job.update(created_at=get_datetime() - timedelta(minutes=1))

    def start() -> JobInfo:
        return queue.start_job_of_revision(
            job_types=["next_type"],
            dataset="dataset",
            revision="revision",
            priority=Priority.NORMAL,
            difficulty_min=40,
            difficulty_max=70,
        )

    assert start()["job_id"] == str(older_job.pk)
    assert start()["job_id"] == str(newer_job.pk)
    with pytest.raises(EmptyQueueError):
        start()
    assert_metric_jobs_per_type(job_type="next_type", status=Status.STARTED, total=2)


def test_start_job_of_revision_skips_a_blocked_dataset() -> None:
    queue = Queue()
    queue.add_job(job_type="next_type", dataset="dataset", revision="revision", difficulty=50)
    block_dataset("dataset")

    with pytest.raises(EmptyQueueError):
        queue.start_job_of_revision(
            job_types=["next_type"], dataset="dataset", revision="revision", priority=Priority.LOW
        )
