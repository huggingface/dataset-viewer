# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 The HuggingFace Authors.

import types
from typing import Generic, TypeVar

from bson import ObjectId
from mongoengine import Document
from mongoengine.fields import DateTimeField, EnumField, IntField, ObjectIdField, StringField
from mongoengine.queryset.queryset import QuerySet

from libcommon.constants import (
    DEFAULT_DIFFICULTY_MAX,
    QUEUE_MONGOENGINE_ALIAS,
    TYPE_STATUS_AND_DATASET_STATUS_JOB_COUNTS_COLLECTION,
    WORKER_TYPE_JOB_COUNTS_COLLECTION,
)
from libcommon.dtos import Status, WorkerSize
from libcommon.queue.dataset_blockages import DATASET_STATUS_NORMAL, is_blocked
from libcommon.utils import get_datetime

# START monkey patching ### hack ###
# see https://github.com/sbdchd/mongo-types#install
U = TypeVar("U", bound=Document)


def no_op(self, _):  # type: ignore
    return self


QuerySet.__class_getitem__ = types.MethodType(no_op, QuerySet)


class QuerySetManager(Generic[U]):
    def __get__(self, instance: object, cls: type[U]) -> QuerySet[U]:
        return QuerySet(cls, cls._get_collection())


class StartedJobError(Exception):
    pass


# END monkey patching ### hack ###


DEFAULT_INCREASE_AMOUNT = 1
DEFAULT_DECREASE_AMOUNT = -1


class JobTotalMetricDocument(Document):
    """Jobs total metric in mongoDB database, used to compute prometheus metrics.

    Args:
        job_type (`str`): job type
        status (`str`): job status see libcommon.queue.jobs.Status
        dataset_status (`str`): whether the dataset is blocked ("normal", "blocked")
        total (`int`): total of jobs
        created_at (`datetime`): when the metric has been created. When read, it's an
          offset-naive datetime. Use pytz.UTC.localize() to make it timezone-aware.
    """

    id = ObjectIdField(db_field="_id", primary_key=True, default=ObjectId)
    job_type = StringField(required=True, unique_with=["status", "dataset_status"])
    status = StringField(required=True)
    dataset_status = StringField(required=True, default=DATASET_STATUS_NORMAL)
    total = IntField(required=True, default=0)
    created_at = DateTimeField(default=get_datetime)

    meta = {
        "collection": TYPE_STATUS_AND_DATASET_STATUS_JOB_COUNTS_COLLECTION,
        "db_alias": QUEUE_MONGOENGINE_ALIAS,
        "indexes": [("job_type", "status", "dataset_status")],
    }
    objects = QuerySetManager["JobTotalMetricDocument"]()


class WorkerSizeJobsCountDocument(Document):
    """Metric that counts the number of (waiting) jobs per worker size.

    A worker size is defined by the job difficulties it handles. We hardcode
        - light: difficulty <= 40
        - medium: 40 < difficulty <= 70
        - heavy: 70 < difficulty

    Args:
        worker_size (`WorkerSize`): worker size
        jobs_count (`int`): jobs count
        created_at (`datetime`): when the metric has been created.
          When read, it's an offset-naive datetime. Use pytz.UTC.localize() to make it timezone-aware.
    """

    id = ObjectIdField(db_field="_id", primary_key=True, default=ObjectId)
    worker_size = EnumField(WorkerSize, required=True, unique=True)
    jobs_count = IntField(required=True, default=0)
    created_at = DateTimeField(default=get_datetime)

    @staticmethod
    def get_worker_size(difficulty: int) -> WorkerSize:
        if difficulty <= 40:
            return WorkerSize.light
        if difficulty <= 70:
            return WorkerSize.medium
        return WorkerSize.heavy

    @staticmethod
    def get_worker_size_max_difficulty(difficulty: int) -> int:
        """The highest difficulty of the worker size of this difficulty."""
        return {WorkerSize.light: 40, WorkerSize.medium: 70}.get(
            WorkerSizeJobsCountDocument.get_worker_size(difficulty), DEFAULT_DIFFICULTY_MAX
        )

    @staticmethod
    def get_next_worker_size_difficulty(difficulty: int) -> int:
        """The lowest difficulty of the next bigger worker size, or the max difficulty for the biggest one."""
        return min(WorkerSizeJobsCountDocument.get_worker_size_max_difficulty(difficulty) + 1, DEFAULT_DIFFICULTY_MAX)

    meta = {
        "collection": WORKER_TYPE_JOB_COUNTS_COLLECTION,
        "db_alias": QUEUE_MONGOENGINE_ALIAS,
        "indexes": [("worker_size")],
    }
    objects = QuerySetManager["WorkerSizeJobsCountDocument"]()


# update_one, not update: when two workers create the same metric, MongoDB retries the upsert that hits the unique
# index only if it updates one document
def _update_metrics(job_type: str, status: str, increase_by: int, dataset_status: str = DATASET_STATUS_NORMAL) -> None:
    JobTotalMetricDocument.objects(job_type=job_type, status=status, dataset_status=dataset_status).update_one(
        upsert=True,
        write_concern={"w": "majority", "fsync": True},
        read_concern={"level": "majority"},
        inc__total=increase_by,
    )


def _update_worker_size_metrics(increase_by: int, difficulty: int) -> None:
    worker_size = WorkerSizeJobsCountDocument.get_worker_size(difficulty=difficulty)
    WorkerSizeJobsCountDocument.objects(worker_size=worker_size).update_one(
        upsert=True,
        write_concern={"w": "majority", "fsync": True},
        read_concern={"level": "majority"},
        inc__jobs_count=increase_by,
    )


def increase_metric(dataset: str, job_type: str, status: str, difficulty: int) -> None:
    _update_metrics(job_type=job_type, status=status, increase_by=DEFAULT_INCREASE_AMOUNT)

    # Do not consider blocked datasets for auto-scaling metrics
    if status == Status.WAITING and not is_blocked(dataset):
        _update_worker_size_metrics(DEFAULT_INCREASE_AMOUNT, difficulty)


def decrease_metric(job_type: str, status: str, difficulty: int) -> None:
    _update_metrics(job_type=job_type, status=status, increase_by=DEFAULT_DECREASE_AMOUNT)
    if status == Status.WAITING:
        _update_worker_size_metrics(DEFAULT_DECREASE_AMOUNT, difficulty)


def decrease_worker_size_metrics(difficulty: int) -> None:
    _update_worker_size_metrics(DEFAULT_DECREASE_AMOUNT, difficulty)


def update_worker_size_metrics(dataset: str, previous_difficulty: int, new_difficulty: int) -> None:
    """Move one waiting job from the worker size of the previous difficulty to the one of the new difficulty.

    It's used when the difficulty of a job in the queue is updated: the job is not deleted nor created, only the
    bucket it is counted in changes. It's a no-op if both difficulties are handled by the same worker size.

    Args:
        dataset (`str`): the dataset of the job. The jobs of the blocked datasets are not counted.
        previous_difficulty (`int`): the difficulty the job had
        new_difficulty (`int`): the difficulty the job has now
    """
    if is_blocked(dataset):
        # as in increase_metric, the jobs of the blocked datasets are not counted in these metrics
        return
    previous_worker_size = WorkerSizeJobsCountDocument.get_worker_size(difficulty=previous_difficulty)
    new_worker_size = WorkerSizeJobsCountDocument.get_worker_size(difficulty=new_difficulty)
    if previous_worker_size is not new_worker_size:
        _update_worker_size_metrics(DEFAULT_DECREASE_AMOUNT, previous_difficulty)
        _update_worker_size_metrics(DEFAULT_INCREASE_AMOUNT, new_difficulty)


def update_metrics_for_type(
    dataset: str, job_type: str, previous_status: str, new_status: str, difficulty: int
) -> None:
    if job_type is not None:
        decrease_metric(job_type=job_type, status=previous_status, difficulty=difficulty)
        increase_metric(dataset=dataset, job_type=job_type, status=new_status, difficulty=difficulty)
        # ^ this does not affect WorkerSizeJobsCountDocument, so we don't pass the job difficulty
