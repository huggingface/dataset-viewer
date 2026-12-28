# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import contextlib
import logging
import random
import time
import types
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from itertools import groupby
from operator import itemgetter
from typing import Any, Generic, Optional, TypedDict, TypeVar, cast

import bson
import pandas as pd
import pyarrow as pa
import pytz
from mongoengine import Document
from mongoengine.errors import DoesNotExist
from mongoengine.fields import DateTimeField, EnumField, IntField, StringField
from mongoengine.queryset.queryset import QuerySet
from pymongo import DESCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError
from pymongo.read_preferences import ReadPreference
from pymongo.write_concern import WriteConcern
from pymongoarrow.api import Schema, find_pandas_all

from libcommon.constants import (
    DEFAULT_DIFFICULTY_MAX,
    DEFAULT_DIFFICULTY_MIN,
    PREVIEW_JOB_TYPES,
    QUEUE_COLLECTION_JOBS,
    QUEUE_MONGOENGINE_ALIAS,
    QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS,
    QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME,
    QUEUE_STARTED_JOB_UNICITY_INDEX_FIELDS,
    QUEUE_STARTED_JOB_UNICITY_INDEX_FILTER,
    QUEUE_STARTED_JOB_UNICITY_INDEX_NAME,
)
from libcommon.dtos import FlatJobInfo, JobInfo, Priority, Status, WorkerSize
from libcommon.prometheus import StepProfiler
from libcommon.queue.dataset_blockages import DATASET_STATUS_BLOCKED, DATASET_STATUS_NORMAL, get_blocked_datasets
from libcommon.queue.metrics import (
    WorkerSizeJobsCountDocument,
    decrease_metric,
    decrease_worker_size_metrics,
    increase_metric,
    update_metrics_for_type,
    update_worker_size_metrics,
)
from libcommon.queue.past_jobs import create_past_job
from libcommon.utils import get_datetime, inputs_to_string

# START monkey patching ### hack ###
# see https://github.com/sbdchd/mongo-types#install
U = TypeVar("U", bound=Document)
T = TypeVar("T")

NEXT_WAITING_JOB_BY_NAMESPACE_INDEX = "priority_1_status_1_worker_size_1_namespace_1_created_at_1_dataset_1"
PROMOTE_JOBS_INDEX = "type_1_dataset_1_status_1"
# For this long, a namespace that got a started job is still a candidate, and a new namespace is not one yet: the start
# itself is atomic, and the started job unicity index rejects a second one.
FAIRNESS_CACHE_TTL_SECONDS = 5.0
# the namespaces tried one by one before querying the oldest waiting job among all of them
NAMESPACE_RANDOM_PICKS = 3


def no_op(self, _):  # type: ignore
    return self


QuerySet.__class_getitem__ = types.MethodType(no_op, QuerySet)


class QuerySetManager(Generic[U]):
    def __get__(self, instance: object, cls: type[U]) -> QuerySet[U]:
        return QuerySet(cls, cls._get_collection())


# END monkey patching ### hack ###


JobsTotalByTypeStatusAndDatasetStatus = Mapping[tuple[str, str, str], int]

JobsCountByWorkerSize = Mapping[str, int]


class JobDict(TypedDict):
    job_id: str
    type: str
    dataset: str
    revision: str
    config: Optional[str]
    split: Optional[str]
    unicity_id: str
    namespace: str
    priority: str
    status: str
    difficulty: int
    created_at: datetime
    started_at: Optional[datetime]
    last_heartbeat: Optional[datetime]


class DumpByPendingStatus(TypedDict):
    waiting: list[JobDict]
    started: list[JobDict]


class EmptyQueueError(Exception):
    pass


class JobDoesNotExistError(DoesNotExist):
    pass


class AlreadyStartedJobError(Exception):
    pass


class NoWaitingJobError(Exception):
    pass


class StartedJobError(Exception):
    pass


class JobQueryFilters(TypedDict, total=False):
    difficulty__gt: int
    difficulty__lte: int
    worker_size: WorkerSize
    dataset__nin: list[str]


PA_SCHEMA = Schema(
    {
        "_id": bson.ObjectId,
        "type": pa.string(),
        "dataset": pa.string(),
        "revision": pa.string(),
        "config": pa.string(),
        "split": pa.string(),
        "priority": pa.string(),
        "status": pa.string(),
        "created_at": pa.timestamp("ms"),
        "difficulty": pa.int64(),
    }
)


# States:
# - waiting: started_at is None
# - started: started_at is not None
# For a given set of arguments, only one job is allowed in the started state. No
# restriction for the other states
class JobDocument(Document):
    """A job in the mongoDB database

    Args:
        type (`str`): The type of the job, identifies the queue
        dataset (`str`): The dataset on which to apply the job.
        revision (`str`): The git revision of the dataset.
        config (`str`, *optional*): The config on which to apply the job.
        split (`str`, *optional*): The split on which to apply the job.
        unicity_id (`str`): A string that identifies the job uniquely. Only one job with the same unicity_id can be in
          the started state.
        namespace (`str`): The dataset namespace (user or organization) if any, else the dataset name (canonical name).
        priority (`Priority`, *optional*): The priority of the job. Defaults to Priority.LOW.
        status (`Status`, *optional*): The status of the job. Defaults to Status.WAITING.
        difficulty (`int`): The difficulty of the job: 1=easy, 100=hard as a convention (strictly positive integer).
        created_at (`datetime`): The creation date of the job. When read, it's an offset-naive datetime.
          Use pytz.UTC.localize() to make it timezone-aware.
        started_at (`datetime`, *optional*): When the job has started. When read, it's an offset-naive datetime.
          Use pytz.UTC.localize() to make it timezone-aware.
        last_heartbeat (`datetime`, *optional*): Last time the running job got a heartbeat from the worker.
          When read, it's an offset-naive datetime. Use pytz.UTC.localize() to make it timezone-aware.
        first_job_created_at (`datetime`, *optional*): When the first job for this dataset revision was queued
          (not the git commit time), inherited from the parent job. Missing on jobs created before the field existed.
    """

    meta = {
        "collection": QUEUE_COLLECTION_JOBS,
        "db_alias": QUEUE_MONGOENGINE_ALIAS,
        "indexes": [
            ("dataset", "status"),
            ("type", "dataset", "status"),
            # Former index of the next-waiting-job query with a worker size, replaced by the namespace variant
            # below. Kept until every worker runs the new query; it is removed in a follow-up. The difficulty
            # variant further below is kept until every worker runs with the worker_size filter.
            ("priority", "status", "worker_size", "created_at", "dataset", "namespace"),
            # Index for the next-waiting-job query with a worker size; hinted by name (see
            # NEXT_WAITING_JOB_BY_NAMESPACE_INDEX). namespace comes before created_at, so the namespaces that
            # already have a started job are skipped by the index bounds instead of being walked key by key.
            # It also serves the distinct() on namespace with a DISTINCT_SCAN.
            ("priority", "status", "worker_size", "namespace", "created_at", "dataset"),
            # The same with type before namespace, for the jobs of the preview path (see
            # _get_oldest_waiting_job_of_random_namespace); hinted by name.
            {"fields": QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS, "name": QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME},
            ("priority", "status", "created_at", "difficulty", "dataset", "namespace"),
            ("priority", "status", "type", "namespace", "unicity_id", "created_at", "-difficulty"),
            ("status", "type"),
            ("unicity_id", "status", "-created_at"),
            # At most one started job per unicity_id: start_job relies on it instead of a lock.
            {
                "fields": QUEUE_STARTED_JOB_UNICITY_INDEX_FIELDS,
                "name": QUEUE_STARTED_JOB_UNICITY_INDEX_NAME,
                "unique": True,
                "partialFilterExpression": QUEUE_STARTED_JOB_UNICITY_INDEX_FILTER,
            },
        ],
    }
    type = StringField(required=True)
    dataset = StringField(required=True)
    revision = StringField(required=True)
    config = StringField()
    split = StringField()
    unicity_id = StringField(required=True)
    namespace = StringField(required=True)
    priority = EnumField(Priority, default=Priority.LOW)
    status = EnumField(Status, default=Status.WAITING)
    difficulty = IntField(required=True)
    # Derived from difficulty (see WorkerSizeJobsCountDocument.get_worker_size); it is the equality key the
    # next-waiting-job query uses instead of a range on difficulty.
    worker_size = EnumField(WorkerSize)
    created_at = DateTimeField(required=True)
    started_at = DateTimeField()
    first_job_created_at = DateTimeField()
    last_heartbeat = DateTimeField()
    # Time at which the worker process received SIGTERM for this job (set by the executor signal handler)
    # If set and the job is still running, it means SIGKILL arrived before the job could finish
    terminated_at = DateTimeField()

    def to_dict(self) -> JobDict:
        return {
            "job_id": str(self.pk),  # job.pk is the id. job.id is not recognized by mypy
            "type": self.type,
            "dataset": self.dataset,
            "revision": self.revision,
            "config": self.config,
            "split": self.split,
            "unicity_id": self.unicity_id,
            "namespace": self.namespace,
            "priority": self.priority.value,
            "status": self.status.value,
            "difficulty": self.difficulty,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "last_heartbeat": self.last_heartbeat,
        }

    objects = QuerySetManager["JobDocument"]()

    @classmethod
    def fetch_as_df(cls, query: Optional[Mapping[str, Any]] = None) -> pd.DataFrame:
        """
        Fetch documents matching the query as a Pandas Dataframe.
        """
        query = query if query is not None else {}
        collection = cls._get_collection()
        return find_pandas_all(collection, query, schema=PA_SCHEMA)  # type: ignore

    def info(self) -> JobInfo:
        return JobInfo(
            {
                "job_id": str(self.pk),  # job.pk is the id. job.id is not recognized by mypy
                "type": self.type,
                "params": {
                    "dataset": self.dataset,
                    "revision": self.revision,
                    "config": self.config,
                    "split": self.split,
                },
                "priority": self.priority,
                "difficulty": self.difficulty,
                "started_at": self.started_at,
                "created_at": self.created_at,
                "first_job_created_at": self.first_job_created_at,
            }
        )

    @classmethod
    def get(cls, job_id: str) -> "JobDocument":
        try:
            return cls.objects(pk=job_id).get()
        except DoesNotExist as e:
            raise JobDoesNotExistError(f"Job does not exist: {job_id=}") from e

    def flat_info(self) -> FlatJobInfo:
        return FlatJobInfo(
            {
                "job_id": str(self.pk),  # job.pk is the id. job.id is not recognized by mypy
                "type": self.type,
                "dataset": self.dataset,
                "revision": self.revision,
                "config": self.config,
                "split": self.split,
                "priority": self.priority.value,
                "status": self.status.value,
                "difficulty": self.difficulty,
                "created_at": self.created_at,
            }
        )


def _worker_size_for_difficulty_range(
    difficulty_min: Optional[int], difficulty_max: Optional[int]
) -> Optional[WorkerSize]:
    """Return the worker size whose difficulty interval is exactly [difficulty_min, difficulty_max], if any.

    The intervals are the ones of WorkerSizeJobsCountDocument.get_worker_size: light = (0, 40],
    medium = (40, 70], heavy = (70, 100]. Any other range keeps the range filter on difficulty.
    """
    lower = DEFAULT_DIFFICULTY_MIN if difficulty_min is None else difficulty_min
    upper = DEFAULT_DIFFICULTY_MAX if difficulty_max is None else difficulty_max
    if lower == 0 and upper == 40:
        return WorkerSize.light
    if lower == 40 and upper == 70:
        return WorkerSize.medium
    if lower == 70 and upper == 100:
        return WorkerSize.heavy
    return None


def _get_difficulty_filters(difficulty_min: Optional[int], difficulty_max: Optional[int]) -> JobQueryFilters:
    filters: JobQueryFilters = {}
    if difficulty_min is not None and difficulty_min > DEFAULT_DIFFICULTY_MIN:
        filters["difficulty__gt"] = difficulty_min
    if difficulty_max is not None and difficulty_max < DEFAULT_DIFFICULTY_MAX:
        filters["difficulty__lte"] = difficulty_max
    return filters


class Queue:
    """A queue manages jobs.

    Note that creating a Queue object does not create the queue in the database. It's a view that allows to manipulate
    the jobs. You can create multiple Queue objects, it has no effect on the database.

    It's a FIFO queue, with the following properties:
    - a job is identified by its input arguments: unicity_id (type, dataset, config and split, revision)
    - a job can be in one of the following states: waiting, started
    - a job can be in the queue only once (unicity_id) in the "started" state
    - a job can be in the queue multiple times in the other states
    - a job has a priority (three levels: HIGH, NORMAL and LOW)
    - a job has a difficulty (from 0: easy to 100: hard, as a convention)
    - the queue is ordered by priority then by the creation date of the jobs
    - datasets and users that already have started jobs are de-prioritized (using namespace)
    - for a worker size, the next job is the oldest waiting job of a namespace picked at random, so that the workers
      don't all pick the same job

    Args:
        fairness_cache_ttl_seconds (`float`, *optional*): if positive, the blocked datasets, and the namespaces and
          unicity ids used to select the next job, are read from the database at most once in this interval by this
          object. Defaults to 0 (no cache).
    """

    def __init__(self, fairness_cache_ttl_seconds: float = 0.0) -> None:
        self.fairness_cache_ttl_seconds = fairness_cache_ttl_seconds
        self._fairness_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}

    def _cached(self, key: tuple[Any, ...], compute: Callable[[], T]) -> T:
        if self.fairness_cache_ttl_seconds <= 0:
            return compute()
        entry = self._fairness_cache.get(key)
        if entry is not None and time.monotonic() - entry[0] < self.fairness_cache_ttl_seconds:
            return cast(T, entry[1])
        value = compute()
        self._fairness_cache[key] = (time.monotonic(), value)
        return value

    def add_job(
        self,
        job_type: str,
        dataset: str,
        revision: str,
        difficulty: int,
        config: Optional[str] = None,
        split: Optional[str] = None,
        priority: Priority = Priority.LOW,
    ) -> JobDocument:
        """Add a job to the queue in the waiting state.

        Note that the same "unicity_id" can have multiple jobs in the waiting state, with the same or different
        revisions and or priorities.

        Args:
            job_type (`str`): The type of the job
            dataset (`str`): The dataset on which to apply the job.
            revision (`str`): The git revision of the dataset.
            difficulty (`int`): The difficulty of the job.
            config (`str`, *optional*): The config on which to apply the job.
            split (`str`, *optional*): The config on which to apply the job.
            priority (`Priority`, *optional*): The priority of the job. Defaults to Priority.LOW.

        Returns:
            `JobDocument`: the new job added to the queue
        """
        increase_metric(dataset=dataset, job_type=job_type, status=Status.WAITING, difficulty=difficulty)
        created_at = get_datetime()
        return JobDocument(
            type=job_type,
            dataset=dataset,
            revision=revision,
            config=config,
            split=split,
            unicity_id=inputs_to_string(
                revision=revision, dataset=dataset, config=config, split=split, prefix=job_type
            ),
            namespace=dataset.split("/")[0],
            priority=priority,
            created_at=created_at,
            first_job_created_at=created_at,
            status=Status.WAITING,
            difficulty=difficulty,
            worker_size=WorkerSizeJobsCountDocument.get_worker_size(difficulty),
        ).save()

    def create_jobs(self, job_infos: list[JobInfo]) -> int:
        """Creates jobs in the queue.

        They are created in the waiting state.

        Args:
            job_infos (`list[JobInfo]`): The jobs to be created.

        Returns:
            `int`: The number of created jobs. 0 if we had an exception.
        """
        try:
            created_at = get_datetime()
            jobs = [
                JobDocument(
                    type=job_info["type"],
                    dataset=job_info["params"]["dataset"],
                    revision=job_info["params"]["revision"],
                    config=job_info["params"]["config"],
                    split=job_info["params"]["split"],
                    unicity_id=inputs_to_string(
                        revision=job_info["params"]["revision"],
                        dataset=job_info["params"]["dataset"],
                        config=job_info["params"]["config"],
                        split=job_info["params"]["split"],
                        prefix=job_info["type"],
                    ),
                    namespace=job_info["params"]["dataset"].split("/")[0],
                    priority=job_info["priority"],
                    created_at=job_info.get("created_at") or created_at,
                    # only jobs planned without a parent start the clock: a child keeps its parent's None (unknown)
                    first_job_created_at=job_info.get("first_job_created_at", created_at),
                    status=Status.WAITING,
                    difficulty=job_info["difficulty"],
                    worker_size=WorkerSizeJobsCountDocument.get_worker_size(job_info["difficulty"]),
                )
                for job_info in job_infos
            ]
            for job in jobs:
                increase_metric(
                    dataset=job.dataset, job_type=job.type, status=Status.WAITING, difficulty=job.difficulty
                )
            job_ids = JobDocument.objects.insert(jobs, load_bulk=False)
            return len(job_ids)
        except Exception:
            return 0

    def delete_waiting_jobs_by_job_id(self, job_ids: list[str]) -> int:
        """Delete waiting jobs from the queue given a list of ids.

        If the job ids are not valid, they are ignored.

        Args:
            job_ids (`list[str]`): The list of job ids to delete.

        Returns:
            `int`: The number of deleted jobs
        """
        try:
            existing = JobDocument.objects(pk__in=job_ids, status=Status.WAITING)
            for job in existing.all():
                decrease_metric(job_type=job.type, status=job.status, difficulty=job.difficulty)
            deleted_jobs = existing.delete()
            return 0 if deleted_jobs is None else deleted_jobs
        except Exception:
            return 0

    def update_job(
        self,
        job_id: str,
        priority: Optional[Priority] = None,
        difficulty: Optional[int] = None,
    ) -> JobDocument:
        """Update the priority and/or the difficulty of a job of the queue.

        Only the provided fields are updated. The worker size is derived from the difficulty, so it's updated as
        well: the job is then picked by a worker of the new size. The metrics are updated accordingly.

        A job can be updated whatever its status. Beware that updating the difficulty of a started job does not
        change the worker that is already processing it.

        Args:
            job_id (`str`): id of the job
            priority (`Priority`, *optional*): the new priority of the job. If None, the priority is not changed.
            difficulty (`int`, *optional*): the new difficulty of the job. If None, the difficulty is not changed.

        Raises:
            [`JobDoesNotExistError`]: if the job does not exist

        Returns:
            `JobDocument`: the updated job
        """
        job = JobDocument.get(job_id=job_id)
        # ^ raises JobDoesNotExistError
        previous_difficulty = job.difficulty
        new_difficulty: Optional[int] = None
        updates: dict[str, Any] = {}
        if priority is not None and job.priority != priority:
            updates["priority"] = priority
        if difficulty is not None and job.difficulty != difficulty:
            updates["difficulty"] = difficulty
            updates["worker_size"] = WorkerSizeJobsCountDocument.get_worker_size(difficulty=difficulty)
            new_difficulty = difficulty
        if updates:
            logging.info(f"Updating job {job_id} ({job.unicity_id}): {updates}")
            JobDocument.objects(pk=job.pk).update(
                write_concern={"w": "majority", "fsync": True},
                read_concern={"level": "majority"},
                **updates,
            )
            job.reload()
            if new_difficulty is not None and job.status == Status.WAITING:
                # ^ only the waiting jobs are counted in the worker size metrics
                update_worker_size_metrics(
                    dataset=job.dataset,
                    previous_difficulty=previous_difficulty,
                    new_difficulty=new_difficulty,
                )
        return job

    def promote_jobs(
        self,
        dataset: str,
        job_types: list[str],
        config: Optional[str] = None,
        split: Optional[str] = None,
        priority: Priority = Priority.HIGH,
    ) -> int:
        """Raise to a priority the lower priority waiting and started jobs of a dataset, for the given job types.

        A new revision deletes the waiting jobs of the other revisions, so the waiting jobs are the ones of the current
        revision. A started job is promoted too: finish_job reads its priority again, so its children are created with
        it. The metrics do not depend on the priority, so they are left untouched.

        Args:
            dataset (`str`): the dataset name
            job_types (`list[str]`): the job types to promote
            config (`str`, *optional*): if not None, only the jobs of this config are promoted
            split (`str`, *optional*): if not None, only the config-level jobs and the jobs of this split are promoted
            priority (`Priority`, *optional*): the priority to set, HIGH by default

        Returns:
            `int`: the number of promoted jobs
        """
        priorities = list(Priority)
        lower_priorities = priorities[priorities.index(priority) + 1 :]
        query: dict[str, Any] = {
            "type": {"$in": job_types},
            "dataset": dataset,
            "status": {"$in": [Status.WAITING.value, Status.STARTED.value]},
            "priority": {"$in": [lower_priority.value for lower_priority in lower_priorities]},
        }
        if config is not None:
            query["config"] = config
        if split is not None:
            query["split"] = {"$in": [None, split]}
        # mongoengine's update() drops the hint, so the update goes through pymongo
        result = JobDocument._get_collection().update_many(
            query, {"$set": {"priority": priority.value}}, hint=PROMOTE_JOBS_INDEX
        )
        if result.modified_count:
            logging.info(
                f"Promoted {result.modified_count} jobs of {dataset} {config=} {split=} to the {priority.value} priority"
            )
        return result.modified_count

    def delete_job(self, job_id: str) -> JobDocument:
        """Delete a job of the queue, whatever its status.

        The metrics are updated. Once a started job is deleted, another job with the same unicity_id can be started.

        Beware that a started job is only deleted from the queue: the worker that processes it is not interrupted,
        it can even save its result in the cache. But its call to finish_job() will be a no-op, as the job does not
        exist anymore.

        Args:
            job_id (`str`): id of the job

        Raises:
            [`JobDoesNotExistError`]: if the job does not exist

        Returns:
            `JobDocument`: the deleted job. The document is stale: it does not exist in the database anymore.
        """
        job = JobDocument.get(job_id=job_id)
        # ^ raises JobDoesNotExistError
        logging.info(f"Deleting job {job_id} ({job.unicity_id}), status: {job.status.value}")
        decrease_metric(job_type=job.type, status=job.status, difficulty=job.difficulty)
        job.delete()
        return job

    def _get_oldest_waiting_job_of_random_namespace(
        self,
        namespaces: list[str],
        priority: Priority,
        filters: JobQueryFilters,
        preview_namespaces: set[str],
        excluded_unicity_ids: Optional[set[str]] = None,
    ) -> Optional[JobDocument]:
        """Get the oldest waiting job of a namespace picked at random, for a worker size, a preview job first.

        First, a few of the namespaces that have a waiting job of the preview path (PREVIEW_JOB_TYPES) are tried,
        with the type restriction. Only these picked namespaces are queried: the planner merges the created_at ordered
        scans of at most 200 (namespace, type) ranges, and beyond it sorts all the waiting preview jobs in memory.
        Then, without the type restriction, a few namespaces are tried, then the oldest waiting job among all the other
        ones is returned. The namespaces are the same in both passes: a namespace with many preview jobs gets no more
        workers, only the order of the jobs of the candidate namespaces changes.

        The namespaces come from lists that can be a few seconds old: a picked namespace can have no waiting job
        anymore.
        """
        unicity_filter: dict[str, Any] = {"unicity_id__nin": excluded_unicity_ids} if excluded_unicity_ids else {}
        preview_candidates = [namespace for namespace in namespaces if namespace in preview_namespaces]
        preview_picks = min(NAMESPACE_RANDOM_PICKS, len(preview_candidates))
        picked_preview_namespaces = random.sample(preview_candidates, k=preview_picks)  # nosec
        picked_namespaces = random.sample(namespaces, k=min(NAMESPACE_RANDOM_PICKS, len(namespaces)))  # nosec
        other_namespaces = list(set(namespaces).difference(picked_namespaces))
        queries: list[tuple[dict[str, Any], str]] = [
            ({"namespace": namespace, "type__in": PREVIEW_JOB_TYPES}, QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME)
            for namespace in picked_preview_namespaces
        ] + [({"namespace": namespace}, NEXT_WAITING_JOB_BY_NAMESPACE_INDEX) for namespace in picked_namespaces]
        if other_namespaces:
            queries.append(({"namespace__in": other_namespaces}, NEXT_WAITING_JOB_BY_NAMESPACE_INDEX))
        for query, index_hint in queries:
            with StepProfiler("queue.start_job", "next_waiting_job"):
                next_waiting_job = (
                    JobDocument.objects(status=Status.WAITING, priority=priority, **query, **unicity_filter, **filters)
                    .order_by("+created_at")
                    .only("type", "dataset", "revision", "config", "split", "priority", "unicity_id")
                    .hint(index_hint)
                    .no_cache()
                    .first()
                )
            if next_waiting_job is not None:
                return next_waiting_job
        return None

    def _get_waiting_namespaces(
        self, priority: Priority, worker_size: WorkerSize, preview_only: bool = False
    ) -> set[str]:
        """List the namespaces with waiting jobs (of the preview path if preview_only), with a DISTINCT_SCAN.

        The distinct command is used directly: the pymongo type stubs do not expose its hint option.
        """
        jobs_collection = JobDocument._get_collection()
        query: dict[str, Any] = {
            "priority": priority.value,
            "status": Status.WAITING.value,
            "worker_size": worker_size.value,
        }
        index_hint = NEXT_WAITING_JOB_BY_NAMESPACE_INDEX
        if preview_only:
            query["type"] = {"$in": PREVIEW_JOB_TYPES}
            index_hint = QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME
        return self._cached(
            ("waiting_namespaces", priority, worker_size, preview_only),
            lambda: set(
                jobs_collection.database.command(
                    {"distinct": jobs_collection.name, "key": "namespace", "query": query, "hint": index_hint}
                )["values"]
            ),
        )

    def _get_next_waiting_job_for_priority(
        self,
        priority: Priority,
        difficulty_min: Optional[int] = None,
        difficulty_max: Optional[int] = None,
    ) -> JobDocument:
        """Get the next job in the queue for a given priority.

        For a given priority, get the waiting job with the oldest creation date:
        - among the datasets that are not rate-limited
        - among the datasets that still have no started job
        - if none, among the datasets that have the least started jobs:
          - ensuring that the unicity_id field is unique among the started jobs.

        For a worker size, the job is the oldest one of a namespace picked at random among these namespaces, not the
        oldest one of all of them: else all the workers of the size pick the same job, and all but one fail to start it.
        And among these namespaces, a job of the preview path (PREVIEW_JOB_TYPES) is picked before the other jobs.

        Args:
            priority (`Priority`): The priority of the job.
            difficulty_min (`int`, *optional*): if not None, only jobs with a difficulty greater or equal to this value are considered.
            difficulty_max (`int`, *optional*): if not None, only jobs with a difficulty lower or equal to this value are considered.

        Raises:
            [`EmptyQueueError`]: if there is no waiting job in the queue that satisfies the restrictions above.

        Returns:
            `JobDocument`: the next waiting job for priority
        """
        logging.debug(f"Getting next waiting job for priority {priority}")
        with StepProfiler("queue.start_job", "blocked_datasets"):
            blocked_datasets = self._cached(("blocked_datasets",), get_blocked_datasets)
        logging.debug(f"Blocked datasets: {blocked_datasets}")

        filters: JobQueryFilters = {}
        worker_size = _worker_size_for_difficulty_range(difficulty_min=difficulty_min, difficulty_max=difficulty_max)
        if worker_size is not None:
            # Equality on worker_size is served by the index prefix; a range on difficulty is a residual filter
            # applied after the created_at sort, which made every poll scan all the older jobs of the other sizes.
            filters["worker_size"] = worker_size
            index_hint = NEXT_WAITING_JOB_BY_NAMESPACE_INDEX
        else:
            filters.update(_get_difficulty_filters(difficulty_min=difficulty_min, difficulty_max=difficulty_max))
            index_hint = "priority_1_status_1_created_at_1_difficulty_1_dataset_1_namespace_1"
        if blocked_datasets:
            filters["dataset__nin"] = blocked_datasets
        started_jobs = JobDocument.objects(status=Status.STARTED, **filters)
        with StepProfiler("queue.start_job", "started_jobs"):
            started_job_namespaces = self._cached(
                ("started_job_namespaces", difficulty_min, difficulty_max),
                lambda: [job.namespace for job in started_jobs.only("namespace")],
            )
        logging.debug(f"Started job namespaces: {started_job_namespaces}")

        next_waiting_job: Optional[JobDocument] = None
        waiting_namespaces: set[str] = set()
        preview_namespaces: set[str] = set()
        if worker_size is not None:
            # With namespace__nin, the index is walked in created_at order and every key of an excluded namespace
            # is examined and discarded. A namespace with a huge backlog and one started job (e.g. 680k waiting
            # jobs) made each poll examine all its keys. Instead, list the namespaces that have waiting jobs
            # (a DISTINCT_SCAN: one key per namespace), keep those without started jobs, and query them with $in:
            # the index bounds then skip the excluded namespaces entirely.
            with StepProfiler("queue.start_job", "waiting_namespaces"):
                waiting_namespaces = self._get_waiting_namespaces(priority=priority, worker_size=worker_size)
            if not waiting_namespaces:
                raise EmptyQueueError("no job available with the priority")
            with StepProfiler("queue.start_job", "waiting_preview_namespaces"):
                preview_namespaces = self._get_waiting_namespaces(
                    priority=priority, worker_size=worker_size, preview_only=True
                )
            excluded_namespaces = set(started_job_namespaces)
            next_waiting_job = self._get_oldest_waiting_job_of_random_namespace(
                namespaces=[namespace for namespace in waiting_namespaces if namespace not in excluded_namespaces],
                preview_namespaces=preview_namespaces,
                priority=priority,
                filters=filters,
            )
        else:
            next_waiting_job = (
                JobDocument.objects(
                    status=Status.WAITING,
                    namespace__nin=set(started_job_namespaces),
                    priority=priority,
                    **filters,
                )
                .order_by("+created_at")
                .only("type", "dataset", "revision", "config", "split", "priority", "unicity_id")
                # Pin the index: another index shares the (priority, status) prefix and the planner kept
                # trialing both on every plan-cache miss, replanning constantly and saturating the primary CPU.
                .hint(index_hint)
                .no_cache()
                .first()
            )

        # ^ no_cache should generate a query on every iteration, which should solve concurrency issues between workers
        if next_waiting_job is not None:
            return next_waiting_job
        logging.debug("No waiting job for namespace without started job")

        # all the waiting jobs, if any, are for namespaces that already have started jobs.
        #
        # Let's:
        # - exclude the blocked datasets
        # - exclude the waiting jobs which unicity_id is already in a started job
        # and, among the remaining waiting jobs, let's:
        # - select the oldest waiting job for the namespace with the least number of started jobs
        started_unicity_ids = self._cached(
            ("started_unicity_ids", difficulty_min, difficulty_max),
            lambda: {job.unicity_id for job in started_jobs.only("unicity_id")},
        )
        descending_frequency_namespace_counts = [
            [namespace, count] for namespace, count in Counter(started_job_namespaces).most_common()
        ]
        logging.debug(f"Descending frequency namespace counts: {descending_frequency_namespace_counts}")
        descending_frequency_namespace_groups = [
            [item[0] for item in data] for (_, data) in groupby(descending_frequency_namespace_counts, itemgetter(1))
        ]
        # maybe we could get rid of this loop
        while descending_frequency_namespace_groups:
            least_common_namespaces_group = descending_frequency_namespace_groups.pop()
            logging.debug(f"Least common namespaces group: {least_common_namespaces_group}")
            if worker_size is not None:
                next_waiting_job = self._get_oldest_waiting_job_of_random_namespace(
                    namespaces=[
                        namespace for namespace in least_common_namespaces_group if namespace in waiting_namespaces
                    ],
                    preview_namespaces=preview_namespaces,
                    priority=priority,
                    filters=filters,
                    excluded_unicity_ids=started_unicity_ids,
                )
            else:
                next_waiting_job = (
                    JobDocument.objects(
                        status=Status.WAITING,
                        namespace__in=least_common_namespaces_group,
                        unicity_id__nin=started_unicity_ids,
                        priority=priority,
                        **filters,
                    )
                    .order_by("+created_at")
                    .only("type", "dataset", "revision", "config", "split", "priority", "unicity_id")
                    .no_cache()
                    .first()
                )
            if next_waiting_job is not None:
                return next_waiting_job
        raise EmptyQueueError("no job available with the priority")

    def get_next_waiting_job(
        self,
        difficulty_min: Optional[int] = None,
        difficulty_max: Optional[int] = None,
    ) -> JobDocument:
        """Get the next job in the queue.

        Get the waiting job with the oldest creation date with the following criteria:
        - among the datasets that are not rate-limited,
        - among the highest priority jobs,
        - among the datasets that still have no started job.
        - if none, among the datasets that have the least started jobs:
          - ensuring that the unicity_id field is unique among the started jobs.
        For a worker size, it's the oldest one of a namespace picked at random, a job of the preview path first (see
        _get_next_waiting_job_for_priority).

        Args:
            difficulty_min (`int`, *optional*): if not None, only jobs with a difficulty greater or equal to this value are considered.
            difficulty_max (`int`, *optional*): if not None, only jobs with a difficulty lower or equal to this value are considered.

        Raises:
            [`EmptyQueueError`]: if there is no waiting job in the queue that satisfies the restrictions above.

        Returns:
            `JobDocument`: the next waiting job
        """
        for priority in [Priority.HIGH, Priority.NORMAL, Priority.LOW]:
            with contextlib.suppress(EmptyQueueError):
                return self._get_next_waiting_job_for_priority(
                    priority=priority,
                    difficulty_min=difficulty_min,
                    difficulty_max=difficulty_max,
                )
        raise EmptyQueueError("no job available")

    def _start_newest_job_and_delete_others(
        self, job: JobDocument, difficulty_min: Optional[int] = None, difficulty_max: Optional[int] = None
    ) -> JobDocument:
        """Start a job (the newest one for unicity_id in the difficulty range) and delete the older ones.

        The job is started with one conditional update: only a waiting job can be started, and the unique index on
        the started jobs rejects a second started job for the same unicity_id.

        Args:
            job (`JobDocument`): the job to start
            difficulty_min (`int`, *optional*): if not None, only jobs with a difficulty greater than this value are started.
            difficulty_max (`int`, *optional*): if not None, only jobs with a difficulty lower or equal to this value are started.

        Raises:
            [`AlreadyStartedJobError`]: if a started job already exist for the same unicity_id.
            [`NoWaitingJobError`]: if no waiting job is left for the same unicity_id (another worker started it).

        Returns:
            `JobDocument`: the started job
        """
        with StepProfiler("queue.start_job", "start_newest_job"):
            # the mongo-types stubs miss the WriteConcern arguments and type ReturnDocument.AFTER as a bool
            collection = JobDocument._get_collection().with_options(
                write_concern=WriteConcern(w="majority", fsync=True)  # type: ignore[call-arg]
            )
            try:
                # most recently queued first: created_at can be inherited (PREVIEW_PATH)
                started_job_son = collection.find_one_and_update(
                    JobDocument.objects(
                        unicity_id=job.unicity_id,
                        status=Status.WAITING,
                        **_get_difficulty_filters(difficulty_min=difficulty_min, difficulty_max=difficulty_max),
                    )._query,
                    {"$set": {"status": Status.STARTED.value, "started_at": get_datetime()}},
                    sort=[("_id", DESCENDING)],
                    return_document=ReturnDocument.AFTER,  # type: ignore[arg-type]
                )
            except DuplicateKeyError as err:
                raise AlreadyStartedJobError(f"job {job.unicity_id} has been started by another worker") from err
            if started_job_son is None:
                raise NoWaitingJobError(f"no waiting job could be found for {job.unicity_id}")
            started_job = JobDocument._from_son(started_job_son)
            update_metrics_for_type(
                dataset=started_job.dataset,
                job_type=started_job.type,
                previous_status=Status.WAITING,
                new_status=Status.STARTED,
                difficulty=started_job.difficulty,
            )
            # and delete the older waiting jobs, if any: a job queued after the start must run after this one
            other_waiting_job_ids = [
                other_job.pk
                for other_job in JobDocument.objects(
                    unicity_id=job.unicity_id, status=Status.WAITING, pk__lt=started_job.pk
                ).only("id")
            ]
            if other_waiting_job_ids:
                self.delete_waiting_jobs_by_job_id(job_ids=other_waiting_job_ids)
            return started_job

    def start_job(
        self,
        difficulty_min: Optional[int] = None,
        difficulty_max: Optional[int] = None,
    ) -> JobInfo:
        """Start the next job in the queue.

        The job is moved from the waiting state to the started state. Only one job per unicity_id can be started.

        Args:
            difficulty_min: if not None, only jobs with a difficulty greater or equal to this value are considered.
            difficulty_max: if not None, only jobs with a difficulty lower or equal to this value are considered.

        Raises:
            [`EmptyQueueError`]: if there is no job in the queue, within the limit of the maximum number of started jobs
                for a dataset
            [`AlreadyStartedJobError`]: if a started job already exist for the same unicity_id
            [`NoWaitingJobError`]: if the job has been started by another worker in the meantime

        Returns:
            `JobInfo`: the job id, the type, the input arguments: dataset, revision, config and split
        """

        logging.debug("looking for a job to start")
        next_waiting_job = self.get_next_waiting_job(
            difficulty_min=difficulty_min,
            difficulty_max=difficulty_max,
        )
        logging.debug(f"job found: {next_waiting_job}")
        # ^ can raise EmptyQueueError
        started_job = self._start_newest_job_and_delete_others(
            job=next_waiting_job, difficulty_min=difficulty_min, difficulty_max=difficulty_max
        )
        return started_job.info()

    def start_job_of_revision(
        self,
        job_types: list[str],
        dataset: str,
        revision: str,
        priority: Priority,
        difficulty_min: Optional[int] = None,
        difficulty_max: Optional[int] = None,
    ) -> JobInfo:
        """Start the oldest waiting job of these types for a dataset revision, outside of the namespace fairness.

        The worker that finished a job on the path to a first preview starts the next step itself: else the next step
        waits for a worker that picks its namespace at random, which takes ~10s when all the workers are busy.

        Args:
            job_types (`list[str]`): the types of the job to start.
            dataset (`str`): the dataset.
            revision (`str`): the revision of the dataset.
            priority (`Priority`): the priority of the job to start.
            difficulty_min: if not None, only jobs with a difficulty greater than this value are considered.
            difficulty_max: if not None, only jobs with a difficulty lower or equal to this value are considered.

        Raises:
            [`EmptyQueueError`]: if there is no such waiting job, or if the dataset is blocked
            [`AlreadyStartedJobError`]: if a started job already exist for the same unicity_id
            [`NoWaitingJobError`]: if the job has been started by another worker in the meantime

        Returns:
            `JobInfo`: the job id, the type, the input arguments: dataset, revision, config and split
        """
        if dataset in self._cached(("blocked_datasets",), get_blocked_datasets):
            raise EmptyQueueError(f"the dataset {dataset} is blocked")
        filters = _get_difficulty_filters(difficulty_min=difficulty_min, difficulty_max=difficulty_max)
        with StepProfiler("queue.start_job_of_revision", "next_waiting_job"):
            next_waiting_job = (
                JobDocument.objects(
                    type__in=job_types,
                    dataset=dataset,
                    status=Status.WAITING,
                    revision=revision,
                    priority=priority,
                    **filters,
                )
                .order_by("+created_at")
                .only("type", "dataset", "revision", "config", "split", "priority", "unicity_id")
                .hint("type_1_dataset_1_status_1")
                .no_cache()
                .first()
            )
        if next_waiting_job is None:
            raise EmptyQueueError(f"no waiting job of types {job_types} for {dataset} at {revision}")
        return self._start_newest_job_and_delete_others(
            job=next_waiting_job, difficulty_min=difficulty_min, difficulty_max=difficulty_max
        ).info()

    def get_job_with_id(self, job_id: str) -> JobDocument:
        """Get the job for a given job id.

        Args:
            job_id (`str`): id of the job

        Raises:
            [`DoesNotExist`]: if the job does not exist

        Returns:
            `JobDocument`: the requested job
        """
        return JobDocument.objects(pk=job_id).get()

    def get_job_type(self, job_id: str) -> str:
        """Get the job type for a given job id.

        Args:
            job_id (`str`): id of the job

        Raises:
            [`DoesNotExist`]: if the job does not exist

        Returns:
            `str`: the job type
        """
        job = self.get_job_with_id(job_id=job_id)
        return job.type

    def _get_started_job(self, job_id: str) -> JobDocument:
        """Get a started job, and raise if it's not in the correct format
          (does not exist, not started, incorrect values for started_at).

        Args:
            job_id (`str`): id of the job

        Returns:
            `Job`: the started job
        """
        job = JobDocument.objects(pk=job_id).get()
        if job.status is not Status.STARTED:
            raise StartedJobError(f"job {job.unicity_id} has a not the STARTED status ({job.status.value}).")
        if job.started_at is None:
            raise StartedJobError(f"job {job.unicity_id} has an empty started_at field.")
        return job

    def get_started_job_priority(self, job_id: str) -> Optional[Priority]:
        """Get the priority of a started job, which can change while the job runs.

        Args:
            job_id (`str`): id of the job

        Returns:
            `Priority`, *optional*: the priority of the job, or None if the job does not exist, is not started, or had
              not the expected format (STARTED status, non-empty started_at)
        """
        try:
            return self._get_started_job(job_id=job_id).priority
        except DoesNotExist:
            logging.error(f"job {job_id} does not exist.")
        except StartedJobError as e:
            logging.debug(f"job {job_id} has not the expected format for a started job: {e}")
        return None

    def finish_job(self, job_id: str) -> Optional[Priority]:
        """Finish a job in the queue.

        The job is deleted. The duration is saved in pastJobs.

        Args:
            job_id (`str`): id of the job

        Returns:
            `Priority`, *optional*: the priority of the job, if the job was successfully finished.
        """
        try:
            job = self._get_started_job(job_id=job_id)
        except DoesNotExist:
            logging.error(f"job {job_id} does not exist. Aborting.")
            return None
        except StartedJobError as e:
            logging.error(f"job {job_id} has not the expected format for a started job. Aborting: {e}")
            return None
        decrease_metric(job_type=job.type, status=job.status, difficulty=job.difficulty)
        was_blocked = False
        if job.started_at is not None:
            was_blocked = create_past_job(
                dataset=job.dataset,
                started_at=pytz.UTC.localize(job.started_at),
                finished_at=get_datetime(),
            )
        job_priority = job.priority
        job.delete()
        if was_blocked:
            # The dataset is now rate-limited. Its waiting jobs must leave the queue: the next-waiting-job
            # query excludes blocked datasets with a residual `$nin` filter, so every worker would skip
            # every one of these jobs on every poll (~100k such jobs cost the primary 13 CPU cores). The
            # daily backfill re-creates the missing jobs once the blockage has expired.
            num_deleted = self.delete_dataset_waiting_jobs(dataset=job.dataset)
            logging.info(f"dataset {job.dataset} has been blocked: deleted {num_deleted} waiting jobs")
            pending_jobs = self.get_pending_jobs_df(dataset=job.dataset)
            for _, pending_job in pending_jobs.iterrows():
                decrease_worker_size_metrics(pending_job["difficulty"])

        return job_priority

    def backfill_missing_worker_size(self) -> int:
        """Set worker_size on the jobs that lack it (jobs created by code predating the field).

        The migration backfills the collection once; this covers the jobs inserted by the previous version of the
        services while the new one rolls out, which the next-waiting-job query would otherwise never see.

        Returns:
            `int`: the number of updated jobs
        """
        updated = 0
        for worker_size, difficulty_filters in [
            (WorkerSize.light, {"difficulty__lte": 40}),
            (WorkerSize.medium, {"difficulty__gt": 40, "difficulty__lte": 70}),
            (WorkerSize.heavy, {"difficulty__gt": 70}),
        ]:
            updated += JobDocument.objects(worker_size__exists=False, **difficulty_filters).update(
                worker_size=worker_size
            )
        return updated

    def delete_dataset_waiting_jobs(self, dataset: str) -> int:
        """
        Delete all the waiting jobs for a given dataset.

        Args:
            dataset (`str`): dataset name

        Returns:
            `int`: the number of deleted jobs
        """
        existing_waiting_jobs = JobDocument.objects(dataset=dataset, status=Status.WAITING)
        for job in existing_waiting_jobs.no_cache():
            decrease_metric(job_type=job.type, status=job.status, difficulty=job.difficulty)
        num_deleted_jobs = existing_waiting_jobs.delete()
        return 0 if num_deleted_jobs is None else num_deleted_jobs

    def is_job_in_process(
        self, job_type: str, dataset: str, revision: str, config: Optional[str] = None, split: Optional[str] = None
    ) -> bool:
        """Check if a job is in process (waiting or started).

        Args:
            job_type (`str`): job type
            dataset (`str`): dataset name
            revision (`str`): dataset git revision
            config (`str`, *optional*): config name. Defaults to None.
            split (`str`, *optional*): split name. Defaults to None.

        Returns:
            `bool`: whether the job is in process (waiting or started)
        """
        return (
            JobDocument.objects(
                type=job_type,
                dataset=dataset,
                revision=revision,
                config=config,
                split=split,
            ).count()
            > 0
        )

    def _get_df(self, jobs: list[FlatJobInfo]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "job_id": pd.Series([job["job_id"] for job in jobs], dtype="str"),
                "type": pd.Series([job["type"] for job in jobs], dtype="category"),
                "dataset": pd.Series([job["dataset"] for job in jobs], dtype="str"),
                "revision": pd.Series([job["revision"] for job in jobs], dtype="str"),
                "config": pd.Series([job["config"] for job in jobs], dtype="str"),
                "split": pd.Series([job["split"] for job in jobs], dtype="str"),
                "priority": pd.Categorical(
                    [job["priority"] for job in jobs],
                    ordered=True,
                    categories=[Priority.LOW.value, Priority.NORMAL.value, Priority.HIGH.value],
                ),
                "status": pd.Categorical(
                    [job["status"] for job in jobs],
                    ordered=True,
                    categories=[
                        Status.WAITING.value,
                        Status.STARTED.value,
                    ],
                ),
                "created_at": pd.Series([job["created_at"] for job in jobs], dtype="datetime64[ns]"),
            }
        )
        # ^ does not seem optimal at all, but I get the types right

    def get_pending_jobs_df(self, dataset: str, job_types: Optional[list[str]] = None) -> pd.DataFrame:
        filters = {"dataset": dataset}
        if job_types:
            filters["type"] = {"$in": job_types}  # type: ignore
        df = JobDocument.fetch_as_df(query=filters)
        df.rename(columns={"_id": "job_id"}, inplace=True)
        df["priority"] = pd.Categorical(
            df["priority"],
            ordered=True,
            categories=[Priority.LOW.value, Priority.NORMAL.value, Priority.HIGH.value],
        )
        df["status"] = pd.Categorical(
            df["status"],
            ordered=True,
            categories=[
                Status.WAITING.value,
                Status.STARTED.value,
            ],
        )
        return df

    def has_pending_jobs(
        self, dataset: str, job_types: Optional[list[str]] = None, status: Optional[Status] = None
    ) -> bool:
        filters: dict[str, Any] = {}
        if job_types:
            filters["type__in"] = job_types
        if status:
            filters["status"] = status
        return JobDocument.objects(**filters, dataset=dataset).count() > 0

    # special reports
    def get_jobs_total_by_type_status_and_dataset_status(self) -> JobsTotalByTypeStatusAndDatasetStatus:
        """Count the number of jobs by job type, status and dataset status.

        Returns:
            an object with the total of jobs by job type, status and dataset status.
            Keys are a tuple (job_type, status, dataset_status), and values are the total of jobs.
        """
        blocked_datasets = get_blocked_datasets()

        return {
            (metric["job_type"], metric["status"], metric["dataset_status"]): metric["total"]
            for metric in JobDocument.objects()
            .read_preference(ReadPreference.SECONDARY_PREFERRED)
            .aggregate(
                [
                    # NOTE: Removed unnecessary $sort before $group - was causing COLLSCAN
                    {
                        # TODO(SL): optimize this part?
                        "$addFields": {
                            "dataset_status": {
                                "$cond": {
                                    "if": {"$in": ["$dataset", blocked_datasets]},
                                    "then": DATASET_STATUS_BLOCKED,
                                    "else": DATASET_STATUS_NORMAL,
                                }
                            }
                        }
                    },
                    {
                        "$group": {
                            "_id": {"type": "$type", "status": "$status", "dataset_status": "$dataset_status"},
                            "total": {"$sum": 1},
                        }
                    },
                    {
                        "$project": {
                            "job_type": "$_id.type",
                            "status": "$_id.status",
                            "dataset_status": "$_id.dataset_status",
                            "total": "$total",
                        }
                    },
                ]
            )
        }

    def get_jobs_count_by_worker_size(self) -> JobsCountByWorkerSize:
        """Count the number of jobs by worker size.

        Returns:
            an object with the total of jobs by worker size.
            Keys are worker_size, and values are the jobs count.
        """
        blocked_datasets = get_blocked_datasets()

        return {
            WorkerSize.heavy.name: JobDocument.objects(
                dataset__nin=blocked_datasets, difficulty__lte=100, difficulty__gt=70
            )
            .read_preference(ReadPreference.SECONDARY_PREFERRED)
            .count(),
            WorkerSize.medium.name: JobDocument.objects(
                dataset__nin=blocked_datasets, difficulty__lte=70, difficulty__gt=40
            )
            .read_preference(ReadPreference.SECONDARY_PREFERRED)
            .count(),
            WorkerSize.light.name: JobDocument.objects(
                dataset__nin=blocked_datasets, difficulty__lte=40, difficulty__gt=0
            )
            .read_preference(ReadPreference.SECONDARY_PREFERRED)
            .count(),
        }

    def get_dump_with_status(self, status: Status, job_type: str) -> list[JobDict]:
        """Get the dump of the jobs with a given status and a given type.

        Args:
            status (`Status`): status of the jobs
            job_type (`str`): job type

        Returns:
            `list[JobDict]`: a list of jobs with the given status and the given type
        """
        return [
            d.to_dict()
            for d in JobDocument.objects(status=status.value, type=job_type).read_preference(
                ReadPreference.SECONDARY_PREFERRED
            )
        ]

    def get_dump_by_pending_status(self, job_type: str) -> DumpByPendingStatus:
        """Get the dump of the jobs by pending status for a given job type.

        Returns:
            `DumpByPendingStatus`: a dictionary with the dump of the jobs for each pending status
        """
        return {
            "waiting": self.get_dump_with_status(job_type=job_type, status=Status.WAITING),
            "started": self.get_dump_with_status(job_type=job_type, status=Status.STARTED),
        }

    def get_dataset_pending_jobs_for_type(self, dataset: str, job_type: str) -> list[JobDict]:
        """Get the pending jobs of a dataset for a given job type.

        Returns:
            `list[JobDict]`: an array of the pending jobs for the dataset and the given job type
        """
        return [
            d.to_dict()
            for d in JobDocument.objects(type=job_type, dataset=dataset).read_preference(
                ReadPreference.SECONDARY_PREFERRED
            )
        ]

    def heartbeat(self, job_id: str) -> None:
        """Update the job `last_heartbeat` field with the current date.
        This is used to keep track of running jobs.
        If a job doesn't have recent heartbeats, it means it crashed at one point and is considered a zombie.
        """
        job = self.get_job_with_id(job_id)
        # no need to update metrics since it is just the last_heartbeat
        job.update(last_heartbeat=get_datetime())

    def set_terminated(self, job_id: str) -> None:
        """Mark a job as terminated (SIGTERM was sent to the worker running this job).
        This is set by the executor signal handler when SIGTERM is received.
        """
        try:
            job = self.get_job_with_id(job_id)
            job.update(terminated_at=get_datetime())
        except DoesNotExist:
            logging.debug(f"Cannot set terminated for job {job_id}: job does not exist.")

    def get_stuck_jobs(self, max_seconds_without_heartbeat: float) -> list[tuple["JobInfo", str]]:
        """Get started jobs that are stuck: either missing heartbeats (crashed) or terminated but still running.

        This is a single query that identifies both zombie jobs (crashed, no heartbeats) and
        terminated-but-still-running jobs (SIGTERM received but didn't finish before SIGKILL).

        Args:
            max_seconds_without_heartbeat: maximum seconds since last heartbeat before considering a job stuck.

        Returns:
            `list[tuple[JobInfo, str]]`: list of (job_info, reason) tuples.
                reason is either "missing heartbeats" (crashed) or "terminated" (SIGTERM received but didn't finish).
        """
        started_jobs = JobDocument.objects(status=Status.STARTED)
        if max_seconds_without_heartbeat <= 0:
            return []
        now = get_datetime()
        stuck: list[tuple["JobInfo", str]] = []
        for job in started_jobs:
            # Check for terminated jobs (SIGTERM received but still running)
            if job.terminated_at is not None:
                if (
                    job.last_heartbeat is not None
                    and now >= pytz.UTC.localize(job.terminated_at) + timedelta(seconds=max_seconds_without_heartbeat)
                ) or (
                    job.last_heartbeat is None
                    and now >= pytz.UTC.localize(job.terminated_at) + timedelta(seconds=max_seconds_without_heartbeat)
                ):
                    stuck.append((job.info(), "terminated"))
            # Check for zombie jobs (missing heartbeats, no SIGTERM)
            elif (
                job.last_heartbeat is not None
                and now >= pytz.UTC.localize(job.last_heartbeat) + timedelta(seconds=max_seconds_without_heartbeat)
            ) or (
                job.last_heartbeat is None
                and job.started_at is not None
                and now >= pytz.UTC.localize(job.started_at) + timedelta(seconds=max_seconds_without_heartbeat)
            ):
                stuck.append((job.info(), "missing heartbeats"))
        return stuck

    def get_zombies(self, max_seconds_without_heartbeat: float) -> list["JobInfo"]:
        """Deprecated: use get_stuck_jobs instead."""
        return [
            job_info
            for job_info, reason in self.get_stuck_jobs(max_seconds_without_heartbeat)
            if reason == "missing heartbeats"
        ]

    def get_terminated_jobs(self, max_seconds_after_termination: float) -> list["JobInfo"]:
        """Deprecated: use get_stuck_jobs instead."""
        return [
            job_info
            for job_info, reason in self.get_stuck_jobs(max_seconds_after_termination)
            if reason == "terminated"
        ]
