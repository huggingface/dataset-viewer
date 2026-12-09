# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import logging
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Generator, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property, lru_cache
from http import HTTPStatus
from typing import Optional, Union

import httpx2
import pandas as pd
from bson import ObjectId
from huggingface_hub import DatasetCard, HfApi, HfFileSystem, get_session
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError
from huggingface_hub.utils._headers import build_hf_headers

from libcommon.constants import (
    CONFIG_INFO_KIND,
    CONFIG_SPLIT_NAMES_KIND,
    DATASET_CONFIG_NAMES_KIND,
    DEFAULT_DIFFICULTY_MAX,
    DIFFICULTY_BONUS_BY_FAILED_RUNS,
    EXCEEDED_MAXIMUM_MEMORY_ERROR_CODE,
    MIN_MAIN_SIZE_FOR_LOW_FAN_OUT,
    NUM_FAN_OUT_CHILDREN_WITH_PRIORITY,
    PREVIEW_JOB_TYPES,
    PREVIEW_PATH,
    SPLIT_HAS_PREVIEW_KIND,
    YAML_FIELDS_TO_CHECK,
)
from libcommon.dtos import CachedJob, JobInfo, JobResult, Priority, Status
from libcommon.processing_graph import (
    InputType,
    ProcessingGraph,
    ProcessingStep,
    ProcessingStepDoesNotExist,
    processing_graph,
)
from libcommon.prometheus import TIME_TO_FIRST_PREVIEW, StepProfiler
from libcommon.queue.jobs import Queue
from libcommon.queue.lock import lock
from libcommon.queue.metrics import WorkerSizeJobsCountDocument
from libcommon.simple_cache import (
    CachedArtifactNotFoundError,
    CachedResponseDocument,
    claim_first_preview,
    delete_dataset_responses,
    fetch_names,
    get_cache_entries_df,
    get_min_difficulties,
    get_response,
    get_response_metadata,
    update_revision_of_dataset_responses,
    upsert_response_params,
)
from libcommon.state import ArtifactState, DatasetState, FirstStepsDatasetState
from libcommon.storage_client import StorageClient
from libcommon.utils import get_duration

HUB_DEFAULT_SPLITS = ["train", "validation", "test"]


def order_split_names(split_names: list[str]) -> list[str]:
    """Order the split names as the Hub does: train, validation, test when they are all in this set, else unchanged."""
    ordered = [split for split in HUB_DEFAULT_SPLITS if split in split_names]
    return ordered if len(ordered) == len(split_names) else split_names


# TODO: clean dangling cache entries


@dataclass
class CacheStatus:
    cache_has_different_git_revision: dict[str, ArtifactState] = field(default_factory=dict)
    cache_is_outdated_by_parent: dict[str, ArtifactState] = field(default_factory=dict)
    cache_is_empty: dict[str, ArtifactState] = field(default_factory=dict)
    cache_is_error_to_retry: dict[str, ArtifactState] = field(default_factory=dict)
    cache_is_job_runner_obsolete: dict[str, ArtifactState] = field(default_factory=dict)
    up_to_date: dict[str, ArtifactState] = field(default_factory=dict)

    def as_response(self) -> dict[str, list[str]]:
        return {
            "cache_has_different_git_revision": sorted(self.cache_has_different_git_revision.keys()),
            "cache_is_outdated_by_parent": sorted(self.cache_is_outdated_by_parent.keys()),
            "cache_is_empty": sorted(self.cache_is_empty.keys()),
            "cache_is_error_to_retry": sorted(self.cache_is_error_to_retry.keys()),
            "cache_is_job_runner_obsolete": sorted(self.cache_is_job_runner_obsolete.keys()),
            "up_to_date": sorted(self.up_to_date.keys()),
        }


@dataclass
class QueueStatus:
    in_process: set[str] = field(default_factory=set)

    def as_response(self) -> dict[str, list[str]]:
        return {"in_process": sorted(self.in_process)}


@dataclass
class TasksStatistics:
    num_created_jobs: int = 0
    num_deleted_waiting_jobs: int = 0
    num_deleted_cache_entries: int = 0
    num_updated_cache_entries: int = 0
    num_deleted_storage_directories: int = 0
    num_updated_storage_directories: int = 0
    num_deleted_ref_branches: int = 0

    def add(self, other: "TasksStatistics") -> None:
        self.num_created_jobs += other.num_created_jobs
        self.num_deleted_waiting_jobs += other.num_deleted_waiting_jobs
        self.num_deleted_cache_entries += other.num_deleted_cache_entries
        self.num_updated_cache_entries += other.num_updated_cache_entries
        self.num_deleted_storage_directories += other.num_deleted_storage_directories
        self.num_updated_storage_directories += other.num_updated_storage_directories
        self.num_deleted_ref_branches += other.num_deleted_ref_branches

    def has_tasks(self) -> bool:
        return any(
            [
                self.num_created_jobs > 0,
                self.num_deleted_waiting_jobs > 0,
                self.num_deleted_cache_entries > 0,
                self.num_updated_cache_entries > 0,
                self.num_deleted_storage_directories > 0,
                self.num_updated_storage_directories > 0,
                self.num_deleted_ref_branches > 0,
            ]
        )

    def get_log(self) -> str:
        return (
            f"{self.num_created_jobs} created jobs, {self.num_deleted_waiting_jobs} deleted waiting jobs,"
            f" {self.num_deleted_cache_entries} deleted cache entries, {self.num_updated_cache_entries} updated "
            f"cache entries, {self.num_deleted_storage_directories} deleted"
            f" storage directories, {self.num_updated_storage_directories} updated storage directories, "
            f"{self.num_deleted_ref_branches} emptied ref branches"
        )


@dataclass
class Task(ABC):
    id: str = field(init=False)
    long_id: str = field(init=False)

    @abstractmethod
    def run(self) -> TasksStatistics:
        pass


DEFAULT_JOB_INFOS: list[JobInfo] = []


@dataclass
class CreateJobsTask(Task):
    job_infos: list[JobInfo] = field(default_factory=DEFAULT_JOB_INFOS.copy)

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"CreateJobs,{len(self.job_infos)}"
        types = [job_info["type"] for job_info in self.job_infos]
        self.long_id = f"CreateJobs,{types}"

    def run(self) -> TasksStatistics:
        """
        Create the jobs.

        Returns:
            `TasksStatistics`: The statistics of the jobs creation.
        """
        with StepProfiler(
            method="CreateJobsTask.run",
            step="all",
        ):
            num_created_jobs = Queue().create_jobs(job_infos=self.job_infos)
            if num_created_jobs != len(self.job_infos):
                raise ValueError(
                    f"Something went wrong when creating jobs: {len(self.job_infos)} jobs were supposed to be"
                    f" created, but {num_created_jobs} were created."
                )
            return TasksStatistics(num_created_jobs=num_created_jobs)


@dataclass
class DeleteWaitingJobsTask(Task):
    jobs_df: pd.DataFrame

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteWaitingJobs,{len(self.jobs_df)}"
        types = [row["type"] for _, row in self.jobs_df.iterrows()]
        self.long_id = f"DeleteWaitingJobs,{types}"

    def run(self) -> TasksStatistics:
        """
        Delete the waiting jobs.

        Returns:
            `TasksStatistics`: The statistics of the waiting jobs deletion.
        """
        with StepProfiler(
            method="DeleteWaitingJobsTask.run",
            step="all",
        ):
            num_deleted_waiting_jobs = Queue().delete_waiting_jobs_by_job_id(job_ids=self.jobs_df["job_id"].tolist())
            logging.debug(f"{num_deleted_waiting_jobs} waiting jobs were deleted.")
            return TasksStatistics(num_deleted_waiting_jobs=num_deleted_waiting_jobs)


@dataclass
class DeleteDatasetWaitingJobsTask(Task):
    dataset: str

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteDatasetJobs,{self.dataset}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Delete the dataset waiting jobs.

        Returns:
            `TasksStatistics`: The statistics of the waiting jobs deletion.
        """
        with StepProfiler(
            method="DeleteDatasetWaitingJobsTask.run",
            step="all",
        ):
            return TasksStatistics(num_deleted_waiting_jobs=Queue().delete_dataset_waiting_jobs(dataset=self.dataset))


@dataclass
class DeleteDatasetCacheEntriesTask(Task):
    dataset: str

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteDatasetCacheEntries,{self.dataset}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Delete the dataset cache entries.

        Returns:
            `TasksStatistics`: The statistics of the cache entries deletion.
        """
        with StepProfiler(
            method="DeleteDatasetCacheEntriesTask.run",
            step="all",
        ):
            return TasksStatistics(num_deleted_cache_entries=delete_dataset_responses(dataset=self.dataset))


def _delete_ref_branch(dataset: str, branch: str, committer_hf_token: str) -> TasksStatistics:
    try:
        # a job that commits to the branch holds its lock: deleting the branch would break the commit. The webhook
        # runs this in its event loop, so don't wait for the lock.
        with lock.git_branch(dataset=dataset, branch=branch, owner=f"delete-ref-branch-{ObjectId()}", sleeps=[0]):
            HfApi(token=committer_hf_token).delete_branch(repo_id=dataset, branch=branch, repo_type="dataset")
    except (RevisionNotFoundError, RepositoryNotFoundError):
        return TasksStatistics(num_deleted_ref_branches=0)
    except (HfHubHTTPError, httpx2.TransportError, TimeoutError) as err:
        if isinstance(err, HfHubHTTPError) and err.response.status_code < HTTPStatus.INTERNAL_SERVER_ERROR:
            raise
        # a leftover branch does not prevent the recomputation (the parquet conversion deletes the stale files, and
        # nothing writes to refs/convert/duckdb anymore), and the Hub returns 500s for about an hour after a
        # concurrent deletion left a lock on the ref
        logging.warning(f"Could not delete the {branch} branch of {dataset}: {type(err).__name__} {err}")
        return TasksStatistics(num_deleted_ref_branches=0)
    return TasksStatistics(num_deleted_ref_branches=1)


@dataclass
class DeleteDatasetParquetRefBranchTask(Task):
    dataset: str
    committer_hf_token: str

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteDatasetParquetRefBranchTask,{self.dataset}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Delete the dataset refs/convert/parquet branch.

        Returns:
            `TasksStatistics`: The statistics of the parquet ref branch deletion.
        """
        with StepProfiler(
            method="DeleteDatasetParquetRefBranchTask.run",
            step="all",
        ):
            return _delete_ref_branch(
                dataset=self.dataset, branch="refs/convert/parquet", committer_hf_token=self.committer_hf_token
            )


@dataclass
class DeleteDatasetDuckdbRefBranchTask(Task):
    dataset: str
    committer_hf_token: str

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteDatasetDuckdbRefBranchTask,{self.dataset}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Delete the dataset refs/convert/duckdb branch.

        Returns:
            `TasksStatistics`: The statistics of the duckdb ref branch deletion.
        """
        with StepProfiler(
            method="DeleteDatasetDuckdbRefBranchTask.run",
            step="all",
        ):
            return _delete_ref_branch(
                dataset=self.dataset, branch="refs/convert/duckdb", committer_hf_token=self.committer_hf_token
            )


@dataclass
class UpdateRevisionOfDatasetCacheEntriesTask(Task):
    dataset: str
    old_revision: str
    new_revision: str

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = "UpdateRevisionOfDatasetCacheEntriesTask,1"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Update the revision of the dataset cache entries.

        Returns:
            `TasksStatistics`: The statistics of the cache entries updates.
        """
        with StepProfiler(
            method="UpdateRevisionOfDatasetCacheEntriesTask.run",
            step="all",
        ):
            return TasksStatistics(
                num_updated_cache_entries=update_revision_of_dataset_responses(
                    dataset=self.dataset,
                    old_revision=self.old_revision,
                    new_revision=self.new_revision,
                )
            )


@dataclass
class DeleteDatasetStorageTask(Task):
    dataset: str
    storage_client: StorageClient

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"DeleteDatasetStorageTask,{self.dataset},{self.storage_client.protocol}://{self.storage_client.storage_root}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Delete the dataset directory from the storage.

        Returns:
            `TasksStatistics`: The statistics of the storage directory deletion.
        """
        with StepProfiler(
            method="DeleteDatasetStorageTask.run",
            step="all",
        ):
            return TasksStatistics(
                num_deleted_storage_directories=self.storage_client.delete_dataset_directory(self.dataset)
            )


@dataclass
class UpdateRevisionOfDatasetStorageTask(Task):
    dataset: str
    old_revision: str
    new_revision: str
    storage_client: StorageClient

    def __post_init__(self) -> None:
        # for debug and testing
        self.id = f"UpdateRevisionOfDatasetStorageTask,{self.dataset},{self.storage_client.protocol}://{self.storage_client.storage_root}"
        self.long_id = self.id

    def run(self) -> TasksStatistics:
        """
        Update the revision of the dataset directory from the storage.

        Returns:
            `TasksStatistics`: The statistics of the storage directory update.
        """
        with StepProfiler(
            method="UpdateRevisionOfDatasetStorageTask.run",
            step="all",
        ):
            return TasksStatistics(
                num_updated_storage_directories=self.storage_client.update_revision_of_dataset_revision_directory(
                    self.dataset, self.old_revision, self.new_revision
                )
            )


SupportedTask = Union[
    CreateJobsTask,
    DeleteWaitingJobsTask,
    DeleteDatasetWaitingJobsTask,
    DeleteDatasetCacheEntriesTask,
    DeleteDatasetStorageTask,
    DeleteDatasetDuckdbRefBranchTask,
    DeleteDatasetParquetRefBranchTask,
    UpdateRevisionOfDatasetCacheEntriesTask,
    UpdateRevisionOfDatasetStorageTask,
]


@dataclass
class Plan:
    tasks: list[SupportedTask] = field(init=False)

    def __post_init__(self) -> None:
        self.tasks = []

    def add_task(self, task: SupportedTask) -> None:
        self.tasks.append(task)

    def run(self) -> TasksStatistics:
        """Run all the tasks in the plan.

        Returns:
            `TasksStatistics`: The statistics of the plan (sum of the statistics of the tasks).
        """
        statistics = TasksStatistics()
        for idx, task in enumerate(self.tasks):
            logging.debug(f"Running task [{idx}/{len(self.tasks)}]: {task.long_id}")
            statistics.add(task.run())
        return statistics

    def as_response(self) -> list[str]:
        return sorted(task.id for task in self.tasks)


def get_num_bytes_from_config_infos(dataset: str, config: str, split: Optional[str] = None) -> Optional[int]:
    try:
        resp = get_response(kind=CONFIG_INFO_KIND, dataset=dataset, config=config)
    except CachedArtifactNotFoundError:
        return None
    if "dataset_info" in resp["content"] and isinstance(resp["content"]["dataset_info"], dict):
        dataset_info = resp["content"]["dataset_info"]
        if split is None:
            num_bytes = dataset_info.get("dataset_size")
            if isinstance(num_bytes, int):
                return num_bytes
        elif "splits" in dataset_info and isinstance(dataset_info["splits"], dict):
            split_infos = dataset_info["splits"]
            if split in split_infos and isinstance(split_infos[split], dict):
                split_info = split_infos[split]
                num_bytes = split_info.get("num_bytes")
                if isinstance(num_bytes, int):
                    return num_bytes
    return None


def get_main_size_from_config_names(dataset: str) -> Optional[int]:
    response = (
        CachedResponseDocument.objects(kind=DATASET_CONFIG_NAMES_KIND, dataset=dataset, config=None, split=None)
        .only("content.main_size")
        .first()
    )
    main_size = response.content.get("main_size") if response else None
    return main_size if isinstance(main_size, int) else None


@dataclass
class AfterJobPlan(Plan):
    """
    Plan to create jobs after a processing step has finished.

    Args:
        job_info (`JobInfo`): The job info.
        shortcuts_jobs (`dict[str, CachedJob]`): The list of shortcut job results obtained running job_info
        processing_graph (`ProcessingGraph`): The processing graph.
    """

    job_info: JobInfo
    shortcut_jobs_by_key: dict[str, CachedJob]
    processing_graph: ProcessingGraph

    dataset: str = field(init=False)
    config: Optional[str] = field(init=False)
    split: Optional[str] = field(init=False)
    revision: str = field(init=False)
    priority: Priority = field(init=False)
    queue_place_kept_for: set[str] = field(init=False, default_factory=set)
    num_fan_out_children: Counter[str] = field(init=False, default_factory=Counter)
    min_difficulties: dict[tuple[str, Optional[str], Optional[str]], int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.dataset = self.job_info["params"]["dataset"]
        self.revision = self.job_info["params"]["revision"]
        self.priority = self.job_info["priority"]

        config = self.job_info["params"]["config"]
        split = self.job_info["params"]["split"]
        job_type = self.job_info["type"]
        next_processing_steps: list[tuple[CachedJob, ProcessingStep]] = []
        try:
            processing_step = self.processing_graph.get_processing_step_by_job_type(job_type)
            for next_processing_step in self.processing_graph.get_children(processing_step.name):
                next_processing_steps.append(
                    (
                        {"dataset": self.dataset, "config": config, "split": split, "kind": job_type},
                        next_processing_step,
                    )
                )
        except ProcessingStepDoesNotExist as e:
            raise ValueError(f"Processing step with job type: {job_type} does not exist") from e

        if self.shortcut_jobs_by_key:
            for shortcut_job in self.shortcut_jobs_by_key.values():
                job_type = shortcut_job["kind"]
                try:
                    processing_step = self.processing_graph.get_processing_step_by_job_type(job_type)
                    for next_processing_step in self.processing_graph.get_children(processing_step.name):
                        next_processing_steps.append((shortcut_job, next_processing_step))
                except ProcessingStepDoesNotExist as e:
                    raise ValueError(f"Processing step with job type: {job_type} does not exist") from e

        if len(next_processing_steps) == 0:
            # no next processing step, nothing to do
            return

        # get the dataset infos to estimate difficulty
        if config is not None:
            with StepProfiler("AfterJobPlan", "get_num_bytes"):
                self.num_bytes = get_num_bytes_from_config_infos(dataset=self.dataset, config=config, split=split)
        else:
            self.num_bytes = None

        # get the list of pending jobs for the children
        # note that it can contain a lot of unrelated jobs, we will clean after
        with StepProfiler("AfterJobPlan", "get_pending_jobs_df"):
            self.pending_jobs_df = Queue().get_pending_jobs_df(
                dataset=self.dataset,
                job_types=[next_processing_step[1].job_type for next_processing_step in next_processing_steps],
            )
        with StepProfiler("AfterJobPlan", "get_min_difficulties"):
            self.min_difficulties = get_min_difficulties(
                dataset=self.dataset,
                kinds=[next_processing_step[1].cache_kind for next_processing_step in next_processing_steps],
            )

        self.job_infos_to_create: dict[str, JobInfo] = {}
        config_names: Optional[list[str]] = None
        split_names: Optional[list[str]] = None

        # filter to only get the jobs that are not already in the queue or done using a shortcut
        for cached_job, next_processing_step in next_processing_steps:
            cached_job_input_type: InputType = (
                "split" if cached_job["split"] else ("config" if cached_job["config"] else "dataset")
            )
            if cached_job_input_type == next_processing_step.input_type:
                # same level, one job is expected
                # D -> D, C -> C, S -> S
                self.update(next_processing_step, cached_job["config"], cached_job["split"], cached_job["kind"])
            elif cached_job_input_type in ["config", "split"] and next_processing_step.input_type == "dataset":
                # going to upper level (fan-in), one job is expected
                # S -> D, C -> D
                self.update(next_processing_step, None, None, cached_job["kind"])
            elif cached_job_input_type == "split" and next_processing_step.input_type == "config":
                # going to upper level (fan-in), one job is expected
                # S -> C
                self.update(next_processing_step, cached_job["config"], None, cached_job["kind"])
            elif cached_job_input_type == "dataset" and next_processing_step.input_type == "config":
                # going to lower level (fan-out), one job is expected per config, we need the list of configs
                # D -> C
                if config_names is None:
                    with StepProfiler("AfterJobPlan", "fetch_config_names"):
                        config_names = fetch_names(
                            dataset=self.dataset,
                            config=None,
                            cache_kind=DATASET_CONFIG_NAMES_KIND,
                            names_field="config_names",
                            name_field="config",
                        )  # Note that we use the cached content even the revision is different (ie. maybe obsolete)
                for config_name in config_names:
                    self.update(next_processing_step, config_name, None, cached_job["kind"], fan_out=True)
            elif cached_job_input_type == "config" and next_processing_step.input_type == "split":
                # going to lower level (fan-out), one job is expected per split, we need the list of splits
                # C -> S
                if split_names is None:
                    with StepProfiler("AfterJobPlan", "fetch_split_names"):
                        split_names = fetch_names(
                            dataset=self.dataset,
                            config=config,
                            cache_kind=CONFIG_SPLIT_NAMES_KIND,
                            names_field="splits",
                            name_field="split",
                        )  # Note that we use the cached content even the revision is different (ie. maybe obsolete)
                    split_names = order_split_names(split_names)
                for split_name in split_names:
                    self.update(
                        next_processing_step, cached_job["config"], split_name, cached_job["kind"], fan_out=True
                    )
            else:
                raise NotImplementedError(
                    f"Unsupported input types: {cached_job_input_type} -> {next_processing_step.input_type}"
                )
                # we don't support fan-out dataset-level to split-level (no need for now)
        # Better keep this order: delete, then create
        # Note that all the waiting jobs for other revisions will be deleted
        # The started jobs are ignored, for now.
        if not self.pending_jobs_df.empty:
            self.add_task(DeleteWaitingJobsTask(jobs_df=self.pending_jobs_df))
        if self.job_infos_to_create:
            self.add_task(CreateJobsTask(job_infos=list(self.job_infos_to_create.values())))

    @cached_property
    def num_fan_out_children_with_priority(self) -> int:
        main_size = get_main_size_from_config_names(self.dataset)
        if main_size is not None and main_size >= MIN_MAIN_SIZE_FOR_LOW_FAN_OUT:
            return 1
        return NUM_FAN_OUT_CHILDREN_WITH_PRIORITY

    def update(
        self,
        next_processing_step: ProcessingStep,
        config: Optional[str],
        split: Optional[str],
        parent_kind: str,
        fan_out: bool = False,
    ) -> None:
        # ignore if job was done using a shortcut
        job_key = get_shortcut_job_key(
            {"kind": next_processing_step.job_type, "dataset": self.dataset, "config": config, "split": split}
        )
        if job_key in self.shortcut_jobs_by_key or job_key in self.job_infos_to_create:
            return
        # ignore unrelated jobs
        config_mask = (
            self.pending_jobs_df["config"].isnull() if config is None else self.pending_jobs_df["config"] == config
        )
        split_mask = (
            self.pending_jobs_df["split"].isnull() if split is None else self.pending_jobs_df["split"] == split
        )

        unrelated_jobs_mask = (self.pending_jobs_df["type"] == next_processing_step.job_type) & (
            (self.pending_jobs_df["dataset"] != self.dataset) | (~config_mask) | (~split_mask)
        )
        self.pending_jobs_df = self.pending_jobs_df[~unrelated_jobs_mask]

        jobs_mask = (
            (self.pending_jobs_df["type"] == next_processing_step.job_type)
            & (self.pending_jobs_df["dataset"] == self.dataset)
            & (config_mask)
            & (split_mask)
        )
        ok_jobs_mask = jobs_mask & (self.pending_jobs_df["revision"] == self.revision)
        job_type = next_processing_step.job_type
        on_preview_path = (parent_kind, job_type) in PREVIEW_PATH
        keep_queue_place = on_preview_path and job_type not in self.queue_place_kept_for
        if keep_queue_place:
            self.queue_place_kept_for.add(job_type)
        if fan_out:
            self.num_fan_out_children[job_type] += 1
        child_rank = self.num_fan_out_children[job_type] if fan_out else 1
        # the size is only read when it changes the result
        if child_rank > NUM_FAN_OUT_CHILDREN_WITH_PRIORITY or (
            child_rank > 1 and child_rank > self.num_fan_out_children_with_priority
        ):
            # the configs and splits of a dataset with many of them don't hold the workers
            priority = Priority.LOW
        elif (
            self.priority == Priority.HIGH
            and self.job_info["type"] in PREVIEW_JOB_TYPES
            and (not on_preview_path or child_rank > 1)
        ):
            # a HIGH preview job (promoted because someone asked for the preview) only rushes the preview path, for the
            # first config and the first split: the Hub needs one of each to show a preview
            priority = Priority.NORMAL
        else:
            priority = self.priority
        first_ok_job = ok_jobs_mask.idxmax() if ok_jobs_mask.any() else None
        # dataset-config-names also triggers dataset-split-names, so it is usually already waiting at the back of the
        # line when split names finishes. Such a waiting job stays in pending_jobs_df, to be deleted, and is replaced
        # by one that keeps the queue place. A started job is left alone, and so is a waiting job of a higher
        # priority (e.g. the one of the first config, when a LOW config finishes): it will read all the split names.
        replace_waiting_job = (
            keep_queue_place
            and first_ok_job is not None
            and self.pending_jobs_df.at[first_ok_job, "status"] == Status.WAITING.value
            # the priority column is an ordered categorical (LOW < NORMAL < HIGH)
            and (self.pending_jobs_df["priority"] <= priority.value).at[first_ok_job]
        )
        if first_ok_job is not None and not replace_waiting_job:
            # remove the first ok job for the list, and keep the others to delete them later
            self.pending_jobs_df.drop(first_ok_job, inplace=True)
        else:
            # no pending job for the current processing step
            difficulty = next_processing_step.difficulty
            if self.num_bytes is not None and self.num_bytes >= self.processing_graph.min_bytes_for_bonus_difficulty:
                difficulty += next_processing_step.bonus_difficulty_if_dataset_is_big
            difficulty = max(
                difficulty, self.min_difficulties.get((next_processing_step.cache_kind, config, split), 0)
            )
            difficulty = min(DEFAULT_DIFFICULTY_MAX, difficulty)
            self.job_infos_to_create[job_key] = {
                "job_id": "not used",  # TODO: remove this field
                "type": next_processing_step.job_type,
                "params": {
                    "dataset": self.dataset,
                    "config": config,
                    "split": split,
                    "revision": self.revision,
                },
                "priority": priority,
                "difficulty": difficulty,
                "started_at": None,
                "first_job_created_at": self.job_info.get("first_job_created_at"),
            }
            if keep_queue_place:
                self.job_infos_to_create[job_key]["created_at"] = self.job_info.get("created_at")


@dataclass
class DatasetBackfillPlan(Plan):
    """
    Plan to backfill a dataset for a given revision.

    The plan is composed of tasks to delete and create jobs.

    Args:
        dataset: dataset name
        revision: revision to backfill
        priority: priority of the jobs to create
        only_first_processing_steps: if True, only the first processing steps are backfilled
        processing_graph: processing graph
    """

    dataset: str
    revision: str
    priority: Priority = Priority.LOW
    only_first_processing_steps: bool = False
    processing_graph: ProcessingGraph = field(default_factory=lambda: processing_graph)

    pending_jobs_df: pd.DataFrame = field(init=False)
    cache_entries_df: pd.DataFrame = field(init=False)
    dataset_state: DatasetState = field(init=False)
    cache_status: CacheStatus = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        with StepProfiler(
            method="DatasetBackfillPlan.__post_init__",
            step="all",
        ):
            with StepProfiler(
                method="DatasetBackfillPlan.__post_init__",
                step="get_pending_jobs_df",
            ):
                job_types = (
                    [
                        processing_step.job_type
                        for processing_step in self.processing_graph.get_first_processing_steps()
                    ]
                    if self.only_first_processing_steps
                    else None
                )
                self.pending_jobs_df = Queue().get_pending_jobs_df(
                    dataset=self.dataset,
                    job_types=job_types,
                )
            with StepProfiler(
                method="DatasetBackfillPlan.__post_init__",
                step="get_cache_entries_df",
            ):
                cache_kinds = (
                    [
                        processing_step.cache_kind
                        for processing_step in self.processing_graph.get_first_processing_steps()
                    ]
                    if self.only_first_processing_steps
                    else None
                )
                self.cache_entries_df = get_cache_entries_df(
                    dataset=self.dataset,
                    cache_kinds=cache_kinds,
                )

            with StepProfiler(
                method="DatasetBackfillPlan.__post_init__",
                step="get_dataset_state",
            ):
                self.dataset_state = (
                    FirstStepsDatasetState(
                        dataset=self.dataset,
                        processing_graph=self.processing_graph,
                        revision=self.revision,
                        pending_jobs_df=self.pending_jobs_df,
                        cache_entries_df=self.cache_entries_df,
                    )
                    if self.only_first_processing_steps
                    else DatasetState(
                        dataset=self.dataset,
                        processing_graph=self.processing_graph,
                        revision=self.revision,
                        pending_jobs_df=self.pending_jobs_df,
                        cache_entries_df=self.cache_entries_df,
                    )
                )
            with StepProfiler(
                method="DatasetBackfillPlan.__post_init__",
                step="_get_cache_status",
            ):
                self.cache_status = self._get_cache_status()
            with StepProfiler(
                method="DatasetBackfillPlan.__post_init__",
                step="_create_plan",
            ):
                self._create_plan()

    def _get_artifact_states_for_step(
        self,
        processing_step: ProcessingStep,
        config: Optional[str] = None,
        split: Optional[str] = None,
    ) -> list[ArtifactState]:
        """Get the artifact states for a step.

        Args:
            processing_step (`ProcessingStep`): the processing step
            config (`str`, *optional*): if not None, and step input type is config or split, only return the artifact
              states for this config
            split (`str`, *optional*): if not None, and step input type is split, only return the artifact states for
              this split (config must be specified)

        Returns:
            `list[ArtifactState]`: the artifact states for the step
        """
        if processing_step.input_type == "dataset":
            artifact_states = [self.dataset_state.artifact_state_by_step[processing_step.name]]
        elif processing_step.input_type == "config":
            if config is None:
                artifact_states = [
                    config_state.artifact_state_by_step[processing_step.name]
                    for config_state in self.dataset_state.config_states
                ]
            else:
                artifact_states = [
                    config_state.artifact_state_by_step[processing_step.name]
                    for config_state in self.dataset_state.config_states
                    if config_state.config == config
                ]
        elif processing_step.input_type == "split":
            if config is None:
                artifact_states = [
                    split_state.artifact_state_by_step[processing_step.name]
                    for config_state in self.dataset_state.config_states
                    for split_state in config_state.split_states
                ]
            elif split is None:
                artifact_states = [
                    split_state.artifact_state_by_step[processing_step.name]
                    for config_state in self.dataset_state.config_states
                    if config_state.config == config
                    for split_state in config_state.split_states
                ]
            else:
                artifact_states = [
                    split_state.artifact_state_by_step[processing_step.name]
                    for config_state in self.dataset_state.config_states
                    if config_state.config == config
                    for split_state in config_state.split_states
                    if split_state.split == split
                ]
        else:
            raise ValueError(f"Invalid input type: {processing_step.input_type}")
        artifact_states_ids = {artifact_state.id for artifact_state in artifact_states}
        if len(artifact_states_ids) != len(artifact_states):
            raise ValueError(f"Duplicate artifact states for processing_step {processing_step}")
        return artifact_states

    def _get_parent_artifact_states(self, artifact_state: ArtifactState) -> Iterator[ArtifactState]:
        for parent_step in self.processing_graph.get_parents(artifact_state.processing_step.name):
            yield from self._get_artifact_states_for_step(
                processing_step=parent_step,
                config=artifact_state.config,
                split=artifact_state.split,
            )

    def _has_parent_to_compute(self, artifact_state: ArtifactState) -> bool:
        # A parent still has a job after this plan if it is computed by this plan, or if its job is started (the plan
        # only deletes waiting jobs). That job creates the jobs of its children when it finishes (see AfterJobPlan).
        return any(
            parent_artifact_state.id not in self.cache_status.up_to_date or parent_artifact_state.job_state.is_started
            for parent_artifact_state in self._get_parent_artifact_states(artifact_state)
        )

    def _get_cache_status(self) -> CacheStatus:
        cache_status = CacheStatus()

        processing_steps = (
            self.processing_graph.get_first_processing_steps()
            if self.only_first_processing_steps
            else self.processing_graph.get_topologically_ordered_processing_steps()
        )
        for processing_step in processing_steps:
            # Every step can have one or multiple artifacts, for example config-level steps have one artifact per
            # config
            artifact_states = self._get_artifact_states_for_step(processing_step)
            for artifact_state in artifact_states:
                # any of the parents is more recent?
                if any(
                    artifact_state.cache_state.is_older_than(parent_artifact_state.cache_state)
                    for parent_artifact_state in self._get_parent_artifact_states(artifact_state)
                ):
                    cache_status.cache_is_outdated_by_parent[artifact_state.id] = artifact_state
                    continue

                # is empty?
                if artifact_state.cache_state.is_empty():
                    cache_status.cache_is_empty[artifact_state.id] = artifact_state
                    continue

                # is an error that can be retried?
                if artifact_state.cache_state.is_error_to_retry():
                    cache_status.cache_is_error_to_retry[artifact_state.id] = artifact_state
                    continue

                # was created with an obsolete version of the job runner?
                if artifact_state.cache_state.is_job_runner_obsolete():
                    cache_status.cache_is_job_runner_obsolete[artifact_state.id] = artifact_state
                    continue

                # has a different git revision from the dataset current revision?
                if artifact_state.cache_state.is_git_revision_different_from(self.revision):
                    cache_status.cache_has_different_git_revision[artifact_state.id] = artifact_state
                    continue

                # ok
                cache_status.up_to_date[artifact_state.id] = artifact_state

        return cache_status

    def get_queue_status(self) -> QueueStatus:
        processing_steps = (
            self.processing_graph.get_first_processing_steps()
            if self.only_first_processing_steps
            else self.processing_graph.get_topologically_ordered_processing_steps()
        )
        return QueueStatus(
            in_process={
                artifact_state.id
                for processing_step in processing_steps
                for artifact_state in self._get_artifact_states_for_step(processing_step)
                if artifact_state.job_state.is_in_process
            }
        )

    def _create_plan(self) -> None:
        pending_jobs_to_delete_df = self.pending_jobs_df.copy()
        job_infos_to_create: list[JobInfo] = []
        artifact_states = (
            list(self.cache_status.cache_is_empty.values())
            + list(self.cache_status.cache_is_error_to_retry.values())
            + list(self.cache_status.cache_is_outdated_by_parent.values())
            + list(self.cache_status.cache_is_job_runner_obsolete.values())
            + list(self.cache_status.cache_has_different_git_revision.values())
        )

        @lru_cache
        def is_big(config: str) -> bool:
            num_bytes = get_num_bytes_from_config_infos(dataset=self.dataset, config=config)
            if num_bytes is None:
                return False
            else:
                return num_bytes > self.processing_graph.min_bytes_for_bonus_difficulty

        for artifact_state in artifact_states:
            valid_pending_jobs_df = artifact_state.job_state.valid_pending_jobs_df
            if not valid_pending_jobs_df.empty:
                pending_jobs_to_delete_df.drop(valid_pending_jobs_df.index, inplace=True)
            elif not self._has_parent_to_compute(artifact_state):
                difficulty = artifact_state.processing_step.difficulty
                if isinstance(artifact_state.config, str) and is_big(config=artifact_state.config):
                    difficulty += artifact_state.processing_step.bonus_difficulty_if_dataset_is_big
                if artifact_state.cache_state.cache_entry_metadata is not None:
                    failed_runs = artifact_state.cache_state.cache_entry_metadata["failed_runs"]
                else:
                    failed_runs = 0
                # increase difficulty according to number of failed runs, without leaving the worker size: a job
                # killed for memory goes to the next worker size with the min_difficulty below
                difficulty = min(
                    WorkerSizeJobsCountDocument.get_worker_size_max_difficulty(difficulty),
                    difficulty + failed_runs * DIFFICULTY_BONUS_BY_FAILED_RUNS,
                )
                if artifact_state.cache_state.cache_entry_metadata is not None:
                    difficulty = max(
                        difficulty, artifact_state.cache_state.cache_entry_metadata["min_difficulty"] or 0
                    )
                job_infos_to_create.append(
                    {
                        "job_id": "not used",
                        "type": artifact_state.processing_step.job_type,
                        "params": {
                            "dataset": self.dataset,
                            "revision": self.revision,
                            "config": artifact_state.config,
                            "split": artifact_state.split,
                        },
                        "priority": self.priority,
                        "difficulty": difficulty,
                        "started_at": None,
                    }
                )
        # Better keep this order: delete, then create
        # Note that all the waiting jobs for other revisions will be deleted
        # The started jobs are ignored, for now.
        if not pending_jobs_to_delete_df.empty:
            self.add_task(DeleteWaitingJobsTask(jobs_df=pending_jobs_to_delete_df))
        if job_infos_to_create:
            self.add_task(CreateJobsTask(job_infos=job_infos_to_create))


class SmartUpdateImpossibleBecauseCacheIsEmpty(Exception):
    pass


class SmartUpdateImpossibleBecauseOfUpdatedFiles(Exception):
    pass


class SmartUpdateImpossibleBecauseOfUpdatedYAMLField(Exception):
    pass


class SmartUpdateImpossibleBecauseCachedRevisionIsNotParentOfNewRevision(Exception):
    pass


class SmartUpdateImpossibleBecauseCacheHasMultipleRevisions(Exception):
    pass


class SmartUpdateImpossibleBecauseDiffIsTooBig(Exception):
    pass


SMART_UPDATE_FILES = {"README.md", ".gitattributes", ".gitignore"}  # TODO: maybe support .huggingface.yaml later
# Commits that change big text files stored in git have diffs of several GBs. The diff lines that matter are short,
# so reading more than this means the commit changes big files.
MAX_DIFF_BYTES = 10 * 1024 * 1024


def _get_impacted_file(line: bytes) -> Optional[str]:
    if line.startswith(b"--- a/") or line.startswith(b"+++ b/"):
        return line.decode("utf-8").split("/", 1)[1]
    if line.startswith(b"rename from ") or line.startswith(b"rename to "):
        return line.decode("utf-8").split(" ", 2)[2]
    return None


def _iter_diff_lines(diff_chunks: Iterable[bytes]) -> Iterator[bytes]:
    num_bytes = 0
    pending = bytearray()
    for chunk in diff_chunks:
        num_bytes += len(chunk)
        if num_bytes > MAX_DIFF_BYTES:
            raise SmartUpdateImpossibleBecauseDiffIsTooBig(f"The diff is bigger than {MAX_DIFF_BYTES} bytes")
        *lines, last = chunk.split(b"\n")
        if lines:
            lines[0] = bytes(pending + lines[0])
            pending.clear()
            yield from lines
        pending += last
    yield bytes(pending)


def get_impacted_files_from_diff(diff_chunks: Iterable[bytes]) -> set[str]:
    """
    Get the files impacted by a commit, reading its diff chunk by chunk.

    It stops reading at the first file that is not in SMART_UPDATE_FILES, since the smart update is impossible anyway.

    Args:
        diff_chunks (`Iterable[bytes]`): the chunks of the diff of the commit

    Raises:
        [~`libcommon.orchestrator.SmartUpdateImpossibleBecauseDiffIsTooBig`]:
          if the diff is bigger than MAX_DIFF_BYTES and only changes files of SMART_UPDATE_FILES before that

    Returns:
        `set[str]`: the impacted files
    """
    impacted_files: set[str] = set()
    unparsed_header: Optional[bytes] = None
    for line in _iter_diff_lines(diff_chunks):
        if line.startswith(b"diff --git "):
            if unparsed_header is not None:
                break
            unparsed_header = line
        elif (impacted_file := _get_impacted_file(line)) is not None:
            unparsed_header = None
            impacted_files.add(impacted_file)
            if impacted_file not in SMART_UPDATE_FILES:
                break
    if unparsed_header is not None:
        # the diff of a binary file, of a file with a quoted (non-ASCII) name or of a mode change has no line that
        # gives the name of the file: the header stands for it, and it is not in SMART_UPDATE_FILES
        impacted_files.add(unparsed_header.decode("utf-8", errors="replace"))
    return impacted_files


@dataclass
class SmartDatasetUpdatePlan(Plan):
    dataset: str
    revision: str
    hf_endpoint: str
    old_revision: str
    processing_graph: ProcessingGraph = field(default_factory=lambda: processing_graph)
    storage_clients: Optional[list[StorageClient]] = None
    hf_token: Optional[str] = None

    cached_revision: str = field(init=False)
    files_impacted_by_commit: set[str] = field(init=False)
    updated_yaml_fields_in_dataset_card: list[str] = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        cache_kinds = [
            processing_step.cache_kind for processing_step in self.processing_graph.get_first_processing_steps()
        ]
        # Try to be robust to a burst of webhooks or out-of-order webhooks
        # by waiting up to 2 seconds for a coherent state
        for retry in range(3):
            cache_entries_df = get_cache_entries_df(
                dataset=self.dataset,
                cache_kinds=cache_kinds,
            )
            if len(cache_entries_df) == 0:
                raise SmartUpdateImpossibleBecauseCacheIsEmpty(f"Failed to smart update to {self.revision[:7]}")
            cached_git_revisions = cache_entries_df["dataset_git_revision"].unique()
            if len(cached_git_revisions) > 1:
                raise SmartUpdateImpossibleBecauseCacheHasMultipleRevisions(
                    f"Expected only 1 revision in the cache but got {len(cached_git_revisions)}: "
                    + ", ".join(cached_git_revisions)
                )
            self.cached_revision = cache_entries_df.sort_values("updated_at").iloc[-1]["dataset_git_revision"]
            if self.cached_revision == self.revision:
                return
            elif self.cached_revision == self.old_revision:
                break
            logging.warning(
                f"[{retry + 1}/3] Retrying smart update of {self.dataset} in 1s (received {str(self.old_revision)[:7]}->{self.revision[:7]} but cache is {self.cached_revision[:7]})"
            )
            time.sleep(1)
        else:
            logging.warning(
                f"Failed to smart update {self.dataset} to {self.revision[:7]} because the cached revision {self.cached_revision[:7]} is not its parent"
            )
            raise SmartUpdateImpossibleBecauseCachedRevisionIsNotParentOfNewRevision(
                f"Failed to smart update {self.dataset} to {self.revision[:7]} because the cached revision {self.cached_revision[:7]} is not its parent"
            )
        self.files_impacted_by_commit = self.get_impacted_files()
        if self.files_impacted_by_commit - SMART_UPDATE_FILES:
            raise SmartUpdateImpossibleBecauseOfUpdatedFiles(", ".join(self.files_impacted_by_commit)[:1000])
        self.updated_yaml_fields_in_dataset_card = self.get_updated_yaml_fields_in_dataset_card()

        for yaml_field in YAML_FIELDS_TO_CHECK:
            if yaml_field in self.updated_yaml_fields_in_dataset_card:
                raise SmartUpdateImpossibleBecauseOfUpdatedYAMLField(yaml_field)

        # We update the cache entries and the storage (assets + cached assets)
        # We don't update the jobs because they might be creating artifacts that won't be updated by this code,
        # so we let them finish and restart later.
        self.add_task(
            UpdateRevisionOfDatasetCacheEntriesTask(
                dataset=self.dataset,
                old_revision=self.old_revision,
                new_revision=self.revision,
            )
        )
        if self.storage_clients:
            for storage_client in self.storage_clients:
                self.add_task(
                    UpdateRevisionOfDatasetStorageTask(
                        dataset=self.dataset,
                        old_revision=self.old_revision,
                        new_revision=self.revision,
                        storage_client=storage_client,
                    )
                )

    def get_diff_chunks(self) -> Generator[bytes, None, None]:
        headers = build_hf_headers(token=self.hf_token, library_name="dataset-viewer")
        with get_session().stream(
            "GET",
            self.hf_endpoint + f"/api/datasets/{self.dataset}/compare/{self.old_revision}..{self.revision}",
            timeout=10,
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            yield from resp.iter_bytes()

    def get_impacted_files(self) -> set[str]:
        with closing(self.get_diff_chunks()) as diff_chunks:
            try:
                return get_impacted_files_from_diff(diff_chunks)
            except SmartUpdateImpossibleBecauseDiffIsTooBig:
                logging.warning(
                    f"The diff of {self.dataset} at {self.revision[:7]} is bigger than {MAX_DIFF_BYTES} bytes:"
                    " the smart update is not possible"
                )
                raise

    def get_updated_yaml_fields_in_dataset_card(self) -> list[str]:
        if "README.md" not in self.files_impacted_by_commit:
            return []
        fs = HfFileSystem(endpoint=self.hf_endpoint, token=self.hf_token, skip_instance_cache=True)
        try:
            with fs.open(
                f"datasets/{self.dataset}/README.md",
                revision=self.revision,
                mode="r",
                newline="",
                encoding="utf-8",
            ) as f:
                dataset_card_data_dict = DatasetCard(f.read()).data.to_dict()
        except FileNotFoundError:  # catch file not found but raise on parsing error
            dataset_card_data_dict = {}
        try:
            with fs.open(
                f"datasets/{self.dataset}/README.md",
                revision=self.old_revision,
                mode="r",
                newline="",
                encoding="utf-8",
            ) as f:
                old_dataset_card_data_dict = DatasetCard(f.read()).data.to_dict()
        except FileNotFoundError:  # catch file not found but raise on parsing error
            old_dataset_card_data_dict = {}
        return [
            yaml_field
            for yaml_field in set(dataset_card_data_dict) | set(old_dataset_card_data_dict)
            if dataset_card_data_dict.get(yaml_field) != old_dataset_card_data_dict.get(yaml_field)
        ]


@dataclass
class DatasetRemovalPlan(Plan):
    """
    Plan to remove a dataset.

    The plan is composed of tasks to delete jobs and cache entries.

    Args:
        dataset: dataset name
        storage_clients (`list[StorageClient]`, *optional*): The storage clients.
    """

    dataset: str
    storage_clients: Optional[list[StorageClient]]
    committer_hf_token: Optional[str]

    def __post_init__(self) -> None:
        super().__post_init__()
        self.add_task(DeleteDatasetWaitingJobsTask(dataset=self.dataset))
        self.add_task(DeleteDatasetCacheEntriesTask(dataset=self.dataset))
        if self.storage_clients:
            for storage_client in self.storage_clients:
                self.add_task(DeleteDatasetStorageTask(dataset=self.dataset, storage_client=storage_client))
        if self.committer_hf_token:
            self.add_task(
                DeleteDatasetParquetRefBranchTask(dataset=self.dataset, committer_hf_token=self.committer_hf_token)
            )
            self.add_task(
                DeleteDatasetDuckdbRefBranchTask(dataset=self.dataset, committer_hf_token=self.committer_hf_token)
            )


def remove_dataset(
    dataset: str,
    storage_clients: Optional[list[StorageClient]] = None,
    committer_hf_token: Optional[str] = None,
) -> TasksStatistics:
    """
    Remove the dataset from the dataset viewer

    Args:
        dataset (`str`): The name of the dataset.
        storage_clients (`list[StorageClient]`, *optional*): The storage clients.
        committer_hf_token (`str`, *optional*): HF token to empty the ref branches (parquet/duckdb)

    Returns:
        `TasksStatistics`: The statistics of the deletion.
    """
    plan = DatasetRemovalPlan(
        dataset=dataset,
        storage_clients=storage_clients,
        committer_hf_token=committer_hf_token,
    )
    return plan.run()
    # assets and cached_assets are deleted by the storage clients
    # parquet and duckdb indexes are deleted using committer_hf_token if present
    # TODO: delete the other files: metadata parquet
    # note that it's not as important as the assets, because generally, we want to delete a dataset
    # form the dataset viewer because the repository does not exist anymore on the Hub, so: the other files
    # don't exist anymore either (they were in refs/convert/parquet or refs/convert/duckdb or in metadata dir).
    # Only exception I see is when we stop supporting a dataset (blocked, disabled viewer, private dataset
    # and the user is not pro anymore, etc.)


def set_revision(
    dataset: str,
    revision: str,
    priority: Priority,
    processing_graph: ProcessingGraph = processing_graph,
) -> TasksStatistics:
    """
    Set the current revision of the dataset.

    If the revision is already set to the same value, this is a no-op. Else: one job is created for every first
        step.

    Args:
        dataset (`str`): The name of the dataset.
        revision (`str`): The new revision of the dataset.
        priority (`Priority`): The priority of the jobs to create.
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.

    Returns:
        `TasksStatistics`: The statistics of the set_revision.
    """
    logging.info(f"Analyzing {dataset}")
    plan = DatasetBackfillPlan(
        dataset=dataset,
        revision=revision,
        priority=priority,
        processing_graph=processing_graph,
        only_first_processing_steps=True,
    )
    logging.info(f"Applying set_revision plan on {dataset}: plan={plan.as_response()}")
    return plan.run()


def smart_set_revision(
    dataset: str,
    revision: str,
    hf_endpoint: str,
    old_revision: str,
    processing_graph: ProcessingGraph = processing_graph,
    storage_clients: Optional[list[StorageClient]] = None,
    hf_token: Optional[str] = None,
) -> TasksStatistics:
    """
    Set the current revision of the dataset in a smarter way.

    If the revision is already set to the same value, this is a no-op.
    Else, if only .gitignore, .gitattributes, or a non-significant (for the
      dataset viewer) part of README.md has been modified in the last
      commit, update the cache entries and assets to the last revision
      without recomputing.
    Else: raise.

    Args:
        dataset (`str`): The name of the dataset.
        revision (`str`): The new revision of the dataset.
        hf_endpoint (`str`): the Hub endpoint
        old_revision (`str`): The commit sha of the previous revision
            For example the "oldSha" in `UpdatedRefDict` from the webhook payload.
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.
        storage_clients (`list[StorageClient]`, *optional*): the list of storage clients
        hf_token (`str`, *optional*): the Hugging Face token

    Returns:
        `TasksStatistics`: The statistics of the set_revision.
    """
    logging.info(f"Analyzing {dataset} in a smart way")
    plan = SmartDatasetUpdatePlan(
        dataset=dataset,
        revision=revision,
        old_revision=old_revision,
        processing_graph=processing_graph,
        storage_clients=storage_clients,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
    )
    logging.info(f"Applying smart_set_revision plan on {dataset}: plan={plan.as_response()}")
    return plan.run()


def backfill(
    dataset: str,
    revision: str,
    priority: Priority,
    processing_graph: ProcessingGraph = processing_graph,
) -> TasksStatistics:
    """
    Analyses the dataset and backfills it with all missing bits, if requires.

    Args:
        dataset (`str`): The name of the dataset.
        revision (`str`): The new revision of the dataset.
        priority (`Priority`): The priority of the jobs to create.
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.

    Returns:
        `TasksStatistics`: The statistics of the backfill.
    """
    logging.info(f"Analyzing {dataset}")
    plan = DatasetBackfillPlan(
        dataset=dataset,
        revision=revision,
        priority=priority,
        processing_graph=processing_graph,
        only_first_processing_steps=False,
    )
    logging.info(f"Applying backfill plan on {dataset}: plan={plan.as_response()}")
    return plan.run()


def get_failed_runs(job_info: JobInfo) -> int:
    try:
        processing_step = processing_graph.get_processing_step_by_job_type(job_info["type"])
    except ProcessingStepDoesNotExist as e:
        raise ValueError(f"Processing step for job type {job_info['type']} does not exist") from e

    params = job_info["params"]
    try:
        previous_response = get_response_metadata(
            kind=processing_step.cache_kind,
            dataset=params["dataset"],
            config=params["config"],
            split=params["split"],
        )
        return (
            previous_response["failed_runs"] if previous_response["dataset_git_revision"] == params["revision"] else 0
        )
    except CachedArtifactNotFoundError:
        return 0


def save_job_result(job_result: JobResult, failed_runs: int) -> Optional[datetime]:
    """Returns the first_job_created_at kept on the cache entry, that finish_job must give to the children of the job."""
    if not job_result["output"]:
        logging.debug("the job raised an exception, don't update the cache")
        return job_result["job_info"].get("first_job_created_at")
    job_info = job_result["job_info"]
    # update the cache
    output = job_result["output"]
    params = job_info["params"]
    try:
        processing_step = processing_graph.get_processing_step_by_job_type(job_info["type"])
    except ProcessingStepDoesNotExist as e:
        raise ValueError(f"Processing step for job type {job_info['type']} does not exist") from e

    if output["http_status"] != HTTPStatus.OK:
        failed_runs += 1
    # a job killed for memory is killed again on the next revisions: their jobs go to the next bigger worker. A job
    # that copies the memory error of a parent (CachedArtifactError) was not killed.
    min_difficulty = (
        WorkerSizeJobsCountDocument.get_next_worker_size_difficulty(job_info["difficulty"])
        if output["error_code"] == EXCEEDED_MAXIMUM_MEMORY_ERROR_CODE
        and "copied_from_artifact" not in (output["details"] or {})
        else None
    )

    with StepProfiler("orchestrator.save_job_result", "upsert_response"):
        first_job_created_at, is_first_success = upsert_response_params(
            # inputs
            kind=processing_step.cache_kind,
            job_params=params,
            job_runner_version=job_result["job_runner_version"],
            # output
            content=output["content"],
            http_status=output["http_status"],
            error_code=output["error_code"],
            details=output["details"],
            progress=output["progress"],
            failed_runs=failed_runs,
            min_difficulty=min_difficulty,
            duration=job_result["duration"],
            # created_at can be inherited (PREVIEW_PATH): the job id has the real queue time
            job_created_at=ObjectId(job_info["job_id"][:24]).generation_time  # type: ignore[attr-defined]
            if ObjectId.is_valid(job_info["job_id"][:24])
            else job_info.get("created_at"),
            job_started_at=job_info["started_at"],
            first_job_created_at=job_info.get("first_job_created_at"),
        )
    logging.debug("the job output has been written to the cache.")
    if (
        processing_step.cache_kind == SPLIT_HAS_PREVIEW_KIND
        # a recompute of a split that succeeded before (eg. before the claims existed) is not the first preview
        and is_first_success
        and first_job_created_at is not None
        and claim_first_preview(
            kind=DATASET_CONFIG_NAMES_KIND,
            dataset=params["dataset"],
            revision=params["revision"],
            first_job_created_at=first_job_created_at,
        )
    ):
        TIME_TO_FIRST_PREVIEW.observe(get_duration(first_job_created_at))
    return first_job_created_at


def finish_job(
    job_info: JobInfo,
    shortcut_jobs_by_key: dict[str, CachedJob],
    processing_graph: ProcessingGraph = processing_graph,
) -> TasksStatistics:
    """
    Finish a job.

    It will finish the job, store the result in the cache, and trigger the next steps.

    Args:
        job_result (`JobResult`): The result of the job.
        shortcuts_jobs (`dict[str, CachedJob]`): The list of shortcut job results obtained running job_info
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.
        failed_runs (`int`): The number of times this job has failed previously.

    Raises:
        [`ValueError`]: If the job is not found, or if the processing step is not found.

    Returns:
        `TasksStatistics`: The statistics of the finish_job.
    """
    # check if the job is still in started status
    with StepProfiler("orchestrator.finish_job", "is_job_started"):
        job_priority = Queue().get_started_job_priority(job_id=job_info["job_id"])
    if job_priority is None:
        logging.debug("the job was deleted, don't update the cache")
        return TasksStatistics()
    job_info["priority"] = job_priority
    # ^ change the priority of children jobs if the priority was updated during the job
    # trigger the next steps before removing the job from the queue: in between, the API would find the cache entry
    # of the job and no pending job for the next steps, and answer that their responses don't exist
    plan = AfterJobPlan(
        job_info=job_info,
        shortcut_jobs_by_key=shortcut_jobs_by_key.copy(),
        processing_graph=processing_graph,
    )
    with StepProfiler("orchestrator.finish_job", "after_job_plan_run"):
        statistics = plan.run()
    # finish the job
    with StepProfiler("orchestrator.finish_job", "finish_job"):
        Queue().finish_job(job_id=job_info["job_id"])
    logging.debug("jobs have been created for the next steps, and the job has been finished.")
    return statistics


def _get_steps_leading_to(processing_step_name: str, processing_graph: ProcessingGraph) -> list[ProcessingStep]:
    return [
        *processing_graph.get_ancestors(processing_step_name),
        processing_graph.get_processing_step(processing_step_name),
    ]


def has_pending_ancestor_jobs(
    dataset: str,
    processing_step_name: str,
    processing_graph: ProcessingGraph = processing_graph,
) -> bool:
    """
    Check if the processing steps, or one of their ancestors, have a pending job, ie. if artifacts could exist
        in the cache in the future. This method is used when a cache entry is missing in the API,
        to return a:
        - 404 error, saying that the artifact does not exist,
        - or a 500 error, saying that the artifact could be available soon (retry).

    It is implemented by checking if a job exists for the artifacts or one of their ancestors.

    Note that, if dataset-config-names' job is pending, we cannot know if the config is valid or not, so we
        consider that the artifact could exist.

    Args:
        dataset (`str`): The name of the dataset.
        processing_step_name (`str`): The processing step name (artifact) to check.
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.

    Raises:
        [`ProcessingStepDoesNotExist`]: If any of the processing step does not exist.

    Returns:
        `bool`: True if any of the artifact could exist, False otherwise.
    """
    job_types = [step.job_type for step in _get_steps_leading_to(processing_step_name, processing_graph)]
    logging.debug(f"looking at ancestor jobs of {processing_step_name}: {job_types}")
    # check if a pending job exists for the artifact or one of its ancestors
    # note that we cannot know if the ancestor is really for the artifact (ie: ancestor is for config1,
    # while we look for config2,split1). Looking in this detail would be too complex, this approximation
    # is good enough.
    return Queue().has_pending_jobs(dataset=dataset, job_types=job_types)


def promote_preview_jobs(dataset: str) -> int:
    """
    Set the HIGH priority on the waiting and started jobs of the preview path (PREVIEW_JOB_TYPES) of the dataset, so
        that someone who asks for the dataset viewer gets the preview soon. The children of a HIGH job on the preview
        path are created HIGH, so the rest of the preview path follows (see AfterJobPlan).

    Args:
        dataset (`str`): The name of the dataset.

    Returns:
        `int`: The number of promoted jobs.
    """
    return Queue().promote_jobs(dataset=dataset, job_types=PREVIEW_JOB_TYPES)


def promote_config_jobs(
    dataset: str,
    config: str,
    split: Optional[str],
    processing_step_name: str,
    processing_graph: ProcessingGraph = processing_graph,
) -> int:
    """
    Set the NORMAL priority on the LOW waiting and started jobs of a config (and of a split, if any) that lead to a
        processing step, so that someone who asks for a config that is not the first one of the dataset gets it. Only
        the first configs of a dataset, and the first splits of a config, get the priority of their parent (see
        AfterJobPlan).

    Args:
        dataset (`str`): The name of the dataset.
        config (`str`): The name of the config.
        split (`str`, *optional*): The name of the split, if the asked step is at the split level.
        processing_step_name (`str`): The processing step name (artifact) that was asked for.
        processing_graph (`ProcessingGraph`, *optional*): The processing graph.

    Returns:
        `int`: The number of promoted jobs.
    """
    job_types = [
        step.job_type
        for step in _get_steps_leading_to(processing_step_name, processing_graph)
        if step.input_type != "dataset"
    ]
    return Queue().promote_jobs(
        dataset=dataset, job_types=job_types, config=config, split=split, priority=Priority.NORMAL
    )


def get_revision(dataset: str) -> Optional[str]:
    cache_kinds = [processing_step.cache_kind for processing_step in processing_graph.get_first_processing_steps()]
    cache_entries = get_cache_entries_df(
        dataset=dataset,
        cache_kinds=cache_kinds,
    ).to_dict(orient="list")
    if cache_entries.get("dataset_git_revision") and isinstance(
        revision := cache_entries["dataset_git_revision"][0], str
    ):
        return revision
    job_types = [processing_step.job_type for processing_step in processing_graph.get_first_processing_steps()]
    pending_jobs = (
        Queue()
        .get_pending_jobs_df(
            dataset=dataset,
            job_types=job_types,
        )
        .to_dict(orient="list")
    )
    if pending_jobs.get("revision") and isinstance(revision := pending_jobs["revision"][0], str):
        return revision
    return None


def get_shortcut_job_key(job: CachedJob) -> str:
    return f"{job['kind']}({job['dataset']}, {job['config']}, {job['split']})"
