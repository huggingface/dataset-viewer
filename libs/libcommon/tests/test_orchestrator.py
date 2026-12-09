# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

from collections.abc import Mapping
from datetime import datetime, timedelta
from http import HTTPStatus
from typing import Any, Optional, Union
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from bson import ObjectId
from huggingface_hub.errors import HfHubHTTPError
from prometheus_client import REGISTRY

from libcommon.constants import (
    DATASET_CONFIG_NAMES_KIND,
    MIN_MAIN_SIZE_FOR_LOW_FAN_OUT,
    NUM_FAN_OUT_CHILDREN_WITH_PRIORITY,
    PARQUET_REVISION,
    SPLIT_HAS_PREVIEW_KIND,
)
from libcommon.dtos import JobInfo, JobOutput, JobResult, Priority, Status
from libcommon.orchestrator import (
    AfterJobPlan,
    DeleteDatasetDuckdbRefBranchTask,
    DeleteDatasetParquetRefBranchTask,
    finish_job,
    get_failed_runs,
    has_pending_ancestor_jobs,
    order_split_names,
    remove_dataset,
    save_job_result,
    set_revision,
)
from libcommon.processing_graph import Artifact, ProcessingGraph
from libcommon.queue.jobs import JobDocument, Queue
from libcommon.queue.lock import lock
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import (
    CachedResponseDocument,
    get_response_metadata,
    has_some_cache,
    upsert_response,
    upsert_response_params,
)
from libcommon.utils import get_datetime

from .utils import (
    ARTIFACT_CA_1,
    ARTIFACT_CA_2,
    ARTIFACT_DA,
    ARTIFACT_DB,
    ARTIFACT_DC,
    ARTIFACT_DD,
    ARTIFACT_DE,
    ARTIFACT_DG,
    ARTIFACT_DH,
    ARTIFACT_SA_1_1,
    ARTIFACT_SA_1_2,
    CONFIG_NAME_1,
    CONFIG_NAME_2,
    CONFIG_NAMES_CONTENT,
    DATASET_NAME,
    DIFFICULTY,
    JOB_RUNNER_VERSION,
    OTHER_REVISION_NAME,
    PROCESSING_GRAPH_FAN_IN_OUT,
    PROCESSING_GRAPH_GENEALOGY,
    PROCESSING_GRAPH_ONE_STEP,
    PROCESSING_GRAPH_PARALLEL,
    PROCESSING_GRAPH_TWO_STEPS,
    REVISION_NAME,
    SPLIT_NAME_1,
    SPLIT_NAME_2,
    SPLIT_NAMES_CONTENT,
    STEP_CB,
    STEP_DA,
    STEP_DB,
    STEP_DC,
    STEP_DD,
    artifact_id_to_job_info,
)


@pytest.fixture(autouse=True)
def queue_mongo_resource_autouse(queue_mongo_resource: QueueMongoResource) -> QueueMongoResource:
    return queue_mongo_resource


@pytest.fixture(autouse=True)
def cache_mongo_resource_autouse(cache_mongo_resource: CacheMongoResource) -> CacheMongoResource:
    return cache_mongo_resource


@pytest.mark.parametrize(
    "processing_graph,artifacts_to_create",
    [
        (PROCESSING_GRAPH_ONE_STEP, []),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DC]),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_CA_1, ARTIFACT_CA_2]),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_after_job_plan(
    processing_graph: ProcessingGraph,
    artifacts_to_create: list[str],
) -> None:
    job_info = artifact_id_to_job_info(ARTIFACT_DA)
    # put the cache (to be able to get the config names - case PROCESSING_GRAPH_FAN_IN_OUT)
    upsert_response_params(
        # inputs
        kind=STEP_DA,
        job_params=job_info["params"],
        job_runner_version=JOB_RUNNER_VERSION,
        # output
        content=CONFIG_NAMES_CONTENT,
        http_status=HTTPStatus.OK,
        error_code=None,
        details=None,
        progress=1.0,
    )
    after_job_plan = AfterJobPlan(
        processing_graph=processing_graph,
        job_info=job_info,
        shortcut_jobs_by_key={},
    )
    if len(artifacts_to_create):
        assert after_job_plan.as_response() == [f"CreateJobs,{len(artifacts_to_create)}"]
    else:
        assert after_job_plan.as_response() == []

    after_job_plan.run()
    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == len(artifacts_to_create)
    artifact_ids = [
        Artifact.get_id(
            dataset=row["dataset"],
            revision=row["revision"],
            config=row["config"],
            split=row["split"],
            processing_step_name=row["type"],
        )
        for _, row in pending_jobs_df.iterrows()
    ]
    assert set(artifact_ids) == set(artifacts_to_create)


def test_after_job_plan_delete() -> None:
    job_info = artifact_id_to_job_info(ARTIFACT_DA)
    # create two jobs for DG, and none for DH
    # one job should be deleted for DG, and one should be created for DH
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DG)] * 2)

    after_job_plan = AfterJobPlan(
        processing_graph=PROCESSING_GRAPH_PARALLEL,
        job_info=job_info,
        shortcut_jobs_by_key={},
    )
    assert after_job_plan.as_response() == ["CreateJobs,1", "DeleteWaitingJobs,1"]

    after_job_plan.run()
    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == 2
    artifact_ids = [
        Artifact.get_id(
            dataset=row["dataset"],
            revision=row["revision"],
            config=row["config"],
            split=row["split"],
            processing_step_name=row["type"],
        )
        for _, row in pending_jobs_df.iterrows()
    ]
    assert artifact_ids == [ARTIFACT_DG, ARTIFACT_DH]


@pytest.mark.parametrize(
    "processing_graph,artifacts_to_create",
    [
        (PROCESSING_GRAPH_ONE_STEP, []),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DC]),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_CA_1, ARTIFACT_CA_2]),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_finish_job(
    processing_graph: ProcessingGraph,
    artifacts_to_create: list[str],
) -> None:
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type=STEP_DA,
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    job_info = Queue().start_job()
    job_result = JobResult(
        job_info=job_info,
        job_runner_version=JOB_RUNNER_VERSION,
        is_success=True,
        output=JobOutput(
            content=CONFIG_NAMES_CONTENT,
            http_status=HTTPStatus.OK,
            error_code=None,
            details=None,
            progress=1.0,
        ),
        duration=1,
    )

    save_job_result(job_result, failed_runs=0)

    assert CachedResponseDocument.objects(dataset=DATASET_NAME).count() == 1
    cached_response = CachedResponseDocument.objects(dataset=DATASET_NAME).first()
    assert cached_response
    assert cached_response.content == CONFIG_NAMES_CONTENT  # type: ignore
    assert cached_response.http_status == HTTPStatus.OK
    assert cached_response.error_code is None
    assert cached_response.details == {}
    assert cached_response.progress == 1.0
    assert cached_response.job_runner_version == JOB_RUNNER_VERSION
    assert cached_response.dataset_git_revision == REVISION_NAME
    queued_at = ObjectId(job_info["job_id"]).generation_time  # type: ignore[attr-defined]
    assert cached_response.job_created_at == queued_at.replace(tzinfo=None)
    assert cached_response.job_started_at == job_info["started_at"]
    assert cached_response.first_job_created_at == job_info.get("first_job_created_at")
    assert cached_response.job_created_at is not None and cached_response.first_job_created_at is not None

    finish_job(job_info=job_result["job_info"], shortcut_jobs_by_key={}, processing_graph=processing_graph)

    assert JobDocument.objects(dataset=DATASET_NAME).count() == len(artifacts_to_create)

    done_job = JobDocument.objects(dataset=DATASET_NAME, status=Status.STARTED)
    assert done_job.count() == 0

    waiting_jobs = JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING)
    assert waiting_jobs.count() == len(artifacts_to_create)
    assert {job.type for job in waiting_jobs} == {Artifact.parse_id(artifact)[4] for artifact in artifacts_to_create}
    assert all(job.first_job_created_at == cached_response.first_job_created_at for job in waiting_jobs)


def test_finish_job_plans_the_next_jobs_before_the_job_leaves_the_queue() -> None:
    # the API answers that a response does not exist when it finds no pending job that could create it: the next jobs
    # must be in the queue when the finished job leaves it
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type=STEP_DA,
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    job_info = Queue().start_job()
    waiting_jobs_when_the_job_leaves: list[int] = []
    finish_queue_job = Queue.finish_job

    def count_the_waiting_jobs_then_finish(queue: Queue, job_id: str) -> Optional[Priority]:
        waiting_jobs_when_the_job_leaves.append(
            JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING).count()
        )
        return finish_queue_job(queue, job_id=job_id)

    with patch.object(Queue, "finish_job", count_the_waiting_jobs_then_finish):
        finish_job(job_info=job_info, shortcut_jobs_by_key={}, processing_graph=PROCESSING_GRAPH_GENEALOGY)

    assert waiting_jobs_when_the_job_leaves == [1]
    assert JobDocument.objects(dataset=DATASET_NAME, status=Status.STARTED).count() == 0


def test_finish_job_of_a_retried_step_passes_on_the_original_start() -> None:
    original_start = datetime(2026, 1, 1)
    job_info = artifact_id_to_job_info(ARTIFACT_DA)
    # the first run failed, then the backfill plans the retry, which starts a new clock on the job
    upsert_response_params(
        kind=STEP_DA,
        job_params=job_info["params"],
        content={},
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
        first_job_created_at=original_start,
    )
    Queue().create_jobs([job_info])
    job_info = Queue().start_job()
    assert job_info.get("first_job_created_at") == job_info.get("created_at")

    output = JobOutput(
        content=CONFIG_NAMES_CONTENT, http_status=HTTPStatus.OK, error_code=None, details=None, progress=1.0
    )
    job_info["first_job_created_at"] = save_job_result(
        JobResult(
            job_info=job_info, job_runner_version=JOB_RUNNER_VERSION, is_success=True, output=output, duration=1
        ),
        failed_runs=1,
    )
    finish_job(job_info=job_info, shortcut_jobs_by_key={}, processing_graph=PROCESSING_GRAPH_GENEALOGY)

    child_jobs = JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING)
    assert [job.first_job_created_at for job in child_jobs] == [original_start]


def test_finish_job_preview_steps_keep_the_queue_place() -> None:
    # on the real graph, config names triggers split names (a preview step) and the Parquet conversion
    queued_at = datetime(2026, 1, 1)
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type="dataset-config-names",
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    JobDocument.objects(dataset=DATASET_NAME).update(created_at=queued_at)
    job_info = Queue().start_job()
    output = JobOutput(
        content=CONFIG_NAMES_CONTENT, http_status=HTTPStatus.OK, error_code=None, details=None, progress=1.0
    )
    save_job_result(
        JobResult(
            job_info=job_info, job_runner_version=JOB_RUNNER_VERSION, is_success=True, output=output, duration=1
        ),
        failed_runs=0,
    )
    finish_job(job_info=job_info, shortcut_jobs_by_key={})

    child_jobs = JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING)
    split_names_jobs = [job for job in child_jobs if job.type == "config-split-names"]
    parquet_jobs = [job for job in child_jobs if job.type == "config-parquet-and-info"]
    # only the first config keeps the place, which is enough for a preview
    assert [job.created_at == queued_at for job in split_names_jobs] == [True] + [False] * (len(split_names_jobs) - 1)
    assert parquet_jobs and all(job.created_at > queued_at for job in parquet_jobs)


def finish_with_content(job_info: JobInfo, content: Mapping[str, Any]) -> None:
    output = JobOutput(content=content, http_status=HTTPStatus.OK, error_code=None, details=None, progress=1.0)
    save_job_result(
        JobResult(
            job_info=job_info, job_runner_version=JOB_RUNNER_VERSION, is_success=True, output=output, duration=1
        ),
        failed_runs=0,
    )
    finish_job(job_info=job_info, shortcut_jobs_by_key={})


def add_config_names_job(priority: Priority) -> None:
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type="dataset-config-names",
        priority=priority,
        difficulty=DIFFICULTY,
    )


def start_config_split_names_job(priority: Priority) -> JobInfo:
    return Queue().start_job_of_revision(
        job_types=["config-split-names"], dataset=DATASET_NAME, revision=REVISION_NAME, priority=priority
    )


def get_waiting_priorities(job_type: str) -> list[tuple[Optional[str], Optional[str], Priority]]:
    jobs = JobDocument.objects(dataset=DATASET_NAME, type=job_type, status=Status.WAITING).order_by("config", "split")
    return [(job.config, job.split, job.priority) for job in jobs]


@pytest.fixture
def one_fan_out_child_with_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    # the tests below have two configs and two splits: with one child with priority, the second one is LOW
    monkeypatch.setattr("libcommon.orchestrator.NUM_FAN_OUT_CHILDREN_WITH_PRIORITY", 1)


@pytest.mark.parametrize("priority", [Priority.NORMAL, Priority.HIGH])
def test_finish_job_only_the_first_config_rushes_the_preview(
    priority: Priority, one_fan_out_child_with_priority: None
) -> None:
    # on the real graph: the Hub needs one config (the default one, listed first) and one split to show a preview
    add_config_names_job(priority)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)

    assert get_waiting_priorities("config-split-names") == [
        (CONFIG_NAME_1, None, priority),
        (CONFIG_NAME_2, None, Priority.LOW),
    ]
    # outside the preview path, the first config is NORMAL (a HIGH preview job only rushes the preview path), and
    # the other configs are LOW too
    assert get_waiting_priorities("config-parquet-and-info") == [
        (CONFIG_NAME_1, None, Priority.NORMAL),
        (CONFIG_NAME_2, None, Priority.LOW),
    ]

    split_names_job_info = Queue().start_job()
    assert (split_names_job_info["type"], split_names_job_info["params"]["config"]) == (
        "config-split-names",
        CONFIG_NAME_1,
    )
    finish_with_content(split_names_job_info, SPLIT_NAMES_CONTENT)

    assert get_waiting_priorities("config-split-names") == [(CONFIG_NAME_2, None, Priority.LOW)]
    assert get_waiting_priorities("split-first-rows") == [
        (CONFIG_NAME_1, SPLIT_NAME_1, priority),
        (CONFIG_NAME_1, SPLIT_NAME_2, Priority.LOW),
    ]
    assert get_waiting_priorities("dataset-split-names") == [(None, None, priority)]


def test_finish_job_low_config_split_names_keeps_the_fast_dataset_split_names(
    one_fan_out_child_with_priority: None,
) -> None:
    # dataset-split-names reads the split names of all the configs: a LOW config does not replace the waiting job of
    # the first config, which the Hub needs to show the preview
    add_config_names_job(Priority.NORMAL)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)
    finish_with_content(Queue().start_job(), SPLIT_NAMES_CONTENT)
    [fast_job] = JobDocument.objects(dataset=DATASET_NAME, type="dataset-split-names", status=Status.WAITING)
    assert fast_job.priority == Priority.NORMAL

    low_split_names_job_info = start_config_split_names_job(Priority.LOW)
    assert low_split_names_job_info["params"]["config"] == CONFIG_NAME_2
    finish_with_content(
        low_split_names_job_info,
        {"splits": [{"dataset": DATASET_NAME, "config": CONFIG_NAME_2, "split": SPLIT_NAME_1}]},
    )

    assert [job.pk for job in JobDocument.objects(dataset=DATASET_NAME, type="dataset-split-names")] == [fast_job.pk]
    assert get_waiting_priorities("split-first-rows") == [
        (CONFIG_NAME_1, SPLIT_NAME_1, Priority.NORMAL),
        (CONFIG_NAME_1, SPLIT_NAME_2, Priority.LOW),
        (CONFIG_NAME_2, SPLIT_NAME_1, Priority.LOW),
    ]


@pytest.mark.parametrize(
    "split_names,expected",
    [
        (["test", "train"], ["train", "test"]),
        (["test", "validation", "train"], ["train", "validation", "test"]),
        (["train"], ["train"]),
        # the order is kept when a split is not train, validation or test, as the Hub does
        (["test", "train", "extra"], ["test", "train", "extra"]),
        (["b", "a"], ["b", "a"]),
        ([], []),
    ],
)
def test_order_split_names(split_names: list[str], expected: list[str]) -> None:
    assert order_split_names(split_names) == expected


def test_finish_job_the_split_shown_by_the_hub_rushes_the_preview(one_fan_out_child_with_priority: None) -> None:
    # the README lists test before train: the Hub shows train, so train gets the priority
    add_config_names_job(Priority.NORMAL)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)
    finish_with_content(
        start_config_split_names_job(Priority.NORMAL),
        {
            "splits": [
                {"dataset": DATASET_NAME, "config": CONFIG_NAME_1, "split": split} for split in ["test", "train"]
            ]
        },
    )

    assert get_waiting_priorities("split-first-rows") == [
        (CONFIG_NAME_1, "test", Priority.LOW),
        (CONFIG_NAME_1, "train", Priority.NORMAL),
    ]


@pytest.mark.parametrize(
    "main_size,num_children_with_priority",
    [
        # the Hub gives no size just after a push, nor did the older job runners
        (None, NUM_FAN_OUT_CHILDREN_WITH_PRIORITY),
        (MIN_MAIN_SIZE_FOR_LOW_FAN_OUT - 1, NUM_FAN_OUT_CHILDREN_WITH_PRIORITY),
        # the jobs of a big dataset are long: only the first child gets the priority
        (MIN_MAIN_SIZE_FOR_LOW_FAN_OUT, 1),
    ],
)
def test_finish_job_the_first_configs_and_splits_keep_the_priority(
    main_size: Optional[int], num_children_with_priority: int
) -> None:
    # the Hub lists all the configs in its config selector: a dataset with a few configs gets them all
    config_names = [f"config{i}" for i in range(NUM_FAN_OUT_CHILDREN_WITH_PRIORITY + 2)]
    split_names = [f"split{i}" for i in range(NUM_FAN_OUT_CHILDREN_WITH_PRIORITY + 2)]
    expected_priorities = [Priority.NORMAL] * num_children_with_priority + [Priority.LOW] * (
        len(config_names) - num_children_with_priority
    )
    add_config_names_job(Priority.NORMAL)
    content: dict[str, Any] = {"config_names": [{"dataset": DATASET_NAME, "config": name} for name in config_names]}
    if main_size is not None:
        content["main_size"] = main_size
    finish_with_content(Queue().start_job(), content)

    assert [priority for _, _, priority in get_waiting_priorities("config-split-names")] == expected_priorities
    assert [priority for _, _, priority in get_waiting_priorities("config-parquet-and-info")] == expected_priorities

    finish_with_content(
        start_config_split_names_job(Priority.NORMAL),
        {"splits": [{"dataset": DATASET_NAME, "config": config_names[0], "split": name} for name in split_names]},
    )
    assert [priority for _, _, priority in get_waiting_priorities("split-first-rows")] == expected_priorities


def test_finish_job_high_preview_rushes_only_the_first_config() -> None:
    # someone asked for the preview: the other configs keep the priority, but don't rush with the first one
    add_config_names_job(Priority.HIGH)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)

    assert get_waiting_priorities("config-split-names") == [
        (CONFIG_NAME_1, None, Priority.HIGH),
        (CONFIG_NAME_2, None, Priority.NORMAL),
    ]


def test_finish_job_low_preview_job_stays_low() -> None:
    add_config_names_job(Priority.LOW)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)

    priorities = {job.priority for job in JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING)}
    assert priorities == {Priority.LOW}


def test_finish_job_dataset_split_names_keeps_the_queue_place() -> None:
    # on the real graph, config names queues dataset-split-names at the back of the line; when split names finishes,
    # that waiting job is replaced by one that keeps the place, since the Hub needs it to show the preview
    queued_at = datetime(2026, 1, 1)
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type="dataset-config-names",
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    JobDocument.objects(dataset=DATASET_NAME).update(created_at=queued_at)
    finish_with_content(Queue().start_job(), CONFIG_NAMES_CONTENT)
    [dataset_split_names_job] = JobDocument.objects(dataset=DATASET_NAME, type="dataset-split-names")
    assert dataset_split_names_job.created_at > queued_at

    split_names_job_info = Queue().start_job()
    assert split_names_job_info["type"] == "config-split-names"
    finish_with_content(split_names_job_info, SPLIT_NAMES_CONTENT)

    jobs = JobDocument.objects(dataset=DATASET_NAME, type="dataset-split-names", status=Status.WAITING)
    assert [job.created_at for job in jobs] == [queued_at]


def test_finish_job_rerun_after_parquet_joins_the_back() -> None:
    # on the real graph, config-info (after the Parquet conversion) also triggers split names
    queued_at = datetime(2026, 1, 1)
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=CONFIG_NAME_1,
        split=None,
        job_type="config-info",
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    JobDocument.objects(dataset=DATASET_NAME).update(created_at=queued_at)
    job_info = Queue().start_job()
    output = JobOutput(content={}, http_status=HTTPStatus.OK, error_code=None, details=None, progress=1.0)
    save_job_result(
        JobResult(
            job_info=job_info, job_runner_version=JOB_RUNNER_VERSION, is_success=True, output=output, duration=1
        ),
        failed_runs=0,
    )
    finish_job(job_info=job_info, shortcut_jobs_by_key={})

    split_names_jobs = JobDocument.objects(dataset=DATASET_NAME, type="config-split-names", status=Status.WAITING)
    assert [job.created_at > queued_at for job in split_names_jobs] == [True]


@pytest.mark.parametrize(
    "processing_graph,artifacts_to_create",
    [
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_CA_1, ARTIFACT_CA_2]),
    ],
)
def test_finish_job_priority_update(
    processing_graph: ProcessingGraph,
    artifacts_to_create: list[str],
    one_fan_out_child_with_priority: None,
) -> None:
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type=STEP_DA,
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    job_info = Queue().start_job()
    job_result = JobResult(
        job_info=job_info,
        job_runner_version=JOB_RUNNER_VERSION,
        is_success=True,
        output=JobOutput(
            content=CONFIG_NAMES_CONTENT,
            http_status=HTTPStatus.OK,
            error_code=None,
            details=None,
            progress=1.0,
        ),
        duration=1,
    )
    # update the priority of the started job before it finishes
    JobDocument(dataset=DATASET_NAME, pk=job_info["job_id"]).update(priority=Priority.HIGH)
    # then finish
    save_job_result(job_result, failed_runs=0)
    finish_job(job_info=job_info, shortcut_jobs_by_key={}, processing_graph=processing_graph)

    assert JobDocument.objects(dataset=DATASET_NAME).count() == len(artifacts_to_create)

    done_job = JobDocument.objects(dataset=DATASET_NAME, status=Status.STARTED)
    assert done_job.count() == 0

    waiting_jobs = JobDocument.objects(dataset=DATASET_NAME, status=Status.WAITING).order_by("config")
    assert waiting_jobs.count() == len(artifacts_to_create)
    # config names -> split names is on the preview path: only the first config gets the priority, the others LOW
    assert [job.priority for job in waiting_jobs] == [Priority.HIGH, Priority.LOW]


def populate_queue() -> None:
    Queue().create_jobs(
        [
            artifact_id_to_job_info(ARTIFACT_CA_1),
            artifact_id_to_job_info(ARTIFACT_CA_2),
            artifact_id_to_job_info(ARTIFACT_DH),
            artifact_id_to_job_info(ARTIFACT_SA_1_1),
            artifact_id_to_job_info(ARTIFACT_SA_1_2),
        ]
        * 50
    )


@pytest.mark.limit_memory("1.4 MB")  # Success, it uses ~1.4 MB
def test_get_pending_jobs_df() -> None:
    populate_queue()
    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert pending_jobs_df.shape == (250, 10)


@pytest.mark.parametrize(
    "processing_graph,first_artifacts",
    [
        (PROCESSING_GRAPH_ONE_STEP, [ARTIFACT_DA]),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB]),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_DA]),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DA]),
    ],
)
def test_set_revision(
    processing_graph: ProcessingGraph,
    first_artifacts: list[str],
) -> None:
    set_revision(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        priority=Priority.NORMAL,
        processing_graph=processing_graph,
    )

    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == len(first_artifacts)
    artifact_ids = [
        Artifact.get_id(
            dataset=row["dataset"],
            revision=row["revision"],
            config=row["config"],
            split=row["split"],
            processing_step_name=row["type"],
        )
        for _, row in pending_jobs_df.iterrows()
    ]
    assert set(artifact_ids) == set(first_artifacts)


@pytest.mark.parametrize(
    "processing_graph,first_artifacts",
    [
        (PROCESSING_GRAPH_ONE_STEP, [ARTIFACT_DA]),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB]),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_DA]),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DA]),
    ],
)
def test_set_revision_handle_existing_jobs(
    processing_graph: ProcessingGraph,
    first_artifacts: list[str],
) -> None:
    # create two pending jobs for DA
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DA)] * 2)
    set_revision(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        priority=Priority.NORMAL,
        processing_graph=processing_graph,
    )

    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == len(first_artifacts)
    artifact_ids = [
        Artifact.get_id(
            dataset=row["dataset"],
            revision=row["revision"],
            config=row["config"],
            split=row["split"],
            processing_step_name=row["type"],
        )
        for _, row in pending_jobs_df.iterrows()
    ]
    assert set(artifact_ids) == set(first_artifacts)


@pytest.mark.parametrize(
    "processing_graph,pending_artifacts,processing_step_name,expected_has_pending_ancestor_jobs",
    [
        (PROCESSING_GRAPH_ONE_STEP, [ARTIFACT_DA], STEP_DA, True),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB], STEP_DA, True),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DB], STEP_DD, True),
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DD], STEP_DC, False),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_DA], STEP_CB, True),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_DE], STEP_CB, False),
    ],
)
def test_has_pending_ancestor_jobs(
    processing_graph: ProcessingGraph,
    pending_artifacts: list[str],
    processing_step_name: str,
    expected_has_pending_ancestor_jobs: bool,
) -> None:
    Queue().create_jobs([artifact_id_to_job_info(artifact) for artifact in pending_artifacts])
    assert (
        has_pending_ancestor_jobs(
            dataset=DATASET_NAME, processing_step_name=processing_step_name, processing_graph=processing_graph
        )
        == expected_has_pending_ancestor_jobs
    )


def test_remove_dataset() -> None:
    Queue().create_jobs([artifact_id_to_job_info(artifact) for artifact in [ARTIFACT_DA, ARTIFACT_DB]])
    Queue().start_job()
    job_info = artifact_id_to_job_info(ARTIFACT_DA)
    upsert_response_params(
        # inputs
        kind=STEP_DA,
        job_params=job_info["params"],
        job_runner_version=JOB_RUNNER_VERSION,
        # output
        content=CONFIG_NAMES_CONTENT,
        http_status=HTTPStatus.OK,
        error_code=None,
        details=None,
        progress=1.0,
    )

    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) > 0
    assert has_some_cache(dataset=DATASET_NAME) is True

    remove_dataset(dataset=DATASET_NAME)

    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == 1
    assert has_some_cache(dataset=DATASET_NAME) is False


@pytest.mark.parametrize("task_class", [DeleteDatasetParquetRefBranchTask, DeleteDatasetDuckdbRefBranchTask])
@pytest.mark.parametrize("error", [httpx2.ReadTimeout("timed out"), httpx2.ConnectError("connection refused")])
def test_delete_ref_branch_transport_error(
    task_class: type[Union[DeleteDatasetParquetRefBranchTask, DeleteDatasetDuckdbRefBranchTask]],
    error: httpx2.TransportError,
) -> None:
    task = task_class(dataset=DATASET_NAME, committer_hf_token="token")
    with patch("libcommon.orchestrator.HfApi.delete_branch", side_effect=error):
        assert task.run().num_deleted_ref_branches == 0


def test_delete_ref_branch_skips_the_branch_a_job_writes_to() -> None:
    task = DeleteDatasetParquetRefBranchTask(dataset=DATASET_NAME, committer_hf_token="token")
    with (
        lock.git_branch(dataset=DATASET_NAME, branch=PARQUET_REVISION, owner="job_id"),
        patch("libcommon.orchestrator.HfApi.delete_branch") as delete_branch,
    ):
        assert task.run().num_deleted_ref_branches == 0
    delete_branch.assert_not_called()
    with patch("libcommon.orchestrator.HfApi.delete_branch") as delete_branch:
        assert task.run().num_deleted_ref_branches == 1
    delete_branch.assert_called_once()


@pytest.mark.parametrize("task_class", [DeleteDatasetParquetRefBranchTask, DeleteDatasetDuckdbRefBranchTask])
@pytest.mark.parametrize("status_code,raises", [(500, False), (503, False), (403, True)])
def test_delete_ref_branch_server_error(
    task_class: type[Union[DeleteDatasetParquetRefBranchTask, DeleteDatasetDuckdbRefBranchTask]],
    status_code: int,
    raises: bool,
) -> None:
    error = HfHubHTTPError("error", response=MagicMock(status_code=status_code, headers={}))
    task = task_class(dataset=DATASET_NAME, committer_hf_token="token")
    with patch("libcommon.orchestrator.HfApi.delete_branch", side_effect=error):
        if raises:
            with pytest.raises(HfHubHTTPError):
                task.run()
        else:
            assert task.run().num_deleted_ref_branches == 0


def assert_failed_runs(failed_runs: int) -> None:
    cached_entry_metadata = get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)
    assert cached_entry_metadata is not None
    assert cached_entry_metadata["failed_runs"] == failed_runs
    assert CachedResponseDocument.objects().count() == 1


def run_job(
    revision: str,
    http_status: HTTPStatus,
    error_code: Optional[str] = None,
    difficulty: int = DIFFICULTY,
    details: Optional[Mapping[str, Any]] = None,
) -> None:
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=revision,
        config=None,
        split=None,
        job_type=STEP_DA,
        priority=Priority.NORMAL,
        difficulty=difficulty,
    )
    job_info = Queue().start_job()
    job_result = JobResult(
        job_info=job_info,
        job_runner_version=JOB_RUNNER_VERSION,
        is_success=True,
        output=JobOutput(
            content=CONFIG_NAMES_CONTENT,
            http_status=http_status,
            error_code=error_code,
            details=details,
            progress=1.0,
        ),
        duration=1,
    )
    failed_runs = get_failed_runs(job_info)
    save_job_result(job_result, failed_runs=failed_runs)
    finish_job(job_info=job_info, shortcut_jobs_by_key={}, processing_graph=PROCESSING_GRAPH_GENEALOGY)
    # clear generated jobs when finishing jobs
    Queue().delete_dataset_waiting_jobs(DATASET_NAME)


def test_upsert_response_failed_runs() -> None:
    first_revision = "revision"
    second_revision = "new_revision"

    # new cache record with success result
    run_job(first_revision, HTTPStatus.OK)
    assert_failed_runs(0)

    # overwrite cache record with success result and same revision
    run_job(first_revision, HTTPStatus.OK)
    assert_failed_runs(0)

    # overwrite cache record with failed result and same revision
    run_job(first_revision, HTTPStatus.INTERNAL_SERVER_ERROR)
    assert_failed_runs(1)

    # overwrite cache record with failed result and same revision
    run_job(first_revision, HTTPStatus.INTERNAL_SERVER_ERROR)
    assert_failed_runs(2)

    # overwrite cache record with failed result and new revision
    run_job(second_revision, HTTPStatus.INTERNAL_SERVER_ERROR)
    assert_failed_runs(1)

    # overwrite cache record with success result and new revision
    run_job(second_revision, HTTPStatus.OK)
    assert_failed_runs(1)


def test_a_memory_kill_sets_a_min_difficulty_kept_across_revisions_and_successes() -> None:
    run_job(REVISION_NAME, HTTPStatus.NOT_IMPLEMENTED, "JobManagerExceededMaximumMemoryError", difficulty=60)
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] == 71
    run_job(OTHER_REVISION_NAME, HTTPStatus.OK)
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] == 71
    run_job(REVISION_NAME, HTTPStatus.INTERNAL_SERVER_ERROR, "StreamingRowsError")
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] == 71


@pytest.mark.parametrize("difficulty,expected", [(20, 41), (40, 41), (41, 71), (70, 71), (71, 100), (100, 100)])
def test_a_memory_kill_sends_the_next_jobs_to_the_next_worker_size(difficulty: int, expected: int) -> None:
    run_job(REVISION_NAME, HTTPStatus.NOT_IMPLEMENTED, "JobManagerExceededMaximumMemoryError", difficulty=difficulty)
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] == expected


def test_a_memory_error_copied_from_a_parent_sets_no_min_difficulty() -> None:
    run_job(
        REVISION_NAME,
        HTTPStatus.NOT_IMPLEMENTED,
        "JobManagerExceededMaximumMemoryError",
        details={"copied_from_artifact": {"kind": "parent", "dataset": DATASET_NAME, "config": None, "split": None}},
    )
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] is None


def test_other_errors_set_no_min_difficulty() -> None:
    run_job(REVISION_NAME, HTTPStatus.NOT_IMPLEMENTED, "JobManagerCrashedError")
    assert get_response_metadata(kind=STEP_DA, dataset=DATASET_NAME)["min_difficulty"] is None


def test_finish_job_plans_the_children_with_their_min_difficulty() -> None:
    # the child DB of DA was killed for memory, then succeeded on a bigger worker, on older revisions
    upsert_response(
        kind=STEP_DB,
        dataset=DATASET_NAME,
        dataset_git_revision=OTHER_REVISION_NAME,
        content={},
        http_status=HTTPStatus.OK,
        min_difficulty=90,
    )
    Queue().add_job(
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        config=None,
        split=None,
        job_type=STEP_DA,
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
    )
    job_info = Queue().start_job()
    finish_job(job_info=job_info, shortcut_jobs_by_key={}, processing_graph=PROCESSING_GRAPH_TWO_STEPS)

    assert JobDocument.objects(dataset=DATASET_NAME, type=STEP_DB).get().difficulty == 90


def get_time_to_first_preview_sample(suffix: str) -> float:
    return REGISTRY.get_sample_value(f"time_to_first_preview_seconds_{suffix}") or 0.0


def save_config_names(revision: str, first_job_created_at: datetime) -> None:
    upsert_response(
        kind=DATASET_CONFIG_NAMES_KIND,
        dataset=DATASET_NAME,
        dataset_git_revision=revision,
        content=CONFIG_NAMES_CONTENT,
        http_status=HTTPStatus.OK,
        first_job_created_at=first_job_created_at,
    )


def save_first_rows(
    split: str,
    first_job_created_at: Optional[datetime],
    revision: str = REVISION_NAME,
    http_status: HTTPStatus = HTTPStatus.OK,
) -> None:
    job_info = JobInfo(
        job_id=str(ObjectId()),
        type=SPLIT_HAS_PREVIEW_KIND,
        params={"dataset": DATASET_NAME, "revision": revision, "config": CONFIG_NAME_1, "split": split},
        priority=Priority.NORMAL,
        difficulty=DIFFICULTY,
        started_at=None,
        first_job_created_at=first_job_created_at,
    )
    output = JobOutput(
        content={},
        http_status=http_status,
        error_code=None if http_status == HTTPStatus.OK else "UnexpectedError",
        details=None,
        progress=1.0,
    )
    save_job_result(
        JobResult(
            job_info=job_info,
            job_runner_version=JOB_RUNNER_VERSION,
            is_success=http_status == HTTPStatus.OK,
            output=output,
            duration=1,
        ),
        failed_runs=0,
    )


def test_time_to_first_preview_is_measured_once_per_revision() -> None:
    first_job_created_at = get_datetime().replace(tzinfo=None, microsecond=0) - timedelta(seconds=100)
    save_config_names(REVISION_NAME, first_job_created_at)
    count, total = get_time_to_first_preview_sample("count"), get_time_to_first_preview_sample("sum")

    save_first_rows("split1", first_job_created_at, http_status=HTTPStatus.INTERNAL_SERVER_ERROR)
    assert get_time_to_first_preview_sample("count") == count

    # the preview is visible once a split-first-rows succeeds
    save_first_rows("split1", first_job_created_at)
    assert get_time_to_first_preview_sample("count") == count + 1
    assert 100 <= get_time_to_first_preview_sample("sum") - total < 160

    # the other splits, and the recomputes, are not measured
    save_first_rows("split2", first_job_created_at)
    save_first_rows("split1", first_job_created_at)
    assert get_time_to_first_preview_sample("count") == count + 1

    # the next revision is measured again
    next_first_job_created_at = first_job_created_at + timedelta(seconds=50)
    save_config_names(OTHER_REVISION_NAME, next_first_job_created_at)
    save_first_rows("split1", next_first_job_created_at, revision=OTHER_REVISION_NAME)
    assert get_time_to_first_preview_sample("count") == count + 2


def test_time_to_first_preview_is_not_measured_for_a_split_that_succeeded_before() -> None:
    # eg. the first preview of the revision came before the claims existed: a recompute is not the first preview
    first_job_created_at = datetime(2026, 1, 1)
    save_first_rows("split1", first_job_created_at)
    save_config_names(REVISION_NAME, first_job_created_at)
    count = get_time_to_first_preview_sample("count")

    save_first_rows("split1", first_job_created_at)

    assert get_time_to_first_preview_sample("count") == count


@pytest.mark.parametrize(
    "config_names_revision,first_rows_first_job_created_at",
    [
        # the entries were moved to the revision by a smart update, nothing is recomputed
        (REVISION_NAME, None),
        # the job was planned later, by the backfill, not when the revision was set
        (REVISION_NAME, datetime(2026, 1, 2)),
        # the job of an old revision finished after the next revision was set
        (OTHER_REVISION_NAME, datetime(2026, 1, 1)),
    ],
)
def test_time_to_first_preview_is_not_measured(
    config_names_revision: str, first_rows_first_job_created_at: Optional[datetime]
) -> None:
    save_config_names(config_names_revision, datetime(2026, 1, 1))
    count = get_time_to_first_preview_sample("count")

    save_first_rows("split1", first_rows_first_job_created_at)

    assert get_time_to_first_preview_sample("count") == count
