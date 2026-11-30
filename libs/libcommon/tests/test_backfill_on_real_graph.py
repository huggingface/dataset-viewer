# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

import pytest

from libcommon.constants import CONFIG_SPLIT_NAMES_KIND, DATASET_CONFIG_NAMES_KIND
from libcommon.dtos import Priority
from libcommon.processing_graph import processing_graph, specification
from libcommon.queue.jobs import JobDocument, Queue
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import upsert_response
from libcommon.state import UnexceptedConfigNamesError, UnexceptedSplitNamesError

from .utils import (
    CONFIG_NAMES,
    CONFIG_NAMES_CONTENT,
    DATASET_NAME,
    REVISION_NAME,
    assert_dataset_backfill_plan,
    get_dataset_backfill_plan,
)


@pytest.fixture(autouse=True)
def queue_mongo_resource_autouse(queue_mongo_resource: QueueMongoResource) -> QueueMongoResource:
    return queue_mongo_resource


@pytest.fixture(autouse=True)
def cache_mongo_resource_autouse(cache_mongo_resource: CacheMongoResource) -> CacheMongoResource:
    return cache_mongo_resource


DATASET_LEVEL_ARTIFACTS = [
    "dataset-config-names,dataset,revision",
    "dataset-hub-cache,dataset,revision",
    "dataset-info,dataset,revision",
    "dataset-init,dataset,revision",
    "dataset-is-valid,dataset,revision",
    "dataset-compatible-libraries,dataset,revision",
    "dataset-modalities,dataset,revision",
    "dataset-opt-in-out-urls-count,dataset,revision",
    "dataset-parquet,dataset,revision",
    "dataset-presidio-entities-count,dataset,revision",
    "dataset-size,dataset,revision",
    "dataset-split-names,dataset,revision",
    "dataset-croissant-crumbs,dataset,revision",
    "dataset-filetypes,dataset,revision",
]
CONFIG_LEVEL_ARTIFACTS = [
    f"{step},dataset,revision,{config}"
    for step in [
        "config-split-names",
        "config-info",
        "config-opt-in-out-urls-count",
        "config-parquet",
        "config-parquet-and-info",
        "config-parquet-metadata",
        "config-size",
        "config-is-valid",
    ]
    for config in CONFIG_NAMES
]


def finish_next_job(content: Mapping[str, Any]) -> str:
    """Process the next job without creating the jobs of its children, and return its type."""
    job_info = Queue().start_job()
    upsert_response(
        kind=job_info["type"],
        dataset=job_info["params"]["dataset"],
        config=job_info["params"]["config"],
        split=job_info["params"]["split"],
        content=content,
        http_status=HTTPStatus.OK,
        job_runner_version=specification[job_info["type"]]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )
    Queue().finish_job(job_id=job_info["job_id"])
    return job_info["type"]


def test_plan_job_creation_and_termination() -> None:
    # The config names are not yet known, so no config-level and split-level artifact is listed. All the dataset-level
    # artifacts are empty, but only the first step is ready: the job of a step is created when its parents are ready.
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": DATASET_LEVEL_ARTIFACTS,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": []},
        tasks=["CreateJobs,1"],
        jobs_to_create=["dataset-init,dataset,revision"],
    )

    dataset_backfill_plan.run()

    # the job is in process: no new task
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={"cache_is_empty": DATASET_LEVEL_ARTIFACTS, "up_to_date": []},
        queue_status={"in_process": ["dataset-init,dataset,revision"]},
        tasks=[],
    )

    # the job of dataset-init finishes: its children are now ready
    assert finish_next_job(content={}) == "dataset-init"
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_is_empty": [
                artifact for artifact in DATASET_LEVEL_ARTIFACTS if artifact != "dataset-init,dataset,revision"
            ],
            "up_to_date": ["dataset-init,dataset,revision"],
        },
        queue_status={"in_process": []},
        tasks=["CreateJobs,2"],
        jobs_to_create=["dataset-config-names,dataset,revision", "dataset-filetypes,dataset,revision"],
    )
    dataset_backfill_plan.run()

    # the job of dataset-config-names finishes: the config names are now known
    JobDocument.objects(type="dataset-config-names").update(priority=Priority.HIGH)
    assert finish_next_job(content=CONFIG_NAMES_CONTENT) == "dataset-config-names"

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=CONFIG_NAMES,
        # The split names are not yet known
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": CONFIG_LEVEL_ARTIFACTS
            + [
                artifact
                for artifact in DATASET_LEVEL_ARTIFACTS
                if artifact not in ["dataset-init,dataset,revision", "dataset-config-names,dataset,revision"]
            ],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": ["dataset-config-names,dataset,revision", "dataset-init,dataset,revision"],
        },
        queue_status={"in_process": ["dataset-filetypes,dataset,revision"]},
        # only config-parquet-and-info has all its parents ready: the other steps wait for it, or for its children
        tasks=["CreateJobs,2"],
        jobs_to_create=[
            "config-parquet-and-info,dataset,revision,config1",
            "config-parquet-and-info,dataset,revision,config2",
        ],
    )


def test_backfill_should_delete_inexistent_configs() -> None:
    # see https://github.com/huggingface/dataset-viewer/issues/2767

    # the list of configs is set to ["config1", "config2"]
    upsert_response(
        kind=DATASET_CONFIG_NAMES_KIND,
        dataset=DATASET_NAME,
        content=CONFIG_NAMES_CONTENT,
        http_status=HTTPStatus.OK,
        job_runner_version=specification[DATASET_CONFIG_NAMES_KIND]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )
    # let's add a child artifact for an inexistent config name
    upsert_response(
        kind=CONFIG_SPLIT_NAMES_KIND,
        dataset=DATASET_NAME,
        config="does-not-exist",
        content={},
        http_status=HTTPStatus.OK,
        job_runner_version=specification[CONFIG_SPLIT_NAMES_KIND]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )

    # creating the backfill plan should raise UnexceptedConfigNamesError (which means we should recreate the dataset)
    with pytest.raises(UnexceptedConfigNamesError):
        get_dataset_backfill_plan(processing_graph=processing_graph)


def test_backfill_should_delete_inexistent_splits() -> None:
    # see https://github.com/huggingface/dataset-viewer/issues/2767

    config = "config"
    upsert_response(
        kind=DATASET_CONFIG_NAMES_KIND,
        dataset=DATASET_NAME,
        content={"config_names": [{"dataset": DATASET_NAME, "config": config}]},
        http_status=HTTPStatus.OK,
        job_runner_version=specification[DATASET_CONFIG_NAMES_KIND]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )
    # the list of splits is set to ["split_ok"]
    upsert_response(
        kind=CONFIG_SPLIT_NAMES_KIND,
        dataset=DATASET_NAME,
        config=config,
        content={"splits": [{"dataset": DATASET_NAME, "config": config, "split": "split_ok"}]},
        http_status=HTTPStatus.OK,
        job_runner_version=specification[CONFIG_SPLIT_NAMES_KIND]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )
    # let's add a child artifact for an inexistent config name
    upsert_response(
        kind="split-first-rows",
        dataset=DATASET_NAME,
        config=config,
        split="does-not-exist",
        content={},
        http_status=HTTPStatus.OK,
        job_runner_version=specification["split-first-rows"]["job_runner_version"],
        dataset_git_revision=REVISION_NAME,
    )

    # creating the backfill plan should raise UnexceptedSplitNamesError (which means we should recreate the dataset)
    with pytest.raises(UnexceptedSplitNamesError):
        get_dataset_backfill_plan(processing_graph=processing_graph)
