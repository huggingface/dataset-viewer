# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

from datetime import datetime
from http import HTTPStatus
from typing import Optional
from unittest.mock import patch

import pytest

from libcommon.constants import (
    DEFAULT_MAX_FAILED_RUNS,
    ERROR_CODES_TO_RETRY,
    PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE,
)
from libcommon.dtos import Priority, Status
from libcommon.processing_graph import ProcessingGraph
from libcommon.queue.jobs import JobDocument, Queue
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.state import UnexceptedConfigNamesError

from .utils import (
    ARTIFACT_CA_1,
    ARTIFACT_CA_2,
    ARTIFACT_CB_1,
    ARTIFACT_CB_2,
    ARTIFACT_DA,
    ARTIFACT_DA_OTHER_REVISION,
    ARTIFACT_DB,
    ARTIFACT_DC,
    ARTIFACT_DD,
    ARTIFACT_DE,
    ARTIFACT_DF,
    ARTIFACT_DG,
    ARTIFACT_DH,
    ARTIFACT_DI,
    ARTIFACT_SA_1_1,
    ARTIFACT_SA_1_2,
    ARTIFACT_SA_2_1,
    ARTIFACT_SA_2_2,
    CONFIG_NAME_1,
    CONFIG_NAMES,
    DATASET_NAME,
    DIFFICULTY,
    OTHER_REVISION_NAME,
    PROCESSING_GRAPH_FAN_IN_OUT,
    PROCESSING_GRAPH_GENEALOGY,
    PROCESSING_GRAPH_ONE_STEP,
    PROCESSING_GRAPH_PARALLEL,
    PROCESSING_GRAPH_TWO_STEPS,
    REVISION_NAME,
    SPLIT_NAME_1,
    SPLIT_NAMES,
    STEP_CA,
    STEP_DA,
    STEP_DB,
    STEP_DC,
    STEP_DD,
    STEP_DI,
    STEP_SA,
    artifact_id_to_job_info,
    assert_dataset_backfill_plan,
    compute_all,
    get_dataset_backfill_plan,
    process_all_jobs,
    process_next_job,
    put_cache,
)


@pytest.fixture(autouse=True)
def queue_mongo_resource_autouse(queue_mongo_resource: QueueMongoResource) -> QueueMongoResource:
    return queue_mongo_resource


@pytest.fixture(autouse=True)
def cache_mongo_resource_autouse(cache_mongo_resource: CacheMongoResource) -> CacheMongoResource:
    return cache_mongo_resource


# A job is only created for an artifact whose parents are ready: the job of a parent creates the jobs of its children
# when it finishes. In PROCESSING_GRAPH_FAN_IN_OUT, a step whose only parent is at a lower level has no parent artifact
# until the names are known (DE, DF, CB), so its job is created. The real graph does not have such a step (see
# check_one_of_parents_is_same_or_higher_level).
@pytest.mark.parametrize(
    "processing_graph,cache_is_empty,jobs_to_create",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD], [ARTIFACT_DA, ARTIFACT_DB]),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
        ),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DA, ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI], [ARTIFACT_DA]),
    ],
)
def test_initial_state(
    processing_graph: ProcessingGraph,
    cache_is_empty: list[str],
    jobs_to_create: list[str],
) -> None:
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=jobs_to_create,
    )


@pytest.mark.parametrize(
    "processing_graph,cache_is_empty,jobs_to_create",
    [
        # DC waits for DB, and DD for DB and DC
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD], [ARTIFACT_DB]),
        # DE waits for CA
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DF],
        ),
        # DI waits for DG and DH
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI], [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_da_is_computed(
    processing_graph: ProcessingGraph,
    cache_is_empty: list[str],
    jobs_to_create: list[str],
) -> None:
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=CONFIG_NAMES,
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [ARTIFACT_DA],
        },
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=jobs_to_create,
    )


@pytest.mark.parametrize(
    "processing_graph,cache_is_empty,jobs_to_create",
    [
        # CB_1 waits for SA_1_*, DE for CA_2, DF for SA_1_*
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DE, ARTIFACT_DF, ARTIFACT_SA_1_1, ARTIFACT_SA_1_2],
            [ARTIFACT_CA_2, ARTIFACT_CB_2, ARTIFACT_SA_1_1, ARTIFACT_SA_1_2],
        ),
    ],
)
def test_ca_1_is_computed(
    processing_graph: ProcessingGraph,
    cache_is_empty: list[str],
    jobs_to_create: list[str],
) -> None:
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)
    put_cache(step=STEP_CA, dataset=DATASET_NAME, revision=REVISION_NAME, config=CONFIG_NAME_1)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=CONFIG_NAMES,
        split_names_in_first_config=SPLIT_NAMES,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [ARTIFACT_CA_1, ARTIFACT_DA],
        },
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=jobs_to_create,
    )


@pytest.mark.parametrize(
    "processing_graph,cache_is_empty_1,jobs_1,cache_is_empty_2,in_process_2,jobs_2",
    [
        (
            PROCESSING_GRAPH_GENEALOGY,
            [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD],
            [ARTIFACT_DA, ARTIFACT_DB],
            # DC and DD still wait for DB
            [ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD],
            [ARTIFACT_DB],
            [],
        ),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_DE, ARTIFACT_DF],
            [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2],
        ),
        (
            PROCESSING_GRAPH_PARALLEL,
            [ARTIFACT_DA, ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI],
            [ARTIFACT_DA],
            # DI still waits for DG and DH
            [ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI],
            [],
            [ARTIFACT_DG, ARTIFACT_DH],
        ),
    ],
)
def test_plan_one_job_creation_and_termination(
    processing_graph: ProcessingGraph,
    cache_is_empty_1: list[str],
    jobs_1: list[str],
    cache_is_empty_2: list[str],
    in_process_2: list[str],
    jobs_2: list[str],
) -> None:
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty_1,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=jobs_1,
    )

    dataset_backfill_plan.run()

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty_1,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": jobs_1},
        tasks=[],
    )

    process_next_job()

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=CONFIG_NAMES,
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": cache_is_empty_2,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [ARTIFACT_DA],
        },
        queue_status={"in_process": in_process_2},
        tasks=[],
        jobs_to_create=jobs_2,
    )


# Each stage: the empty and the outdated-by-parent artifacts, and the jobs the backfill creates. The other computed
# artifacts are up to date. The jobs are processed between two stages, without creating the jobs of the children.
@pytest.mark.parametrize(
    "processing_graph,stages",
    [
        (
            PROCESSING_GRAPH_GENEALOGY,
            [
                ([ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD], [], [ARTIFACT_DA, ARTIFACT_DB]),
                ([ARTIFACT_DC, ARTIFACT_DD], [], [ARTIFACT_DC]),
                ([ARTIFACT_DD], [], [ARTIFACT_DD]),
                ([], [], []),
            ],
        ),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ([ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF], [], [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF]),
                (
                    [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2],
                    [],
                    [ARTIFACT_CA_1, ARTIFACT_CA_2, ARTIFACT_CB_1, ARTIFACT_CB_2],
                ),
                (
                    [ARTIFACT_SA_1_1, ARTIFACT_SA_1_2, ARTIFACT_SA_2_1, ARTIFACT_SA_2_2],
                    [ARTIFACT_DE],
                    [ARTIFACT_SA_1_1, ARTIFACT_SA_1_2, ARTIFACT_SA_2_1, ARTIFACT_SA_2_2, ARTIFACT_DE],
                ),
                ([], [ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DF], [ARTIFACT_CB_1, ARTIFACT_CB_2, ARTIFACT_DF]),
            ],
        ),
        (
            PROCESSING_GRAPH_PARALLEL,
            [
                ([ARTIFACT_DA, ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI], [], [ARTIFACT_DA]),
                ([ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI], [], [ARTIFACT_DG, ARTIFACT_DH]),
                ([ARTIFACT_DI], [], [ARTIFACT_DI]),
                ([], [], []),
            ],
        ),
    ],
)
def test_plan_all_job_creation_and_termination(
    processing_graph: ProcessingGraph, stages: list[tuple[list[str], list[str], list[str]]]
) -> None:
    computed: set[str] = set()
    for is_empty, is_outdated_by_parent, jobs in stages:
        cache_status = {
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": is_empty,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": sorted(computed - set(is_outdated_by_parent)),
        }
        dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
        assert_dataset_backfill_plan(
            dataset_backfill_plan=dataset_backfill_plan,
            cache_status=cache_status,
            queue_status={"in_process": []},
            tasks=[],
            jobs_to_create=jobs,
        )

        dataset_backfill_plan.run()

        dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
        assert_dataset_backfill_plan(
            dataset_backfill_plan=dataset_backfill_plan,
            cache_status=cache_status,
            queue_status={"in_process": jobs},
            tasks=[],
        )

        process_all_jobs()
        computed.update(jobs)


@pytest.mark.parametrize(
    "processing_graph,up_to_date",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD]),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ARTIFACT_CA_1,
                ARTIFACT_CA_2,
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_DA,
                ARTIFACT_DE,
                ARTIFACT_DF,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
        ),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DA, ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI]),
    ],
)
def test_plan_compute_all(processing_graph: ProcessingGraph, up_to_date: list[str]) -> None:
    compute_all(processing_graph=processing_graph)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        tasks=[],
    )


@pytest.mark.parametrize(
    "failed_runs,max_failed_runs,should_create",
    [
        (0, 1, True),
        (3, 1, False),
        (3, 3, False),
        (2, 4, True),
    ],
)
def test_plan_retry_error_max_failed_runs(failed_runs: int, max_failed_runs: int, should_create: bool) -> None:
    error_code = "SomeErrorCode"
    with patch("libcommon.state.MAX_FAILED_RUNS_PER_ERROR_CODE", {error_code: max_failed_runs}):
        processing_graph = PROCESSING_GRAPH_GENEALOGY
        compute_all(processing_graph=processing_graph)

        put_cache(
            step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME, error_code=error_code, failed_runs=failed_runs
        )
        dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
        cache_is_error_to_retry = [ARTIFACT_DA] if should_create else []
        assert_dataset_backfill_plan(
            dataset_backfill_plan=dataset_backfill_plan,
            config_names=[],
            cache_status={
                "cache_is_error_to_retry": cache_is_error_to_retry,
                "cache_is_outdated_by_parent": [ARTIFACT_DC],
            },
            queue_status={"in_process": []},
            tasks=[],
            # DC waits for the retry of DA. When DA is not retried, DC copies its error.
            jobs_to_create=[ARTIFACT_DA] if should_create else [ARTIFACT_DC],
        )


@pytest.mark.parametrize(
    "failed_runs,should_create",
    [
        (0, True),
        (DEFAULT_MAX_FAILED_RUNS - 1, True),
        (DEFAULT_MAX_FAILED_RUNS, False),
    ],
)
def test_plan_retry_streaming_rows_error_stored_as_501(failed_runs: int, should_create: bool) -> None:
    processing_graph = PROCESSING_GRAPH_GENEALOGY
    compute_all(processing_graph=processing_graph)

    put_cache(
        step=STEP_DA,
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        error_code="StreamingRowsError",
        failed_runs=failed_runs,
        error_http_status=HTTPStatus.NOT_IMPLEMENTED,
    )
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    cache_is_error_to_retry = [ARTIFACT_DA] if should_create else []
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        cache_status={
            "cache_is_error_to_retry": cache_is_error_to_retry,
            "cache_is_outdated_by_parent": [ARTIFACT_DC],
        },
        queue_status={"in_process": []},
        tasks=[],
        # DC waits for the retry of DA. When DA is not retried, DC copies its error.
        jobs_to_create=[ARTIFACT_DA] if should_create else [ARTIFACT_DC],
    )


@pytest.mark.parametrize(
    "difficulty,failed_runs,min_difficulty,expected_difficulty",
    [
        (20, 0, None, 20),
        (20, 1, None, 40),
        (20, 2, None, 40),
        (40, 2, None, 40),
        (50, 1, None, 70),
        (50, 2, None, 70),
        (70, 2, None, 70),
        (80, 1, None, 100),
        (20, 2, 41, 41),
        (50, 2, 71, 71),
    ],
)
def test_plan_retry_error_keeps_the_worker_size(
    difficulty: int, failed_runs: int, min_difficulty: Optional[int], expected_difficulty: int
) -> None:
    error_code = "SomeErrorCode"
    with patch("libcommon.state.MAX_FAILED_RUNS_PER_ERROR_CODE", {error_code: 10}):
        processing_graph = ProcessingGraph({STEP_DA: {"input_type": "dataset", "difficulty": difficulty}})
        put_cache(
            step=STEP_DA,
            dataset=DATASET_NAME,
            revision=REVISION_NAME,
            error_code=error_code,
            failed_runs=failed_runs,
            min_difficulty=min_difficulty,
        )
        get_dataset_backfill_plan(processing_graph=processing_graph).run()

    assert JobDocument.objects(dataset=DATASET_NAME, type=STEP_DA).get().difficulty == expected_difficulty


@pytest.mark.parametrize(
    "processing_graph,up_to_date,is_outdated_by_parent",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DB, ARTIFACT_DD], [ARTIFACT_DC]),
        (PROCESSING_GRAPH_FAN_IN_OUT, [ARTIFACT_DE, ARTIFACT_DF], []),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DI], [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_plan_retry_error_and_outdated_by_parent(
    processing_graph: ProcessingGraph, up_to_date: list[str], is_outdated_by_parent: list[str]
) -> None:
    error_code = list(ERROR_CODES_TO_RETRY)[0]

    compute_all(processing_graph=processing_graph)

    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME, error_code=error_code)
    if processing_graph == PROCESSING_GRAPH_FAN_IN_OUT:
        # in the case of PROCESSING_GRAPH_FAN_IN_OUT: the config names do not exist anymore:
        # the cache entries (also the jobs, if any - not here) should be deleted.
        # UnexceptedConfigNamesError is raised
        with pytest.raises(UnexceptedConfigNamesError):
            get_dataset_backfill_plan(processing_graph=processing_graph)
        return

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": [],
            "cache_is_error_to_retry": [ARTIFACT_DA],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        # the children wait for DA
        tasks=[],
        jobs_to_create=[ARTIFACT_DA],
    )


@pytest.mark.parametrize(
    "processing_graph,up_to_date,is_outdated_by_parent",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DD], [ARTIFACT_DC]),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_DA,
                ARTIFACT_DE,
                ARTIFACT_DF,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [ARTIFACT_CA_1, ARTIFACT_CA_2],
        ),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DA, ARTIFACT_DI], [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_plan_outdated_by_parent(
    processing_graph: ProcessingGraph, up_to_date: list[str], is_outdated_by_parent: list[str]
) -> None:
    compute_all(processing_graph=processing_graph)

    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        tasks=[f"CreateJobs,{len(is_outdated_by_parent)}"],
    )


@pytest.mark.parametrize(
    "processing_graph,up_to_date,is_outdated_by_parent",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DB, ARTIFACT_DD], [ARTIFACT_DC]),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_DE,
                ARTIFACT_DF,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [ARTIFACT_CA_1, ARTIFACT_CA_2],
        ),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DI], [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_plan_job_runner_version_and_outdated_by_parent(
    processing_graph: ProcessingGraph, up_to_date: list[str], is_outdated_by_parent: list[str]
) -> None:
    compute_all(processing_graph=processing_graph)

    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME, use_old_job_runner_version=True)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [ARTIFACT_DA],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        # the children wait for DA
        tasks=[],
        jobs_to_create=[ARTIFACT_DA],
    )


@pytest.mark.parametrize(
    "processing_graph,up_to_date,is_outdated_by_parent",
    [
        (PROCESSING_GRAPH_GENEALOGY, [ARTIFACT_DB, ARTIFACT_DD], [ARTIFACT_DC]),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_DE,
                ARTIFACT_DF,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [ARTIFACT_CA_1, ARTIFACT_CA_2],
        ),
        (PROCESSING_GRAPH_PARALLEL, [ARTIFACT_DI], [ARTIFACT_DG, ARTIFACT_DH]),
    ],
)
def test_plan_git_revision_and_outdated_by_parent(
    processing_graph: ProcessingGraph, up_to_date: list[str], is_outdated_by_parent: list[str]
) -> None:
    compute_all(processing_graph=processing_graph)

    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=OTHER_REVISION_NAME)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [ARTIFACT_DA],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        # the children wait for DA
        tasks=[],
        jobs_to_create=[ARTIFACT_DA],
    )


@pytest.mark.parametrize(
    "processing_graph,up_to_date,is_outdated_by_parent",
    [
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [
                ARTIFACT_CA_1,
                ARTIFACT_CA_2,
                ARTIFACT_CB_2,
                ARTIFACT_DA,
                ARTIFACT_DE,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [
                ARTIFACT_CB_1,
                ARTIFACT_DF,
            ],
        ),
    ],
)
def test_plan_fan_in_updated(
    processing_graph: ProcessingGraph, up_to_date: list[str], is_outdated_by_parent: list[str]
) -> None:
    compute_all(processing_graph=processing_graph)

    put_cache(step=STEP_SA, dataset=DATASET_NAME, revision=REVISION_NAME, config=CONFIG_NAME_1, split=SPLIT_NAME_1)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": is_outdated_by_parent,
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        tasks=[f"CreateJobs,{len(is_outdated_by_parent)}"],
    )


@pytest.mark.parametrize(
    "processing_graph,initial,up_to_date,is_empty,unknown,jobs_to_create",
    [
        (
            PROCESSING_GRAPH_GENEALOGY,
            [ARTIFACT_DA, ARTIFACT_DD],
            [ARTIFACT_DA, ARTIFACT_DD],
            [ARTIFACT_DB, ARTIFACT_DC],
            [],
            # DC waits for DB
            [ARTIFACT_DB],
        ),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_CA_1],
            [],
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
            [
                ARTIFACT_CA_1,
                ARTIFACT_CA_2,
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [],
        ),
        (
            PROCESSING_GRAPH_FAN_IN_OUT,
            [ARTIFACT_SA_1_1],
            [],
            [ARTIFACT_DA, ARTIFACT_DE, ARTIFACT_DF],
            [
                ARTIFACT_CA_1,
                ARTIFACT_CA_2,
                ARTIFACT_CB_1,
                ARTIFACT_CB_2,
                ARTIFACT_SA_1_1,
                ARTIFACT_SA_1_2,
                ARTIFACT_SA_2_1,
                ARTIFACT_SA_2_2,
            ],
            [],
        ),
        (
            PROCESSING_GRAPH_PARALLEL,
            [ARTIFACT_DA, ARTIFACT_DI],
            [ARTIFACT_DA, ARTIFACT_DI],
            [ARTIFACT_DG, ARTIFACT_DH],
            [],
            [ARTIFACT_DG, ARTIFACT_DH],
        ),
    ],
)
def test_plan_incoherent_state(
    processing_graph: ProcessingGraph,
    initial: list[str],
    up_to_date: list[str],
    is_empty: list[str],
    unknown: list[str],
    jobs_to_create: list[str],
) -> None:
    for artifact in initial:
        if artifact == ARTIFACT_SA_1_1:
            put_cache(
                step=STEP_SA, dataset=DATASET_NAME, revision=REVISION_NAME, config=CONFIG_NAME_1, split=SPLIT_NAME_1
            )
        elif artifact == ARTIFACT_CA_1:
            put_cache(step=STEP_CA, dataset=DATASET_NAME, revision=REVISION_NAME, config=CONFIG_NAME_1)
        elif artifact == ARTIFACT_DA:
            put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)
        elif artifact == ARTIFACT_DD:
            put_cache(step=STEP_DD, dataset=DATASET_NAME, revision=REVISION_NAME)
        elif artifact == ARTIFACT_DI:
            put_cache(step=STEP_DI, dataset=DATASET_NAME, revision=REVISION_NAME)
        else:
            raise NotImplementedError()

    if processing_graph == PROCESSING_GRAPH_FAN_IN_OUT:
        # in the case of PROCESSING_GRAPH_FAN_IN_OUT: the config names do not exist anymore:
        # the cache entries (also the jobs, if any - not here) should be deleted.
        # UnexceptedConfigNamesError is raised
        with pytest.raises(UnexceptedConfigNamesError):
            get_dataset_backfill_plan(processing_graph=processing_graph)
        return

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": is_empty,
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": up_to_date,
        },
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=jobs_to_create,
    )

    compute_all(processing_graph=processing_graph)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": sorted(up_to_date + is_empty + unknown),
        },
        queue_status={"in_process": []},
        tasks=[],
    )


JobSpec = tuple[Priority, Status, Optional[datetime]]

OLD = datetime.strptime("20000101", "%Y%m%d")
NEW = datetime.strptime("20000102", "%Y%m%d")
LOW_WAITING_OLD = (Priority.LOW, Status.WAITING, OLD)
LOW_WAITING_NEW = (Priority.LOW, Status.WAITING, NEW)
LOW_STARTED_OLD = (Priority.LOW, Status.STARTED, OLD)
LOW_STARTED_NEW = (Priority.LOW, Status.STARTED, NEW)
NORMAL_WAITING_OLD = (Priority.NORMAL, Status.WAITING, OLD)
NORMAL_WAITING_NEW = (Priority.NORMAL, Status.WAITING, NEW)
NORMAL_STARTED_OLD = (Priority.NORMAL, Status.STARTED, OLD)
NORMAL_STARTED_NEW = (Priority.NORMAL, Status.STARTED, NEW)


@pytest.mark.parametrize(
    "existing_jobs,expected_create_job,expected_delete_jobs,expected_jobs_after_backfill",
    [
        ([], True, False, [(Priority.LOW, Status.WAITING, None)]),
        (
            [
                LOW_WAITING_OLD,
                LOW_WAITING_NEW,
                LOW_STARTED_OLD,
                LOW_STARTED_NEW,
                NORMAL_WAITING_OLD,
                NORMAL_WAITING_NEW,
                NORMAL_STARTED_OLD,
                NORMAL_STARTED_NEW,
            ],
            False,
            True,
            [LOW_STARTED_OLD, LOW_STARTED_NEW, NORMAL_STARTED_OLD, NORMAL_STARTED_NEW],
        ),
        (
            [
                LOW_WAITING_OLD,
                LOW_WAITING_NEW,
                LOW_STARTED_OLD,
                LOW_STARTED_NEW,
                NORMAL_WAITING_OLD,
                NORMAL_WAITING_NEW,
                NORMAL_STARTED_NEW,
            ],
            False,
            True,
            [LOW_STARTED_OLD, LOW_STARTED_NEW, NORMAL_STARTED_NEW],
        ),
        (
            [
                LOW_WAITING_OLD,
                LOW_WAITING_NEW,
                LOW_STARTED_OLD,
                LOW_STARTED_NEW,
                NORMAL_WAITING_OLD,
                NORMAL_WAITING_NEW,
            ],
            False,
            True,
            [LOW_STARTED_OLD, LOW_STARTED_NEW],
        ),
        (
            [LOW_WAITING_OLD, LOW_WAITING_NEW, LOW_STARTED_NEW, NORMAL_WAITING_OLD, NORMAL_WAITING_NEW],
            False,
            True,
            [LOW_STARTED_NEW],
        ),
        (
            [LOW_WAITING_OLD, LOW_WAITING_NEW, NORMAL_WAITING_OLD, NORMAL_WAITING_NEW],
            False,
            True,
            [NORMAL_WAITING_OLD],
        ),
        ([LOW_WAITING_OLD, LOW_WAITING_NEW, NORMAL_WAITING_NEW], False, True, [NORMAL_WAITING_NEW]),
        ([LOW_WAITING_OLD, LOW_WAITING_NEW], False, True, [LOW_WAITING_OLD]),
        ([LOW_WAITING_NEW], False, False, [LOW_WAITING_NEW]),
        ([LOW_WAITING_NEW] * 5, False, True, [LOW_WAITING_NEW]),
    ],
)
def test_delete_jobs(
    existing_jobs: list[JobSpec],
    expected_create_job: bool,
    expected_delete_jobs: bool,
    expected_jobs_after_backfill: list[JobSpec],
) -> None:
    processing_graph = PROCESSING_GRAPH_ONE_STEP

    queue = Queue()
    for index, job_spec in enumerate(existing_jobs):
        (priority, status, created_at) = job_spec
        job = queue.add_job(
            job_type=STEP_DA, dataset="dataset", revision="revision", priority=priority, difficulty=DIFFICULTY
        )
        if created_at is not None:
            job.created_at = created_at
            job.save()
        if status is Status.STARTED:
            job.status = Status.STARTED
            job.started_at = datetime.now()
            # only one job per unicity_id can be started (unique index)
            job.unicity_id = f"{job.unicity_id},{index}"
            job.save()

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    expected_in_process = [ARTIFACT_DA] if existing_jobs else []
    if expected_create_job:
        if expected_delete_jobs:
            raise NotImplementedError()
        expected_tasks = ["CreateJobs,1"]
    elif expected_delete_jobs:
        expected_tasks = [f"DeleteWaitingJobs,{len(existing_jobs) - 1}"]
    else:
        expected_tasks = []

    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [ARTIFACT_DA],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": expected_in_process},
        tasks=expected_tasks,
    )

    dataset_backfill_plan.run()

    job_dicts = queue.get_dataset_pending_jobs_for_type(dataset=DATASET_NAME, job_type=STEP_DA)
    assert len(job_dicts) == len(expected_jobs_after_backfill)
    for job_dict, expected_job_spec in zip(job_dicts, expected_jobs_after_backfill):
        (priority, status, created_at) = expected_job_spec
        assert job_dict["priority"] == priority.value
        assert job_dict["status"] == status.value
        if created_at is not None:
            assert job_dict["created_at"] == created_at


def test_multiple_revisions() -> None:
    processing_graph = PROCESSING_GRAPH_ONE_STEP

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph, revision=REVISION_NAME)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [ARTIFACT_DA],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": []},
        tasks=["CreateJobs,1"],
    )

    # create the job for the first revision
    dataset_backfill_plan.run()

    # the job is in process, no other job is created for the same revision
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph, revision=REVISION_NAME)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [ARTIFACT_DA],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": [ARTIFACT_DA]},
        tasks=[],
    )

    # create the job for the second revision: the first job is deleted
    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph, revision=OTHER_REVISION_NAME)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [ARTIFACT_DA_OTHER_REVISION],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": []},
        tasks=["DeleteWaitingJobs,1", "CreateJobs,1"],
    )
    dataset_backfill_plan.run()

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph, revision=OTHER_REVISION_NAME)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        config_names=[],
        split_names_in_first_config=[],
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [ARTIFACT_DA_OTHER_REVISION],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": [],
        },
        queue_status={"in_process": [ARTIFACT_DA_OTHER_REVISION]},
        tasks=[],
    )
    pending_jobs_df = Queue().get_pending_jobs_df(dataset=DATASET_NAME)
    assert len(pending_jobs_df) == 1
    assert not (pending_jobs_df["revision"] == REVISION_NAME).any()
    assert (pending_jobs_df["revision"] == OTHER_REVISION_NAME).all()


@pytest.mark.parametrize(
    "processing_graph,expected_jobs_to_create,expected_computed",
    [
        (
            PROCESSING_GRAPH_TWO_STEPS,
            [],
            [ARTIFACT_DA, ARTIFACT_DB],
        ),
        (
            PROCESSING_GRAPH_GENEALOGY,
            # DB has no parent: its job is created. DC waits for DA (and DB), DD for DB and DC.
            [ARTIFACT_DB],
            [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD],
        ),
        (
            PROCESSING_GRAPH_PARALLEL,
            [],
            [ARTIFACT_DA, ARTIFACT_DG, ARTIFACT_DH, ARTIFACT_DI],
        ),
    ],
)
def test_children_wait_for_the_waiting_job_of_the_parent(
    processing_graph: ProcessingGraph, expected_jobs_to_create: list[str], expected_computed: list[str]
) -> None:
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DA)])

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"up_to_date": []},
        queue_status={"in_process": [ARTIFACT_DA]},
        tasks=[],
        jobs_to_create=expected_jobs_to_create,
    )
    dataset_backfill_plan.run()

    # the workers process the jobs: when a job finishes, it creates the jobs of its children, until the end of the chain
    process_all_jobs(processing_graph=processing_graph)

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=processing_graph)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={
            "cache_has_different_git_revision": [],
            "cache_is_outdated_by_parent": [],
            "cache_is_empty": [],
            "cache_is_error_to_retry": [],
            "cache_is_job_runner_obsolete": [],
            "up_to_date": expected_computed,
        },
        queue_status={"in_process": []},
        tasks=[],
    )


@pytest.mark.parametrize(
    "started,expected_tasks,expected_jobs_to_create",
    [
        # the parent is computed again, for example by a force-refresh: the started job is listed, but
        # DeleteWaitingJobs only deletes the waiting jobs, and the job of the parent will create the job of the child
        (True, ["DeleteWaitingJobs,1"], []),
        # the plan deletes the waiting job of an up-to-date parent: the child must not wait for it
        (False, ["DeleteWaitingJobs,1"], [ARTIFACT_DB]),
    ],
)
def test_child_of_an_up_to_date_parent_with_a_pending_job(
    started: bool, expected_tasks: list[str], expected_jobs_to_create: list[str]
) -> None:
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DA)])
    if started:
        Queue().start_job()

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"cache_is_empty": [ARTIFACT_DB], "up_to_date": [ARTIFACT_DA]},
        queue_status={"in_process": [ARTIFACT_DA]},
        tasks=expected_tasks,
        jobs_to_create=expected_jobs_to_create,
    )


def test_valid_pending_job_of_a_child_is_kept_while_the_parent_is_pending() -> None:
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DA)])
    Queue().create_jobs([artifact_id_to_job_info(ARTIFACT_DB)])

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"cache_is_empty": [ARTIFACT_DA, ARTIFACT_DB]},
        queue_status={"in_process": [ARTIFACT_DA, ARTIFACT_DB]},
        tasks=[],
    )


def test_child_of_a_parent_with_a_non_retryable_error_gets_a_job() -> None:
    # the parent will not be computed again: the child must get its job, to cache the error of its parent
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME, error_code="NonRetryableError")

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"cache_is_error_to_retry": [], "cache_is_empty": [ARTIFACT_DB], "up_to_date": [ARTIFACT_DA]},
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=[ARTIFACT_DB],
    )


def test_child_waits_for_the_retry_of_its_parent() -> None:
    # the child has the error PreviousStepStillProcessingError, and the parent has not been computed yet: only the
    # parent is computed, and its job creates the job of the child when it finishes
    put_cache(
        step=STEP_DB,
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        error_code=PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE,
    )

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"cache_is_empty": [ARTIFACT_DA], "cache_is_error_to_retry": [ARTIFACT_DB]},
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=[ARTIFACT_DA],
    )
    dataset_backfill_plan.run()

    assert process_next_job(processing_graph=PROCESSING_GRAPH_TWO_STEPS)["type"] == STEP_DA
    assert process_next_job(processing_graph=PROCESSING_GRAPH_TWO_STEPS)["type"] == STEP_DB
    assert_dataset_backfill_plan(
        dataset_backfill_plan=get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS),
        cache_status={"up_to_date": [ARTIFACT_DA, ARTIFACT_DB]},
        queue_status={"in_process": []},
        tasks=[],
    )


def test_child_is_retried_when_its_parent_was_computed_before_its_error() -> None:
    # the parent finished while the child was running: the parent is older than the error of the child, and its job
    # did not create a new job for the child
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)
    put_cache(
        step=STEP_DB,
        dataset=DATASET_NAME,
        revision=REVISION_NAME,
        error_code=PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE,
    )

    assert_dataset_backfill_plan(
        dataset_backfill_plan=get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_TWO_STEPS),
        cache_status={"cache_is_error_to_retry": [ARTIFACT_DB], "up_to_date": [ARTIFACT_DA]},
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=[ARTIFACT_DB],
    )


def test_grandchild_waits_for_its_parent_with_the_same_error() -> None:
    # PROCESSING_GRAPH_GENEALOGY: DC is the child of DA and DB, DD is the child of DB and DC
    put_cache(step=STEP_DA, dataset=DATASET_NAME, revision=REVISION_NAME)
    put_cache(step=STEP_DB, dataset=DATASET_NAME, revision=REVISION_NAME)
    for step in [STEP_DC, STEP_DD]:
        put_cache(
            step=step,
            dataset=DATASET_NAME,
            revision=REVISION_NAME,
            error_code=PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE,
        )

    dataset_backfill_plan = get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_GENEALOGY)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=dataset_backfill_plan,
        cache_status={"cache_is_error_to_retry": [ARTIFACT_DC, ARTIFACT_DD], "up_to_date": [ARTIFACT_DA, ARTIFACT_DB]},
        queue_status={"in_process": []},
        tasks=[],
        jobs_to_create=[ARTIFACT_DC],
    )
    dataset_backfill_plan.run()

    process_all_jobs(processing_graph=PROCESSING_GRAPH_GENEALOGY)
    assert_dataset_backfill_plan(
        dataset_backfill_plan=get_dataset_backfill_plan(processing_graph=PROCESSING_GRAPH_GENEALOGY),
        cache_status={"up_to_date": [ARTIFACT_DA, ARTIFACT_DB, ARTIFACT_DC, ARTIFACT_DD]},
        queue_status={"in_process": []},
        tasks=[],
    )
