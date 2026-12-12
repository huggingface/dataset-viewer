# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import logging
import time
from http import HTTPStatus
from typing import Any, Optional
from unittest.mock import patch

import pytest
from huggingface_hub.hf_api import DatasetInfo
from libcommon.dtos import Priority
from libcommon.exceptions import (
    DatasetInBlockListError,
    NotSupportedDisabledRepositoryError,
    NotSupportedDisabledViewerError,
    NotSupportedPrivateRepositoryError,
)
from libcommon.operations import EntityInfo
from libcommon.queue.jobs import JobDocument, Queue
from libcommon.simple_cache import upsert_response
from pytest import raises

from libapi import utils
from libapi.exceptions import DownloadIndexError, ResponseNotFoundError, ResponseNotReadyError
from libapi.utils import (
    get_cache_entry_from_step,
    get_json_api_error_response,
    get_json_error_response,
    promote_jobs_on_demand,
)


def test_get_cache_entry_from_step(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    kind = "config-split-names"

    upsert_response(
        kind=kind,
        dataset=dataset,
        dataset_git_revision=revision,
        config=config,
        content={},
        http_status=HTTPStatus.OK,
    )

    # success result is returned
    result = get_cache_entry_from_step(
        processing_step_name=kind,
        dataset=dataset,
        config=config,
        split=None,
        hf_endpoint=hf_endpoint,
        blocked_datasets=[],
    )
    assert result
    assert result["http_status"] == HTTPStatus.OK


def test_get_cache_entry_from_step_error(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    kind = "config-split-names"

    upsert_response(
        kind=kind,
        dataset=dataset,
        dataset_git_revision=revision,
        config=config,
        content={},
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
    )

    # error result
    result = get_cache_entry_from_step(
        processing_step_name=kind,
        dataset=dataset,
        config=config,
        split=None,
        hf_endpoint=hf_endpoint,
        blocked_datasets=[],
    )
    assert result
    assert result["http_status"] == HTTPStatus.INTERNAL_SERVER_ERROR
    assert result["error_code"] is None


def test_get_cache_entry_from_step_no_cache(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    no_cache = "config-is-valid"

    with patch(
        "libcommon.operations.get_dataset_info",
        return_value=DatasetInfo(id=dataset, sha=revision, private=False, downloads=0, likes=0, tags=[]),
    ):
        # ^ the dataset does not exist on the Hub, we don't want to raise an issue here

        # if the dataset is not blocked and no cache exists, ResponseNotReadyError is raised
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_disabled_viewer(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    no_cache = "config-is-valid"

    with patch(
        "libcommon.operations.get_dataset_info",
        return_value=DatasetInfo(
            id=dataset, sha=revision, private=False, downloads=0, likes=0, tags=[], card_data={"viewer": False}
        ),
    ):
        # ^ the dataset does not exist on the Hub, we don't want to raise an issue here

        with raises(NotSupportedDisabledViewerError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_disabled(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    no_cache = "config-is-valid"

    with patch(
        "libcommon.operations.get_dataset_info",
        return_value=DatasetInfo(
            id=dataset, sha=revision, private=False, downloads=0, likes=0, tags=[], disabled=True
        ),
    ):
        # ^ the dataset does not exist on the Hub, we don't want to raise an issue here
        # we set the dataset as disabled

        with raises(NotSupportedDisabledRepositoryError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_private(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"
    author = "author"

    no_cache = "config-is-valid"

    with (
        patch(
            "libcommon.operations.get_dataset_info",
            return_value=DatasetInfo(
                id=dataset, sha=revision, private=True, downloads=0, likes=0, tags=[], author=author
            ),
        ),
        patch("libcommon.operations.get_entity_info", return_value=EntityInfo(isPro=False, isEnterprise=False)),
    ):
        # ^ the dataset and the author do not exist on the Hub, we don't want to raise an issue here
        with raises(NotSupportedPrivateRepositoryError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_private_pro(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"
    author = "author"

    no_cache = "config-is-valid"

    with (
        patch(
            "libcommon.operations.get_dataset_info",
            return_value=DatasetInfo(
                id=dataset, sha=revision, private=True, downloads=0, likes=0, tags=[], author=author
            ),
        ),
        patch("libcommon.operations.get_entity_info", return_value=EntityInfo(isPro=True, isEnterprise=False)),
    ):
        # ^ the dataset and the author do not exist on the Hub, we don't want to raise an issue here
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_private_enterprise(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"
    author = "author"

    no_cache = "config-is-valid"

    with (
        patch(
            "libcommon.operations.get_dataset_info",
            return_value=DatasetInfo(
                id=dataset, sha=revision, private=True, downloads=0, likes=0, tags=[], author=author
            ),
        ),
        patch("libcommon.operations.get_entity_info", return_value=EntityInfo(isPro=False, plan="enterprise")),
    ):
        # ^ the dataset and the author do not exist on the Hub, we don't want to raise an issue here
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )


def test_get_cache_entry_from_step_no_cache_blocked(hf_endpoint: str) -> None:
    dataset = "dataset"
    revision = "revision"
    config = "config"

    no_cache = "config-is-valid"

    with patch(
        "libcommon.operations.get_dataset_info",
        return_value=DatasetInfo(id=dataset, sha=revision, private=False, downloads=0, likes=0, tags=[]),
    ):
        # ^ the dataset does not exist on the Hub, we don't want to raise an issue here

        # error result is returned if the dataset is blocked and no cache exists
        with raises(DatasetInBlockListError):
            get_cache_entry_from_step(
                processing_step_name=no_cache,
                dataset=dataset,
                config=config,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[dataset],
            )


def test_get_cache_entry_from_step_no_cache_no_backfill(hf_endpoint: str) -> None:
    with patch("libapi.utils.update_dataset") as update_dataset:
        with raises(ResponseNotFoundError):
            get_cache_entry_from_step(
                processing_step_name="dataset-split-names",
                dataset="CyberHarem/dataset",
                config=None,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )
        update_dataset.assert_not_called()


def test_get_cache_entry_from_step_no_cache_no_backfill_with_pending_jobs(hf_endpoint: str) -> None:
    with (
        patch("libapi.utils.has_pending_ancestor_jobs", return_value=True),
        patch("libapi.utils.promote_jobs_on_demand"),
        patch("libapi.utils.update_dataset") as update_dataset,
    ):
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name="dataset-split-names",
                dataset="CyberHarem/dataset",
                config=None,
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )
        update_dataset.assert_not_called()


def test_not_ready_response_is_a_503_with_retry_after() -> None:
    response = get_json_api_error_response(ResponseNotReadyError("the dataset index is loading"))
    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert response.headers["Retry-After"] == "10"
    assert response.headers["X-Error-Code"] == "ResponseNotReady"
    assert response.headers["Cache-Control"] == "no-store"


def test_the_cause_of_a_500_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    try:
        try:
            raise OSError("the disk is full")
        except OSError as err:
            raise DownloadIndexError("Cannot download the index.", err) from err
    except DownloadIndexError as error:
        with caplog.at_level(logging.ERROR):
            response = get_json_api_error_response(error)
            get_json_api_error_response(ResponseNotReadyError("the dataset index is loading"))
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    [record] = caplog.records
    assert record.getMessage() == "DownloadIndexError: Cannot download the index."
    assert "OSError: the disk is full" in caplog.text


@pytest.mark.parametrize(
    "content,expected_priority",
    [
        # the config that got the priority failed, and no config has split names: someone waits for a pending one
        (
            {
                "splits": [],
                "pending": [{"dataset": "dataset", "config": "config2"}],
                "failed": [{"dataset": "dataset", "config": "config1", "error": {}}],
            },
            Priority.HIGH,
        ),
        # the config that got the priority still runs: the other pending ones stay as they are
        ({"splits": [], "pending": [{"dataset": "dataset", "config": "config2"}], "failed": []}, Priority.LOW),
        # the Hub shows a config that has split names, and lists the pending ones without asking for them
        (
            {
                "splits": [{"dataset": "dataset", "config": "config1", "split": "train"}],
                "pending": [{"dataset": "dataset", "config": "config2"}],
                "failed": [],
            },
            Priority.NORMAL,
        ),
        # all the configs are done
        (
            {"splits": [], "pending": [], "failed": [{"dataset": "dataset", "config": "config1", "error": {}}]},
            Priority.LOW,
        ),
    ],
)
def test_get_cache_entry_from_step_split_names_without_splits_promotes_preview_jobs(
    hf_endpoint: str, content: dict[str, Any], expected_priority: Priority
) -> None:
    dataset = "dataset"
    revision = "revision"
    upsert_response(
        kind="dataset-split-names",
        dataset=dataset,
        dataset_git_revision=revision,
        content=content,
        http_status=HTTPStatus.OK,
    )
    Queue().add_job(
        job_type="config-split-names",
        dataset=dataset,
        revision=revision,
        config="config2",
        difficulty=50,
        priority=Priority.LOW,
    )

    with (
        patch.object(utils, "_promotion_tries", set()),
        patch.object(utils, "_promotion_window_start", time.monotonic()),
    ):
        cache_entry = get_cache_entry_from_step(
            processing_step_name="dataset-split-names",
            dataset=dataset,
            config=None,
            split=None,
            hf_endpoint=hf_endpoint,
            blocked_datasets=[],
        )

    assert cache_entry["content"] == content
    [job] = JobDocument.objects(dataset=dataset, type="config-split-names")
    assert job.priority == expected_priority


def test_get_cache_entry_from_step_pending_promotes_preview_jobs(hf_endpoint: str) -> None:
    revision = "revision"
    datasets = [f"dataset{i}" for i in range(3)]
    queue = Queue()
    for dataset in datasets:
        upsert_response(
            kind="dataset-init", dataset=dataset, dataset_git_revision=revision, content={}, http_status=HTTPStatus.OK
        )
        for job_type in ["dataset-config-names", "config-parquet-and-info"]:
            queue.add_job(
                job_type=job_type, dataset=dataset, revision=revision, difficulty=50, priority=Priority.NORMAL
            )

    def priorities(dataset: str) -> dict[str, Priority]:
        return {job.type: job.priority for job in JobDocument.objects(dataset=dataset)}

    def request(dataset: str) -> None:
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name="split-first-rows",
                dataset=dataset,
                config="config",
                split="split",
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )

    with (
        patch.object(utils, "_promotion_tries", set()),
        patch.object(utils, "_promotion_window_start", time.monotonic()),
        patch.object(utils, "_num_promotions", 0),
        patch.object(utils, "MAX_PROMOTIONS_PER_MINUTE", 2),
    ):
        for dataset in datasets:
            request(dataset)
        # only the preview job is promoted
        assert priorities("dataset0") == {
            "dataset-config-names": Priority.HIGH,
            "config-parquet-and-info": Priority.NORMAL,
        }
        assert priorities("dataset1")["dataset-config-names"] == Priority.HIGH
        # the third dataset is over the per-minute limit
        assert priorities("dataset2")["dataset-config-names"] == Priority.NORMAL


def test_get_cache_entry_from_step_pending_promotes_the_jobs_of_the_config(hf_endpoint: str) -> None:
    dataset, revision = "dataset", "revision"
    queue = Queue()
    for config in ["config1", "config2"]:
        for job_type in ["config-parquet-and-info", "config-info"]:
            queue.add_job(
                job_type=job_type,
                dataset=dataset,
                revision=revision,
                config=config,
                difficulty=50,
                priority=Priority.LOW,
            )

    with (
        patch.object(utils, "_promotion_tries", set()),
        patch.object(utils, "_promotion_window_start", time.monotonic()),
        patch.object(utils, "_num_promotions", 0),
    ):
        with raises(ResponseNotReadyError):
            get_cache_entry_from_step(
                processing_step_name="config-parquet-metadata",
                dataset=dataset,
                config="config2",
                split=None,
                hf_endpoint=hf_endpoint,
                blocked_datasets=[],
            )

    priorities = {(job.type, job.config): job.priority for job in JobDocument.objects(dataset=dataset)}
    # only the jobs of the asked config that lead to the asked step
    assert priorities == {
        ("config-parquet-and-info", "config1"): Priority.LOW,
        ("config-info", "config1"): Priority.LOW,
        ("config-parquet-and-info", "config2"): Priority.NORMAL,
        ("config-info", "config2"): Priority.LOW,
    }


def test_promote_jobs_on_demand_counts_only_the_datasets_with_promoted_jobs() -> None:
    revision = "revision"
    queue = Queue()
    queue.add_job(job_type="config-parquet-and-info", dataset="nothing_to_promote", revision=revision, difficulty=50)
    queue.add_job(job_type="dataset-config-names", dataset="dataset", revision=revision, difficulty=50)

    with (
        patch.object(utils, "_promotion_tries", set()),
        patch.object(utils, "_promotion_window_start", time.monotonic()),
        patch.object(utils, "_num_promotions", 0),
        patch.object(utils, "MAX_PROMOTIONS_PER_MINUTE", 1),
    ):
        promote_jobs_on_demand(dataset="nothing_to_promote", processing_step_name="dataset-split-names")
        promote_jobs_on_demand(dataset="dataset", processing_step_name="dataset-split-names")

    [job] = JobDocument.objects(dataset="dataset")
    assert job.priority == Priority.HIGH


@pytest.mark.parametrize(
    "error_code,expected_status",
    [
        ("EmptyDatasetError", HTTPStatus.NOT_IMPLEMENTED),
        ("DataFilesNotFoundError", HTTPStatus.NOT_IMPLEMENTED),
        ("StreamingRowsError", HTTPStatus.NOT_IMPLEMENTED),
        ("FeaturesError", HTTPStatus.NOT_IMPLEMENTED),
        ("RowsPostProcessingError", HTTPStatus.NOT_IMPLEMENTED),
        ("PreviousStepStillProcessingError", HTTPStatus.SERVICE_UNAVAILABLE),
        ("UnexpectedError", HTTPStatus.INTERNAL_SERVER_ERROR),
        (None, HTTPStatus.INTERNAL_SERVER_ERROR),
    ],
)
def test_cached_500_error_is_served_with_the_status_of_its_error_code(
    error_code: Optional[str], expected_status: HTTPStatus
) -> None:
    content = {"error": "The dataset is empty."}
    response = get_json_error_response(
        content=content, status_code=HTTPStatus.INTERNAL_SERVER_ERROR, error_code=error_code, max_age=10
    )
    assert response.status_code == expected_status
    assert response.headers.get("X-Error-Code") == error_code
    assert response.body == b'{"error":"The dataset is empty."}'
