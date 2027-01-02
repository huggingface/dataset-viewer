# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.
import errno
import io
import os
import zipfile
from collections.abc import Callable, Iterator, Mapping
from http import HTTPStatus
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Optional, TypedDict
from unittest.mock import patch

import datasets.builder
import datasets.config
import datasets.exceptions
import datasets.info
import fsspec
import httpx2
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests
import vortex
from datasets import Audio, Features, Image, Pdf, StreamingDownloadManager, Value, load_dataset, load_dataset_builder
from datasets.packaged_modules.generator.generator import (
    Generator as ParametrizedGeneratorBasedBuilder,
)
from datasets.utils.py_utils import asdict
from huggingface_hub import hf_file_system
from huggingface_hub._commit_api import CommitOperation, CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import HfApi
from libcommon.dtos import JobInfo, JobParams, Priority
from libcommon.exceptions import (
    CreateCommitError,
    DatasetGenerationError,
    FileSystemError,
    HfHubError,
    ParquetBrotliCompressionNotSupportedError,
    StorageQuotaExceededError,
    UnreadableParquetFileError,
)
from libcommon.queue.jobs import Queue
from libcommon.resources import CacheMongoResource, QueueMongoResource
from libcommon.simple_cache import upsert_response

from worker.config import AppConfig
from worker.dtos import CompleteJobResult
from worker.job_manager import JobManager
from worker.job_runners.config.parquet_and_info import (
    ConfigParquetAndInfoJobRunner,
    ParquetFile,
    _is_too_big_from_datasets,
    _is_too_big_from_hub,
    create_commits,
    disallow_embed_local_files,
    fill_builder_info,
    get_delete_operations,
    get_urlpaths_in_gen_kwargs,
    get_writer_batch_size_from_info,
    hf_file_system_reads_with_timeout,
    limit_parquet_writes,
    list_generated_parquet_files,
    parse_repo_filename,
    stream_convert_to_parquet,
    track_reads,
)
from worker.job_runners.dataset.config_names import DatasetConfigNamesJobRunner
from worker.resources import LibrariesResource

from ...constants import CI_HUB_ENDPOINT, CI_URL_TEMPLATE, CI_USER_TOKEN
from ...fixtures.hub import HubDatasetTest
from ..utils import REVISION_NAME

GetJobRunner = Callable[[str, str, AppConfig], ConfigParquetAndInfoJobRunner]
streaming_dl_manager = StreamingDownloadManager()


@pytest.fixture
def get_job_runner(
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
) -> GetJobRunner:
    def _get_job_runner(
        dataset: str,
        config: str,
        app_config: AppConfig,
    ) -> ConfigParquetAndInfoJobRunner:
        upsert_response(
            kind="dataset-config-names",
            dataset=dataset,
            dataset_git_revision=REVISION_NAME,
            content={"config_names": [{"dataset": dataset, "config": config}]},
            http_status=HTTPStatus.OK,
        )

        return ConfigParquetAndInfoJobRunner(
            job_info={
                "type": ConfigParquetAndInfoJobRunner.get_job_type(),
                "params": {
                    "dataset": dataset,
                    "revision": REVISION_NAME,
                    "config": config,
                    "split": None,
                },
                "job_id": "job_id",
                "priority": Priority.NORMAL,
                "difficulty": 50,
                "started_at": None,
            },
            app_config=app_config,
            hf_datasets_cache=libraries_resource.hf_datasets_cache,
        )

    return _get_job_runner


def assert_content_is_equal(content: Any, expected: Any) -> None:
    print(content)
    assert set(content) == {
        "parquet_files",
        "dataset_info",
        "estimated_dataset_info",
        "partial",
    }, f"keys: {set(content)}"
    assert content["parquet_files"] == expected["parquet_files"], f"parquet files: {content['parquet_files']}"
    assert len(content["dataset_info"]) == len(expected["dataset_info"]), (
        f"length of dataset_info: {content['dataset_info']}"
    )
    content_value = content["dataset_info"]
    expected_value = expected["dataset_info"]
    assert set(content_value.keys()) == set(expected_value.keys()), (
        f"keys of dataset_info: {set(content_value.keys())}"
    )
    for key in content_value.keys():
        if key != "download_checksums":
            assert content_value[key] == expected_value[key], f"content of dataset_info['{key}']: {content_value[key]}"
    if content["estimated_dataset_info"] is not None or expected["estimated_dataset_info"] is not None:
        assert len(content["estimated_dataset_info"]) == len(expected["estimated_dataset_info"]), (
            f"length of estimated_dataset_info: {content['estimated_dataset_info']}"
        )
        content_value = content["estimated_dataset_info"]
        expected_value = expected["estimated_dataset_info"]
        assert set(content_value.keys()) == set(expected_value.keys()), (
            f"keys of estimated_dataset_info: {set(content_value.keys())}"
        )
        for key in content_value.keys():
            if key != "download_checksums":
                assert content_value[key] == expected_value[key], (
                    f"content of estimated_dataset_info['{key}']: {content_value[key]}"
                )
    assert content["partial"] == expected["partial"], f"partial: {content['partial']}"


def test_compute(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_responses_public: HubDatasetTest,
) -> None:
    dataset = hub_responses_public["name"]
    config = hub_responses_public["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)
    job_runner.pre_compute()
    response = list(job_runner.compute())[0]
    job_runner.post_compute()
    assert response
    content = response.content
    assert content
    assert len(content["parquet_files"]) == 1
    assert_content_is_equal(content, hub_responses_public["parquet_and_info_response"])


def generation_error_from(cause: Exception) -> datasets.exceptions.DatasetGenerationError:
    try:
        raise datasets.exceptions.DatasetGenerationError("An error occurred while generating the dataset") from cause
    except datasets.exceptions.DatasetGenerationError as err:
        return err


@pytest.mark.parametrize(
    "error,expected_error",
    [
        # the worker errors are not cached as a DatasetGenerationError (501, a dataset problem)
        (generation_error_from(OSError(errno.ENOSPC, "No space left on device")), OSError),
        (generation_error_from(MemoryError()), MemoryError),
        (generation_error_from(ValueError("bad row")), DatasetGenerationError),
        (generation_error_from(requests.exceptions.ReadTimeout("Read timed out")), HfHubError),
        # the builders of the data files formats raise plain errors before the generation of the examples
        (ValueError("The TAR archives of the dataset should be in WebDataset format"), DatasetGenerationError),
        # the job manager caches the other network errors as HfHubError
        (
            requests.exceptions.ConnectionError("Failed to resolve 'huggingface.co'"),
            requests.exceptions.ConnectionError,
        ),
    ],
)
def test_compute_classifies_the_conversion_errors(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_responses_public: HubDatasetTest,
    error: Exception,
    expected_error: type[Exception],
) -> None:
    dataset = hub_responses_public["name"]
    config = hub_responses_public["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)

    job_runner.pre_compute()
    with (
        patch("worker.job_runners.config.parquet_and_info.copy_parquet_files", side_effect=error),
        patch("worker.job_runners.config.parquet_and_info.stream_convert_to_parquet", side_effect=error),
        pytest.raises(expected_error),
    ):
        list(job_runner.compute())
    job_runner.post_compute()


@pytest.mark.parametrize(
    "error,expected_error",
    [
        (pa.ArrowInvalid("Parquet magic bytes not found in footer"), UnreadableParquetFileError),
        (ValueError("Feature type 'Foo' not found."), UnreadableParquetFileError),
        (MemoryError(), FileSystemError),
        (PermissionError("Permission denied"), FileSystemError),
    ],
)
def test_fill_builder_info_classifies_the_read_errors(
    app_config: AppConfig,
    two_parquet_files_paths: list[str],
    error: Exception,
    expected_error: type[Exception],
    tmp_path: Path,
) -> None:
    builder = load_dataset_builder(
        "parquet",
        data_files={"train": two_parquet_files_paths},
        cache_dir=str(tmp_path / "test_fill_builder_info_errors"),
    )

    with (
        patch(
            "worker.job_runners.config.parquet_and_info.retry_get_features_num_examples_size_and_num_bytes",
            side_effect=error,
        ),
        pytest.raises(expected_error),
    ):
        fill_builder_info(builder, hf_endpoint=app_config.common.hf_endpoint, hf_token=None)


@pytest.mark.parametrize(
    "name,expected",
    [("public", False), ("big", True)],
)
def test__is_too_big_from_hub(
    hub_public_csv: str,
    hub_public_big: str,
    name: str,
    expected: bool,
    app_config: AppConfig,
) -> None:
    dataset = hub_public_csv if name == "public" else hub_public_big
    dataset_info = HfApi(endpoint=app_config.common.hf_endpoint, token=app_config.common.hf_token).dataset_info(
        repo_id=dataset, revision="main", files_metadata=True
    )
    assert (
        _is_too_big_from_hub(
            dataset_info=dataset_info, max_dataset_size_bytes=app_config.parquet_and_info.max_dataset_size_bytes
        )
        == expected
    )


@pytest.mark.parametrize(
    "name,expected",
    [("public", False), ("big", True)],
)
def test__is_too_big_from_datasets(
    hub_public_csv: str,
    hub_public_big: str,
    name: str,
    expected: bool,
    app_config: AppConfig,
) -> None:
    dataset = hub_public_csv if name == "public" else hub_public_big
    builder = load_dataset_builder(dataset)
    assert (
        _is_too_big_from_datasets(
            info=builder.info,
            max_dataset_size_bytes=app_config.parquet_and_info.max_dataset_size_bytes,
        )
        == expected
    )


def test_supported_if_big_parquet(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_responses_big: HubDatasetTest,
) -> None:
    # Not in the list of supported datasets and bigger than the maximum size
    # but still supported since it's made of parquet files
    # dataset = hub_public_big
    dataset = hub_responses_big["name"]
    config = hub_responses_big["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)
    job_runner.pre_compute()
    response = list(job_runner.compute())[0]
    job_runner.post_compute()
    assert response
    content = response.content
    assert content
    assert len(content["parquet_files"]) == 1
    assert_content_is_equal(content, hub_responses_big["parquet_and_info_response"])


def test_brotli_parquet_is_refused(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_public_brotli_parquet: str,
) -> None:
    dataset = hub_public_brotli_parquet
    job_runner = get_job_runner(dataset, "default", app_config)
    job_runner.pre_compute()
    with pytest.raises(ParquetBrotliCompressionNotSupportedError):
        list(job_runner.compute())
    job_runner.post_compute()
    hf_api = HfApi(endpoint=CI_HUB_ENDPOINT, token=CI_USER_TOKEN)
    assert not hf_api.list_repo_refs(dataset, repo_type="dataset").converts


def test_partially_converted_if_big_non_parquet(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_responses_big_csv: HubDatasetTest,
) -> None:
    # Not in the list of supported datasets and bigger than the maximum size
    # dataset = hub_public_big_csv
    dataset = hub_responses_big_csv["name"]
    config = hub_responses_big_csv["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)
    from datasets.packaged_modules.csv.csv import CsvConfig

    # Set a small chunk size to yield more than one Arrow Table in _generate_tables
    # to be able to stop the generation mid-way.
    job_runner.pre_compute()
    with patch.object(CsvConfig, "pd_read_csv_kwargs", {"chunksize": 10}):
        response = list(job_runner.compute())[0]
    job_runner.post_compute()
    assert response
    content = response.content
    assert content
    assert len(content["parquet_files"]) == 1
    assert_content_is_equal(content, hub_responses_big_csv["parquet_and_info_response"])
    # dataset is partially generated
    assert content["parquet_files"][0]["size"] < app_config.parquet_and_info.max_dataset_size_bytes
    assert content["parquet_files"][0]["url"].endswith("/partial-train/0000.parquet")


def test_supported_if_gated(
    app_config: AppConfig,
    get_job_runner: GetJobRunner,
    hub_responses_gated: HubDatasetTest,
) -> None:
    # Access must be granted
    dataset = hub_responses_gated["name"]
    config = hub_responses_gated["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)
    job_runner.pre_compute()
    response = list(job_runner.compute())[0]
    job_runner.post_compute()
    assert response
    assert response.content


@pytest.mark.parametrize(
    "name",
    ["public", "audio", "gated", "private"],
)
def test_compute_splits_response_simple_csv_ok(
    hub_responses_public: HubDatasetTest,
    hub_responses_audio: HubDatasetTest,
    hub_responses_gated: HubDatasetTest,
    hub_responses_private: HubDatasetTest,
    get_job_runner: GetJobRunner,
    name: str,
    app_config: AppConfig,
    data_df: pd.DataFrame,
) -> None:
    hub_datasets = {
        "public": hub_responses_public,
        "audio": hub_responses_audio,
        "gated": hub_responses_gated,
        "private": hub_responses_private,
        # ^ private dataset can now be accessed as well. The control is not done in the workers anymore.
    }
    dataset = hub_datasets[name]["name"]
    config = hub_datasets[name]["config_names_response"]["config_names"][0]["config"]
    expected_parquet_and_info_response = hub_datasets[name]["parquet_and_info_response"]
    job_runner = get_job_runner(dataset, config, app_config)
    job_runner.pre_compute()
    result = list(job_runner.compute())[0].content
    job_runner.post_compute()
    assert_content_is_equal(result, expected_parquet_and_info_response)

    # download the parquet file and check that it is valid
    if name == "audio":
        return

    if name == "public":
        df = pd.read_parquet(result["parquet_files"][0]["url"], engine="auto")
    else:
        # in all these cases, the parquet files are not accessible without a token
        with pytest.raises(Exception):
            pd.read_parquet(result["parquet_files"][0]["url"], engine="auto")
        r = requests.get(
            result["parquet_files"][0]["url"], headers={"Authorization": f"Bearer {app_config.common.hf_token}"}
        )
        assert r.status_code == HTTPStatus.OK, r.text
        df = pd.read_parquet(io.BytesIO(r.content), engine="auto")
    assert df.equals(data_df), df


@pytest.mark.parametrize(
    "upstream_status,upstream_content,exception_name",
    [
        (HTTPStatus.NOT_FOUND, {"error": "error"}, "CachedArtifactError"),
        (HTTPStatus.OK, {"not_config_names": "wrong_format"}, "PreviousStepFormatError"),
        (HTTPStatus.OK, {"config_names": "not a list"}, "PreviousStepFormatError"),
    ],
)
def test_previous_step_error(
    get_job_runner: GetJobRunner,
    upstream_status: HTTPStatus,
    upstream_content: Any,
    exception_name: str,
    hub_responses_public: HubDatasetTest,
    app_config: AppConfig,
) -> None:
    dataset = hub_responses_public["name"]
    config = hub_responses_public["config_names_response"]["config_names"][0]["config"]
    job_runner = get_job_runner(dataset, config, app_config)
    upsert_response(
        "dataset-config-names",
        dataset=dataset,
        dataset_git_revision=REVISION_NAME,
        http_status=upstream_status,
        content=upstream_content,
    )
    job_runner.pre_compute()
    with pytest.raises(Exception) as exc_info:
        list(job_runner.compute())
    job_runner.post_compute()
    assert exc_info.typename == exception_name


@pytest.mark.parametrize(
    "filename,split,config,raises",
    [
        ("config/split/0000.parquet", "split", "config", False),
        ("config/split.with.dots/0000.parquet", "split.with.dots", "config", False),
        ("config/partial-split/0000.parquet", "split", "config", False),
        ("config/partial-split.with.dots/0000.parquet", "split.with.dots", "config", False),
        ("config/partial-toomanyzeros/00000.parquet", "toomanyzeros", "config", True),
        ("config/builder-split.parquet", "split", "config", True),
        ("plain_text/train/0000.parquet", "train", "plain_text", False),
        ("plain_text/train/0001.parquet", "train", "plain_text", False),
    ],
)
def test_parse_repo_filename(filename: str, split: str, config: str, raises: bool) -> None:
    if raises:
        with pytest.raises(Exception):
            parse_repo_filename(filename)
    else:
        assert parse_repo_filename(filename) == (config, split)


@pytest.mark.parametrize(
    "ds_info, has_big_chunks",
    [
        (datasets.info.DatasetInfo(), False),
        (datasets.info.DatasetInfo(features=Features({"text": Value("string")})), False),
        (datasets.info.DatasetInfo(features=Features({"image": Image()})), True),
        (datasets.info.DatasetInfo(features=Features({"audio": Audio()})), True),
        (datasets.info.DatasetInfo(features=Features({"pdf": Pdf()})), True),
        (datasets.info.DatasetInfo(features=Features({"nested": [{"image": Image()}]})), True),
        (datasets.info.DatasetInfo(features=Features({"blob": Value("binary")})), True),
    ],
)
def test_get_writer_batch_size_from_info(ds_info: datasets.info.DatasetInfo, has_big_chunks: bool) -> None:
    assert get_writer_batch_size_from_info(ds_info) == (100 if has_big_chunks else None)


@pytest.mark.parametrize(
    "max_operations_per_commit,use_parent_commit,expected_num_commits",
    [(2, False, 1), (1, False, 2), (2, True, 1), (1, True, 2)],
)
def test_create_commits(
    hub_public_empty_2: str, max_operations_per_commit: int, use_parent_commit: bool, expected_num_commits: int
) -> None:
    NUM_FILES = 2
    repo_id = hub_public_empty_2
    hf_api = HfApi(endpoint=CI_HUB_ENDPOINT, token=CI_USER_TOKEN)
    if use_parent_commit:
        target_dataset_info = hf_api.dataset_info(repo_id=repo_id, files_metadata=False)
        parent_commit = target_dataset_info.sha
    else:
        parent_commit = None
    directory = f".test_create_commits_{max_operations_per_commit}_{use_parent_commit}"
    operations: list[CommitOperation] = [
        CommitOperationAdd(path_in_repo=f"{directory}/file{i}.txt", path_or_fileobj=f"content{i}".encode("UTF-8"))
        for i in range(NUM_FILES)
    ]
    commit_infos = create_commits(
        hf_api=hf_api,
        repo_id=repo_id,
        operations=operations,
        commit_message="test",
        max_operations_per_commit=max_operations_per_commit,
        parent_commit=parent_commit,
    )
    assert len(commit_infos) == expected_num_commits
    # check that the files were created
    filenames = hf_api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    for i in range(NUM_FILES):
        assert f"{directory}/file{i}.txt" in filenames


@pytest.mark.parametrize(
    "status_code,expected_error",
    [(HTTPStatus.FORBIDDEN, StorageQuotaExceededError), (HTTPStatus.INTERNAL_SERVER_ERROR, CreateCommitError)],
)
def test_create_commits_raises_on_the_storage_quota(status_code: int, expected_error: type[Exception]) -> None:
    request = httpx2.Request("POST", "https://huggingface.co/datasets/dataset.git/info/lfs/objects/batch")
    error = HfHubHTTPError(
        "You have exceeded your public storage space.", response=httpx2.Response(status_code, request=request)
    )
    with (
        patch("worker.job_runners.config.parquet_and_info.HF_HUB_HTTP_ERROR_RETRY_SLEEPS", [0]),
        patch.object(HfApi, "create_commit", side_effect=error),
        pytest.raises(expected_error),
    ):
        create_commits(
            hf_api=HfApi(endpoint=CI_HUB_ENDPOINT, token=CI_USER_TOKEN),
            repo_id="dataset",
            operations=[CommitOperationAdd(path_in_repo="file.txt", path_or_fileobj=b"content")],
            commit_message="test",
        )


GetDatasetConfigNamesJobRunner = Callable[[str, AppConfig], DatasetConfigNamesJobRunner]


@pytest.fixture
def get_dataset_config_names_job_runner(
    libraries_resource: LibrariesResource,
    cache_mongo_resource: CacheMongoResource,
    queue_mongo_resource: QueueMongoResource,
) -> GetDatasetConfigNamesJobRunner:
    def _get_job_runner(
        dataset: str,
        app_config: AppConfig,
    ) -> DatasetConfigNamesJobRunner:
        return DatasetConfigNamesJobRunner(
            job_info={
                "type": DatasetConfigNamesJobRunner.get_job_type(),
                "params": {
                    "dataset": dataset,
                    "revision": REVISION_NAME,
                    "config": None,
                    "split": None,
                },
                "job_id": "job_id",
                "priority": Priority.NORMAL,
                "difficulty": 50,
                "started_at": None,
            },
            app_config=app_config,
            hf_datasets_cache=libraries_resource.hf_datasets_cache,
        )

    return _get_job_runner


class JobRunnerArgs(TypedDict):
    dataset: str
    revision: str
    config: str
    app_config: AppConfig
    tmp_path: Path


def launch_job_runner(job_runner_args: JobRunnerArgs) -> CompleteJobResult:
    from libcommon.resources import CacheMongoResource, QueueMongoResource

    config = job_runner_args["config"]
    dataset = job_runner_args["dataset"]
    revision = job_runner_args["revision"]
    app_config = job_runner_args["app_config"]
    tmp_path = job_runner_args["tmp_path"]
    # the queue connection is required by the git branch lock, and a pool worker only inherits it
    # from the parent process when it is forked
    with (
        CacheMongoResource(database=app_config.cache.mongo_database, host=app_config.cache.mongo_url),
        QueueMongoResource(database=app_config.queue.mongo_database, host=app_config.queue.mongo_url),
    ):
        job_runner = ConfigParquetAndInfoJobRunner(
            job_info=JobInfo(
                job_id=f"job_{config}",
                type="config-parquet-and-info",
                params=JobParams(dataset=dataset, revision=revision, config=config, split=None),
                priority=Priority.NORMAL,
                difficulty=50,
                started_at=None,
            ),
            app_config=app_config,
            hf_datasets_cache=tmp_path,
        )
        job_runner.pre_compute()
        result = list(job_runner.compute())[0]
        job_runner.post_compute()
        return result


def set_hub_ci_env() -> None:
    import os

    import datasets.config
    import huggingface_hub.constants

    os.environ["HF_ENDPOINT"] = CI_HUB_ENDPOINT
    datasets.config.HF_ENDPOINT = CI_HUB_ENDPOINT
    huggingface_hub.constants.ENDPOINT = CI_HUB_ENDPOINT
    # huggingface_hub builds this template from the endpoint at import time, so it still points to
    # prod in a child process that did not inherit the monkeypatches from `monkeypatch_session`
    huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE = CI_URL_TEMPLATE


def test_concurrency(
    hub_public_n_configs: str,
    app_config: AppConfig,
    tmp_path: Path,
    get_dataset_config_names_job_runner: GetDatasetConfigNamesJobRunner,
    queue_mongo_resource: QueueMongoResource,
    cache_mongo_resource: CacheMongoResource,
) -> None:
    """
    Test that multiple job runners (to compute config-parquet-and-info) can run in parallel,
    without having conflicts when sending commits to the Hub.
    For this test, we need a lot of configs for the same dataset (say 20) and one job runner for each.
    Ideally we would try for both quick and slow jobs.
    """
    repo_id = hub_public_n_configs
    hf_api = HfApi(endpoint=CI_HUB_ENDPOINT, token=CI_USER_TOKEN)
    revision = hf_api.dataset_info(repo_id=repo_id, files_metadata=False).sha
    if revision is None:
        raise ValueError(f"Could not find revision for dataset {repo_id}")

    # fill the cache for the step dataset-config-names, required by the job_runner
    # it's a lot of code 😅
    job_info = JobInfo(
        job_id="not_used",
        type="dataset-config-names",
        params=JobParams(dataset=repo_id, revision=revision, config=None, split=None),
        priority=Priority.NORMAL,
        difficulty=50,
        started_at=None,
    )
    queue = Queue()
    queue.create_jobs([job_info])
    job_info = queue.start_job()
    job_manager = JobManager(
        job_info=job_info,
        app_config=app_config,
        job_runner=get_dataset_config_names_job_runner(repo_id, app_config),
    )
    job_result = list(job_manager.run_job())[0]
    job_manager.save_job_result(job_result)
    job_manager.finish()
    if not job_result["output"]:
        raise ValueError("Could not get config names")
    configs = [str(config_name["config"]) for config_name in job_result["output"]["content"]["config_names"]]

    # launch the job runners
    NUM_JOB_RUNNERS = 4
    with Pool(NUM_JOB_RUNNERS, initializer=set_hub_ci_env) as pool:
        async_results = [
            pool.apply_async(
                launch_job_runner,
                (
                    JobRunnerArgs(
                        dataset=repo_id, revision=revision, config=config, app_config=app_config, tmp_path=tmp_path
                    ),
                ),
            )
            for config in configs
        ]
        for i, async_result in enumerate(async_results):
            try:
                async_result.get(timeout=300)  # 5 minutes per worker
            except Exception as e:
                raise RuntimeError(f"Worker {i} (config={configs[i]}) failed: {e}") from e


@pytest.mark.parametrize(
    "parquet_files,all_repo_files,config_names,config,deleted_files",
    [
        (
            set(),
            {"dummy", "c1/dummy", "c1/0.parquet", "c2/0.parquet"},
            {"c1", "c2"},
            "c1",
            {"dummy", "c1/dummy", "c1/0.parquet"},
        ),
        (
            {"c1/0.parquet"},
            {"dummy", "c1/dummy", "c1/0.parquet", "c2/0.parquet"},
            {"c1", "c2"},
            "c1",
            {"dummy", "c1/dummy"},
        ),
    ],
)
def test_get_delete_operations(
    parquet_files: set[str], all_repo_files: set[str], config_names: set[str], config: str, deleted_files: set[str]
) -> None:
    parquet_operations = [
        CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=b"") for path_in_repo in parquet_files
    ]
    delete_operations = get_delete_operations(
        parquet_operations=parquet_operations, all_repo_files=all_repo_files, config_names=config_names, config=config
    )
    assert set(delete_operation.path_in_repo for delete_operation in delete_operations) == deleted_files


@pytest.mark.parametrize(
    "max_dataset_size_bytes,expected_num_shards",
    [
        (1, 1),
        (150, 2),
        (300, 4),
        (9999999, 10),
        (None, 10),
    ],
)
def test_stream_convert_to_parquet_arrowbasedbuilder(
    csv_path: str, max_dataset_size_bytes: int, expected_num_shards: int, tmp_path: Path
) -> None:
    num_data_files = 10
    builder = load_dataset_builder(
        "csv",
        data_files={"train": [csv_path] * num_data_files},
        cache_dir=str(tmp_path / f"test_stream_convert_to_parquet-{max_dataset_size_bytes=}"),
    )
    with patch("worker.job_runners.config.parquet_and_info.get_writer_batch_size_from_info", lambda ds_config_info: 1):
        with patch.object(datasets.config, "MAX_SHARD_SIZE", 1):
            parquet_operations, partial, estimated_dataset_info = stream_convert_to_parquet(
                builder, max_dataset_size_bytes=max_dataset_size_bytes
            )
    num_shards = len(parquet_operations)
    assert num_shards == expected_num_shards
    assert partial == (expected_num_shards < num_data_files)
    assert partial == (estimated_dataset_info is not None)
    assert all(isinstance(op.path_or_fileobj, str) for op in parquet_operations)
    parquet_files = list_generated_parquet_files(builder, partial=partial)
    assert len(parquet_files) == expected_num_shards
    assert all(os.path.isfile(parquet_file.local_file) for parquet_file in parquet_files)
    if max_dataset_size_bytes is not None:
        one_sample_max_size = 100
        expected_max_dataset_size_bytes = max_dataset_size_bytes + one_sample_max_size
        assert (
            sum(pq.ParquetFile(parquet_file.local_file).read().nbytes for parquet_file in parquet_files)
            < expected_max_dataset_size_bytes
        )


def test_stream_convert_to_parquet_vortex(tmp_path: Path) -> None:
    source_table = pa.table(
        {
            "text": pa.array(["a", None, "c"], type=pa.string()),
            "binary": pa.array([b"a", None, b"c"], type=pa.binary()),
            "nested": pa.array([["a", None], None, ["c"]], type=pa.list_(pa.string())),
        }
    )
    vortex_path = tmp_path / "train.vortex"
    vortex.io.write(source_table, str(vortex_path))
    builder = load_dataset_builder(
        "vortex", data_files={"train": [str(vortex_path)]}, cache_dir=str(tmp_path / "cache")
    )

    parquet_operations, partial, estimated_dataset_info = stream_convert_to_parquet(
        builder, max_dataset_size_bytes=None
    )

    assert len(parquet_operations) == 1
    assert partial is False
    assert estimated_dataset_info is None
    assert builder.info.features == Features.from_arrow_schema(source_table.schema)
    parquet_files = list_generated_parquet_files(builder)
    assert len(parquet_files) == 1
    parquet_table = pq.read_table(parquet_files[0].local_file)
    assert parquet_table.to_pylist() == source_table.to_pylist()


@pytest.mark.parametrize(
    "max_dataset_size_bytes,expected_num_shards",
    [
        (1, 1),
        (150, 19),
        (300, 38),
        (9999999, 1000),
        (None, 1000),
    ],
)
def test_stream_convert_to_parquet_generatorbasedbuilder(
    max_dataset_size_bytes: int, expected_num_shards: int, tmp_path: Path
) -> None:
    num_rows = 1000

    def long_generator() -> Iterator[dict[str, int]]:
        for i in range(num_rows):
            yield {"foo": i}

    cache_dir = str(tmp_path / "test_limit_parquet_writes_cache_dir")
    builder = ParametrizedGeneratorBasedBuilder(generator=long_generator, cache_dir=cache_dir)
    with patch("worker.job_runners.config.parquet_and_info.get_writer_batch_size_from_info", lambda ds_config_info: 1):
        with patch.object(datasets.config, "MAX_SHARD_SIZE", 1):
            parquet_operations, partial, estimated_dataset_info = stream_convert_to_parquet(
                builder, max_dataset_size_bytes=max_dataset_size_bytes
            )
    num_shards = len(parquet_operations)
    assert num_shards == expected_num_shards
    assert partial == (expected_num_shards < num_rows)
    assert estimated_dataset_info is None  # no file to read to estimate num_rows
    assert all(isinstance(op.path_or_fileobj, str) for op in parquet_operations)
    parquet_files = list_generated_parquet_files(builder, partial=partial)
    assert len(parquet_files) == expected_num_shards
    assert all(os.path.isfile(parquet_file.local_file) for parquet_file in parquet_files)
    if max_dataset_size_bytes is not None:
        one_sample_max_size = 100
        expected_max_dataset_size_bytes = max_dataset_size_bytes + one_sample_max_size
        assert (
            sum(pq.ParquetFile(parquet_file.local_file).read().nbytes for parquet_file in parquet_files)
            < expected_max_dataset_size_bytes
        )


@pytest.mark.parametrize(
    "gen_kwargs,expected",
    [
        (
            {
                "files": [
                    streaming_dl_manager.iter_files("tmp://data"),
                    streaming_dl_manager.iter_files("zip://::tmp://data.zip"),
                ]
            },
            ["tmp://data", "tmp://data.zip"],
        ),  # arrow, csv, json, parquet, text builders
        (
            {
                "metadata_files": {"tmp://metadata"},
                "split_name": "train",
                "add_metadata": True,
                "add_labels": False,
                "files": [
                    ("tmp://data", streaming_dl_manager.iter_files("tmp://data")),
                    (None, streaming_dl_manager.iter_files("zip://::tmp://data.zip")),
                ],
            },
            ["tmp://data", "tmp://data.zip"],
        ),  # audiofolder, imagefolder builders
        (
            {
                "tar_paths": [
                    "tmp://data.tar",
                ],
                "tar_iterators": [
                    streaming_dl_manager.iter_archive("tmp://data.tar"),
                ],
            },
            ["tmp://data.tar"],
        ),  # arrow, csv, json, parquet, text builders
    ],
)
def test_get_urlpaths_in_gen_kwargs(
    gen_kwargs: dict[str, Any],
    expected: list[str],
    tmpfs: fsspec.AbstractFileSystem,
    csv_path: str,
    zip_file: str,
    tar_file: str,
) -> None:
    tmpfs.put(csv_path, "data")
    tmpfs.put(zip_file, "data.zip")
    tmpfs.put(tar_file, "data.tar")
    assert sorted(get_urlpaths_in_gen_kwargs(gen_kwargs)) == sorted(expected)


def test_stream_convert_to_parquet_estimate_info(tmp_path: Path, csv_path: str) -> None:
    expected_estimated_num_rows = 54

    def generate_from_text(text_files: list[str]) -> Iterator[dict[str, int]]:
        for text_file in text_files:
            with fsspec.open(text_file, "r") as f:  # we track fsspec reads to estimate
                yield {"text": f.read()}

    cache_dir = str(tmp_path / "test_limit_parquet_writes_cache_dir")
    gen_kwargs = {"text_files": [csv_path]}
    builder = ParametrizedGeneratorBasedBuilder(
        generator=generate_from_text, cache_dir=cache_dir, gen_kwargs=gen_kwargs
    )
    with patch("worker.job_runners.config.parquet_and_info.get_writer_batch_size_from_info", lambda ds_config_info: 1):
        with patch.object(datasets.config, "MAX_SHARD_SIZE", 1):
            parquet_operations, partial, estimated_dataset_info = stream_convert_to_parquet(
                builder, max_dataset_size_bytes=1
            )
    assert partial
    assert len(parquet_operations) == 1
    assert "train" in builder.info.splits
    assert builder.info.splits["train"].num_examples == 1
    assert estimated_dataset_info is not None
    assert "dataset_size" in estimated_dataset_info
    assert estimated_dataset_info["dataset_size"] == expected_estimated_num_rows


def test_stream_convert_to_parquet_estimate_info_zipped(tmp_path: Path, csv_path: str) -> None:
    num_rows = 100
    expected_estimated_num_rows = 140

    def generate_from_text(text_files: list[str]) -> Iterator[dict[str, int]]:
        for text_file in text_files:
            with fsspec.open(text_file, "r").open() as f:  # we track fsspec reads to estimate
                yield {"text": f.read()}

    cache_dir = str(tmp_path / "test_limit_parquet_writes_cache_dir")
    zip_path = str(tmp_path / "test_stream_convert_to_parquet_estimate_info_zipped.zip")
    with zipfile.ZipFile(zip_path, "w") as zip_file:
        for i in range(num_rows):
            zip_file.write(csv_path, arcname=f"data{i}.csv")
    gen_kwargs = {"text_files": [f"zip://data{i}.csv::{zip_path}" for i in range(num_rows)]}
    builder = ParametrizedGeneratorBasedBuilder(
        generator=generate_from_text, cache_dir=cache_dir, gen_kwargs=gen_kwargs
    )
    with patch("worker.job_runners.config.parquet_and_info.get_writer_batch_size_from_info", lambda ds_config_info: 1):
        with patch.object(datasets.config, "MAX_SHARD_SIZE", 1):
            parquet_operations, partial, estimated_dataset_info = stream_convert_to_parquet(
                builder, max_dataset_size_bytes=1
            )
    assert partial
    assert len(parquet_operations) == 1
    assert "train" in builder.info.splits
    assert builder.info.splits["train"].num_examples == 1
    assert estimated_dataset_info is not None
    assert "dataset_size" in estimated_dataset_info
    assert estimated_dataset_info["dataset_size"] == expected_estimated_num_rows


def test_limit_parquet_writes(tmp_path: Path) -> None:
    num_examples = 0

    def long_generator() -> Iterator[dict[str, int]]:
        nonlocal num_examples
        for i in range(10_000_000):
            yield {"foo": i}
            num_examples += 1

    one_sample_size = 8
    max_dataset_size_bytes = 50_000
    expected_max_dataset_size_bytes = max_dataset_size_bytes + datasets.config.DEFAULT_MAX_BATCH_SIZE * one_sample_size
    expected_max_num_examples = 1 + max_dataset_size_bytes // one_sample_size + datasets.config.DEFAULT_MAX_BATCH_SIZE
    cache_dir = str(tmp_path / "test_limit_parquet_writes_cache_dir")
    builder = ParametrizedGeneratorBasedBuilder(generator=long_generator, cache_dir=cache_dir)
    with limit_parquet_writes(builder, max_dataset_size_bytes=max_dataset_size_bytes) as limiter:
        builder.download_and_prepare(file_format="parquet")
        assert builder.info.dataset_size == limiter.total_bytes <= expected_max_dataset_size_bytes
        assert builder.info.splits["train"].num_examples == num_examples < expected_max_num_examples


def test_fill_builder_info(
    hub_responses_big: HubDatasetTest,
    app_config: AppConfig,
    tmp_path: Path,
) -> None:
    cache_dir = str(tmp_path / "test_fill_builder_info")
    name = hub_responses_big["name"]
    builder = load_dataset_builder(name, cache_dir=cache_dir)
    builder.info = datasets.info.DatasetInfo()
    fill_builder_info(builder, hf_endpoint=app_config.common.hf_endpoint, hf_token=None)
    expected_info = hub_responses_big["parquet_and_info_response"]["dataset_info"]
    assert expected_info == asdict(builder.info)


def test_fill_builder_info_multiple_parquets(
    hub_public_three_parquet_files_builder: str,
    app_config: AppConfig,
    tmp_path: Path,
    three_parquet_files_paths: list[str],
) -> None:
    cache_dir = str(tmp_path / "test_fill_builder_info_multiple_files")
    name = hub_public_three_parquet_files_builder
    builder = load_dataset_builder(name, cache_dir=cache_dir)
    builder.info = datasets.info.DatasetInfo()
    fill_builder_info(builder, hf_endpoint=app_config.common.hf_endpoint, hf_token=None)

    # load dataset with `load_dataset` to generate correct values for dataset info to compare
    dataset = load_dataset("parquet", data_files=three_parquet_files_paths, split="train")
    expected_info = dataset.info
    actual_info = builder.info
    assert expected_info.features == actual_info.features
    assert expected_info.download_size == actual_info.download_size
    assert expected_info.dataset_size == pytest.approx(actual_info.dataset_size, 300)

    assert set(expected_info.splits) == set(actual_info.splits)
    for split_name, split_info in expected_info.splits.items():
        assert split_info.num_examples == actual_info.splits[split_name].num_examples
        assert split_info.num_bytes == pytest.approx(actual_info.splits[split_name].num_bytes, 300)


def test_fill_builder_info_empty_rows(
    hub_public_parquet_splits_empty_rows: str,
    app_config: AppConfig,
    tmp_path: Path,
) -> None:
    cache_dir = str(tmp_path / "test_fill_builder_info_empty_rows")
    name = hub_public_parquet_splits_empty_rows
    builder = load_dataset_builder(name, cache_dir=cache_dir)
    builder.info = datasets.info.DatasetInfo()
    fill_builder_info(builder, hf_endpoint=app_config.common.hf_endpoint, hf_token=None)
    assert "train" in builder.info.splits
    assert builder.info.splits["train"].num_examples == 0
    assert builder.info.splits["train"].num_bytes == 0


def test_fill_builder_info_multiple_splits(
    hub_public_three_parquet_splits_builder: str,
    app_config: AppConfig,
    tmp_path: Path,
    three_parquet_splits_paths: Mapping[str, str],
) -> None:
    cache_dir = str(tmp_path / "test_fill_builder_info_multiple_splits")
    name = hub_public_three_parquet_splits_builder
    builder = load_dataset_builder(name, cache_dir=cache_dir)
    builder.info = datasets.info.DatasetInfo()
    fill_builder_info(builder, hf_endpoint=app_config.common.hf_endpoint, hf_token=None)

    # load dataset with `load_dataset` to generate correct values for dataset info to compare
    dataset = load_dataset("parquet", data_files=three_parquet_splits_paths)
    actual_info = builder.info
    assert all(expected_info.features == actual_info.features for expected_info in dataset.values())
    assert all(expected_info.download_size == actual_info.download_size for expected_info in dataset.values())
    assert all(
        expected_info.dataset_size == pytest.approx(actual_info.dataset_size, 300)
        for expected_info in dataset.values()
    )

    assert set(dataset.keys()) == set(actual_info.splits)
    assert len(actual_info.splits) == len(three_parquet_splits_paths)
    for split_name, split in dataset.items():
        assert split.info.splits[split_name].num_examples == actual_info.splits[split_name].num_examples
        assert split.info.splits[split_name].num_bytes == pytest.approx(actual_info.splits[split_name].num_bytes, 300)


@pytest.mark.parametrize(
    "config,split,shard_idx,num_shards,partial,expected_path_in_repo",
    [
        ("config", "split", 0, 1, False, "config/split/0000.parquet"),
        ("config", "split", 0, 1, True, "config/partial-split/0000.parquet"),
        ("config", "split", 9999, 10_000, False, "config/split/9999.parquet"),
        ("config", "split", 9999, 10_001, False, "config/split-part0/9999.parquet"),
        ("config", "split", 10_000, 10_001, False, "config/split-part1/0000.parquet"),
        ("config", "split", 99_999, 100_000, False, "config/split-part9/9999.parquet"),
        ("config", "split", 999_999, 1000_000, False, "config/split-part99/9999.parquet"),
        ("config", "split_ending_with_part1", 0, 1, False, "config/split_ending_with_part1/0000.parquet"),
        ("config", "split", 0, 1000_001, False, None),
    ],
)
def test_parquet_file_path_in_repo(
    config: str, split: str, shard_idx: int, num_shards: int, partial: bool, expected_path_in_repo: Optional[str]
) -> None:
    if expected_path_in_repo:
        parquet_file = ParquetFile(
            config=config, split=split, shard_idx=shard_idx, num_shards=num_shards, partial=partial
        )
        assert parquet_file.path_in_repo == expected_path_in_repo
        assert parse_repo_filename(parquet_file.path_in_repo) == (config, split)
    else:
        with pytest.raises(ValueError):
            ParquetFile(config=config, split=split, shard_idx=shard_idx, num_shards=num_shards, partial=partial)


def test_track_reads_single_compressed_file(text_file: str, gz_file: str) -> None:
    with track_reads() as tracker:
        with (
            fsspec.open(gz_file, compression="gzip") as f,
            open(gz_file, "rb") as compressed_f,
            open(text_file, "rb") as uncompressed_f,
        ):
            expected_read_size = len(compressed_f.read())
            expected_output_size = len(uncompressed_f.read())
            assert len(f.read()) == expected_output_size
            assert "file://" + gz_file in tracker.files
            assert tracker.files["file://" + gz_file]["read"] == expected_read_size


def test_track_reads_zip_file(text_file: str, zip_file: str) -> None:
    with track_reads() as tracker:
        with (
            fsspec.open(f"zip://{os.path.basename(text_file)}::{zip_file}") as f,
            open(text_file, "rb") as uncompressed_f,
        ):
            expected_output_size = len(uncompressed_f.read())
            assert tracker.files["file://" + zip_file]["read"] > 0  # open does read metadata
            assert tracker.files["file://" + zip_file]["metadata_read"] > 0
            assert len(f.read()) == expected_output_size
            assert "file://" + zip_file in tracker.files
            assert tracker.files["file://" + zip_file]["read"] != expected_output_size


def test_disallow_embed_local_files(text_file: str, tmp_path: Path) -> None:
    def local_files_generator() -> Iterator[dict[str, str]]:
        yield {"image": text_file}

    features = Features({"image": Image()})
    cache_dir = str(tmp_path / "test_disallow_embed_local_files")
    builder = ParametrizedGeneratorBasedBuilder(
        generator=local_files_generator, cache_dir=cache_dir, features=features
    )
    with disallow_embed_local_files():
        builder.download_and_prepare(file_format="parquet")
        table = pq.read_table(list(Path(cache_dir).rglob("*.parquet"))[0])
        assert table.to_pydict() == {"image": [{"bytes": None, "path": text_file}]}


def test_hf_file_system_reads_with_timeout() -> None:
    # HfFileSystem reads the Xet files with the session that its module-level get_xet_session returns
    with hf_file_system_reads_with_timeout():
        session = hf_file_system.get_xet_session()
        assert session is hf_file_system.get_xet_session()
    assert hf_file_system.get_xet_session() is not session
    assert "client.read_timeout=datetime.timedelta(seconds=10)" in repr(session)
    assert "client.connect_timeout=datetime.timedelta(seconds=10)" in repr(session)
