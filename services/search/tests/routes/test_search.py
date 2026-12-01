# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import os
from http import HTTPStatus
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from libapi.duckdb import get_download_folder
from libcommon.constants import CONFIG_PARQUET_METADATA_KIND, ROW_IDX_COLUMN
from libcommon.simple_cache import upsert_response
from libcommon.storage import StrPath
from libcommon.storage_client import StorageClient
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from search.config import AppConfig
from search.routes.search import create_search_endpoint, full_text_search


def test_get_download_folder(duckdb_index_cache_directory: StrPath) -> None:
    dataset, config, split, revision = "dataset", "config", "split", "revision"
    index_folder = get_download_folder(duckdb_index_cache_directory, 100, dataset, config, split, revision)
    assert index_folder is not None
    assert str(duckdb_index_cache_directory) in index_folder


@pytest.mark.parametrize(
    "query,offset,length,expected_result,expected_num_rows_total",
    [
        (
            "Lord Vader",
            0,
            100,
            {
                ROW_IDX_COLUMN: [0, 4, 2],
                "text": [
                    "Grand Moff Tarkin and Lord Vader are interrupted in their discussion by the buzz of the comlink",
                    "The wingman spots the pirateship coming at him and warns the Dark Lord",
                    "Vader turns round and round in circles as his ship spins into space.",
                ],
            },
            3,
        ),
        (
            "Lord Vader",
            1,
            2,
            {
                ROW_IDX_COLUMN: [4, 2],
                "text": [
                    "The wingman spots the pirateship coming at him and warns the Dark Lord",
                    "Vader turns round and round in circles as his ship spins into space.",
                ],
            },
            3,
        ),
        ("non existing text", 0, 100, {ROW_IDX_COLUMN: [], "text": []}, 0),
        (";DROP TABLE data;", 0, 100, {ROW_IDX_COLUMN: [], "text": []}, 0),
        ("some text'); DROP TABLE data; --", 0, 100, {ROW_IDX_COLUMN: [], "text": []}, 0),
    ],
)
def test_full_text_search(
    query: str, offset: int, length: int, expected_result: Any, expected_num_rows_total: int
) -> None:
    # simulate index file
    index_file_location = "index.duckdb"
    con = duckdb.connect(index_file_location)
    con.execute("INSTALL 'fts';")
    con.execute("LOAD 'fts';")
    con.sql("CREATE OR REPLACE SEQUENCE serial START 0 MINVALUE 0;")
    sample_df = pd.DataFrame(
        {
            "text": [
                "Grand Moff Tarkin and Lord Vader are interrupted in their discussion by the buzz of the comlink",
                "There goes another one.",
                "Vader turns round and round in circles as his ship spins into space.",
                "We count thirty Rebel ships.",
                "The wingman spots the pirateship coming at him and warns the Dark Lord",
            ]
        },
        dtype=pd.StringDtype(storage="python"),
    )
    features = ["__hf_index_id", "text"]
    create_command_sql = (
        f"CREATE OR REPLACE TABLE data AS SELECT nextval('serial') AS {ROW_IDX_COLUMN}, * FROM sample_df"
    )
    con.sql(create_command_sql)
    con.execute(query="SELECT COUNT(*) FROM data;").fetchall()
    assert sample_df.size == con.execute(query="SELECT COUNT(*) FROM data;").fetchall()[0][0]
    con.sql(f"PRAGMA create_fts_index('data', '{ROW_IDX_COLUMN}', '*', overwrite=1);")
    con.close()

    fields = [pa.field(ROW_IDX_COLUMN, pa.int64()), pa.field("text", pa.string())]
    filtered_df = pd.DataFrame(expected_result)
    expected_table = pa.Table.from_pandas(filtered_df, schema=pa.schema(fields), preserve_index=False)

    # assert search results
    (num_rows_total, pa_table) = full_text_search(index_file_location, features, query, offset, length)
    assert num_rows_total is not None
    assert pa_table is not None
    assert num_rows_total == expected_num_rows_total
    assert pa_table == expected_table

    # ensure that database has not been modified
    con = duckdb.connect(index_file_location)
    assert sample_df.size == con.execute(query="SELECT COUNT(*) FROM data;").fetchall()[0][0]
    con.close()

    os.remove(index_file_location)


def test_search_split_without_string_columns(
    app_config: AppConfig,
    duckdb_index_cache_directory: StrPath,
    hf_endpoint: str,
    search_endpoint: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, config, split = "dataset", "default", "train"
    parquet_file = tmp_path / "0000.parquet"
    pq.write_table(pa.table({"timestamp": [0.0, 0.1], "action": [[1.0, 2.0], [3.0, 4.0]]}), parquet_file)
    monkeypatch.setattr("libapi.duckdb.download_file_from_hub", lambda **kwargs: str(parquet_file))
    upsert_response(
        kind=CONFIG_PARQUET_METADATA_KIND,
        dataset=dataset,
        config=config,
        dataset_git_revision="revision",
        http_status=HTTPStatus.OK,
        content={
            "parquet_files_metadata": [
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "url": f"https://huggingface.co/datasets/{dataset}/resolve/refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet",
                    "filename": "0000.parquet",
                    "size": 100,
                    "num_rows": 2,
                    "parquet_metadata_subpath": parquet_file.name,
                }
            ],
            "features": {
                "timestamp": {"dtype": "float32", "_type": "Value"},
                "action": {"feature": {"dtype": "float32", "_type": "Value"}, "_type": "List"},
            },
        },
    )
    endpoint = create_search_endpoint(
        duckdb_index_file_directory=duckdb_index_cache_directory,
        cached_assets_storage_client=StorageClient(
            protocol="file", storage_root=str(tmp_path), base_url=app_config.cached_assets.base_url
        ),
        parquet_metadata_directory=tmp_path,
        hf_endpoint=hf_endpoint,
        blocked_datasets=[],
    )
    client = TestClient(Starlette(routes=[Route(search_endpoint, endpoint=endpoint)]))

    response = client.get(
        search_endpoint, params={"dataset": dataset, "config": config, "split": split, "query": "foo"}
    )

    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.headers["X-Error-Code"] == "SearchFeatureNotAvailableError"


def test_search_split_with_a_brotli_file(
    app_config: AppConfig,
    duckdb_index_cache_directory: StrPath,
    hf_endpoint: str,
    search_endpoint: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the cached footer says snappy, but the head of the parquet branch now holds a brotli file
    dataset, config, split = "brotli-dataset", "default", "train"
    parquet_file = tmp_path / "0000.parquet"
    pq.write_table(pa.table({"text": ["a"]}), parquet_file)
    downloaded_file = tmp_path / "downloaded.parquet"
    pq.write_table(pa.table({"text": ["a"]}), downloaded_file, compression="brotli")
    monkeypatch.setattr("libapi.duckdb.download_file_from_hub", lambda **kwargs: str(downloaded_file))
    upsert_response(
        kind=CONFIG_PARQUET_METADATA_KIND,
        dataset=dataset,
        config=config,
        dataset_git_revision="revision",
        http_status=HTTPStatus.OK,
        content={
            "parquet_files_metadata": [
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "url": f"https://huggingface.co/datasets/{dataset}/resolve/refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet",
                    "filename": "0000.parquet",
                    "size": 100,
                    "num_rows": 1,
                    "parquet_metadata_subpath": parquet_file.name,
                }
            ],
            "features": {"text": {"dtype": "string", "_type": "Value"}},
        },
    )
    endpoint = create_search_endpoint(
        duckdb_index_file_directory=duckdb_index_cache_directory,
        cached_assets_storage_client=StorageClient(
            protocol="file", storage_root=str(tmp_path), base_url=app_config.cached_assets.base_url
        ),
        parquet_metadata_directory=tmp_path,
        hf_endpoint=hf_endpoint,
        blocked_datasets=[],
    )
    client = TestClient(Starlette(routes=[Route(search_endpoint, endpoint=endpoint)]))

    response = client.get(
        search_endpoint, params={"dataset": dataset, "config": config, "split": split, "query": "foo"}
    )

    assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
    assert response.headers["X-Error-Code"] == "ParquetBrotliCompressionNotSupportedError"
