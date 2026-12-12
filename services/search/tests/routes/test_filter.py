# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal, Union
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from datasets import Dataset
from libapi.exceptions import InvalidParameterError
from libapi.response import create_response
from libcommon.constants import ROW_IDX_COLUMN
from libcommon.duckdb_utils import DUCKDB_QUERY_CONFIG, duckdb_connect
from libcommon.storage_client import StorageClient

from search.config import AppConfig
from search.routes.filter import execute_filter_query, validate_query_parameter

CACHED_ASSETS_FOLDER = "cached-assets"

pytestmark = pytest.mark.anyio


@pytest.fixture
def storage_client(tmp_path: Path, app_config: AppConfig) -> StorageClient:
    return StorageClient(
        protocol="file",
        storage_root=str(tmp_path / CACHED_ASSETS_FOLDER),
        base_url=app_config.cached_assets.base_url,
    )


@pytest.fixture
def ds() -> Dataset:
    return Dataset.from_dict(
        {
            "name": ["Marie", "Paul", "Leo", "Simone"],
            "gender": ["female", "male", "male", "female"],
            "age": [35, 30, 25, 30],
        }
    )


@pytest.fixture  # TODO: session scope
def index_file_location(ds: Dataset) -> Generator[str, None, None]:
    index_file_location = "index.duckdb"
    con = duckdb.connect(index_file_location)
    con.execute("INSTALL 'fts';")
    con.execute("LOAD 'fts';")
    con.sql("CREATE OR REPLACE SEQUENCE serial START 0 MINVALUE 0;")
    sample_df = ds.to_pandas()  # noqa: F841
    create_command_sql = (
        f"CREATE OR REPLACE TABLE data AS SELECT nextval('serial') AS {ROW_IDX_COLUMN}, * FROM sample_df"
    )
    con.sql(create_command_sql)
    # assert sample_df.shape[0] == con.execute(query="SELECT COUNT(*) FROM data;").fetchall()[0][0]
    con.sql(f"PRAGMA create_fts_index('data', '{ROW_IDX_COLUMN}', 'name', 'gender', overwrite=1);")
    con.close()
    yield index_file_location
    os.remove(index_file_location)


@pytest.mark.parametrize(
    "parameter_name, parameter_value",
    [
        ("where", ""),
        ("where", "\"col\"='A'"),
        ("where", '"col" > 2'),
        ("where", "\"col\"='A' and \"col2\" != 'B'"),
        ("where", '"col"=\'A\' and ("col2" != \'B\' or "col3" < 0)'),
        ("where", "(\"col\" LIKE '%A')"),
        ("where", '"col"."subcol" = \'A\''),
        ("where", "\"col\".upper() = 'A'"),
        ("where", '("col"."subcol").upper() = \'A\''),
        ("where", "\"col\".replace('a', 'A') = 'A'"),
        ("where", "\"col\".lower() = 'a'"),
        ("where", '"col".len() > 2'),
        ("where", '"col".length() > 2'),
        ("orderby", ""),
        ("orderby", '"A"'),
        ("orderby", '"A" DESC'),
    ],
)
def test_validate_query_parameter(parameter_name: Literal["where", "orderby"], parameter_value: str) -> None:
    validate_query_parameter(parameter_value, parameter_name)


@pytest.mark.parametrize("sql_injection", ["; SELECT * from data", " /*", "--"])
@pytest.mark.parametrize(
    "parameter_name, parameter_value",
    [("where", "\"col\"='A'"), ("orderby", '"A"'), ("orderby", '"A" DESC')],
)
def test_validate_query_parameter_raises_on_sql_injection(
    parameter_name: Literal["where", "orderby"], parameter_value: str, sql_injection: str
) -> None:
    with pytest.raises(InvalidParameterError):
        validate_query_parameter(parameter_value + sql_injection, parameter_name)


@pytest.mark.parametrize(
    "parameter_name, parameter_value",
    [
        ("where", "getenv('FOO') = 'bar'"),
        ("where", "\"getenv\"('FOO') = 'bar'"),
        ("where", '"col" = version()'),
        ("where", '"col" = "version"()'),
        ("orderby", "getenv('FOO') = 'bar'"),
    ],
)
def test_validate_query_parameter_raises_on_system_functions(
    parameter_name: Literal["where", "orderby"], parameter_value: str
) -> None:
    with pytest.raises(InvalidParameterError):
        validate_query_parameter(parameter_value, parameter_name)


@pytest.mark.parametrize(
    "parameter_name, parameter_value",
    [
        ("where", "\"text\".read_text() = '1'"),
        ("where", "\"meta\".read_blob('/proc/self/environ') IS NOT NULL"),
        ("where", "\"col\".getenv('FOO') = 'bar'"),
        ("where", "\"col\".sniff_csv() = 'a'"),
        ("orderby", '"col".read_text()'),
    ],
)
def test_validate_query_parameter_raises_on_chained_functions(
    parameter_name: Literal["where", "orderby"], parameter_value: str
) -> None:
    with pytest.raises(InvalidParameterError):
        validate_query_parameter(parameter_value, parameter_name)


@pytest.mark.parametrize("orderby", ["", '"age"', '"age" DESC'])
@pytest.mark.parametrize("where", ["", "\"gender\"='female'"])
@pytest.mark.parametrize("columns", [["name", "age"], ["name"]])
def test_execute_filter_query(columns: list[str], where: str, orderby: str, index_file_location: str) -> None:
    # in duckdb indexing we always add the ROW_IDX_COLUMN column
    # see https://github.com/huggingface/dataset-viewer/blob/3f1f5eb14b051293fe0d24fa14c54075b2f61065/libs/libapi/src/libapi/duckdb.py#L214
    columns = columns + [ROW_IDX_COLUMN]
    limit, offset = 1, 1
    num_rows_total, pa_table = execute_filter_query(
        index_file_location=index_file_location,
        columns=columns,
        where=where,
        orderby=orderby,
        limit=limit,
        offset=offset,
    )
    expected_num_rows_total = 2 if where else 4
    assert num_rows_total == expected_num_rows_total
    expected_pa_table = pa.Table.from_pydict(
        {
            ROW_IDX_COLUMN: [0, 1, 2, 3],
            "name": ["Marie", "Paul", "Leo", "Simone"],
            "gender": ["female", "male", "male", "female"],
            "age": [35, 30, 25, 30],
        }
    )
    if where:
        expected_pa_table = expected_pa_table.filter(pc.field("gender") == "female")
    if orderby:
        if orderby.endswith(" DESC"):
            sorting: Union[str, list[tuple[str, str]]] = [(orderby.removesuffix(" DESC").strip('"'), "descending")]
        else:
            sorting = orderby.strip('"')
        expected_pa_table = expected_pa_table.sort_by(sorting)
    expected_pa_table = expected_pa_table.slice(offset, limit).select(columns)
    assert pa_table == expected_pa_table


def test_execute_filter_query_limits_duckdb_resources(index_file_location: str) -> None:
    settings: list[tuple[Any, ...]] = []
    spill_directories: list[str] = []

    def recording_connect(*args: Any, **kwargs: Any) -> duckdb.DuckDBPyConnection:
        con = duckdb_connect(*args, **kwargs)
        settings.append(
            con.sql(
                "SELECT current_setting('threads'), current_setting('async_threads'), current_setting('memory_limit'),"
                " current_setting('temp_directory')"
            ).fetchall()[0]
        )
        spill_directories.append(kwargs["config"]["temp_directory"])
        return con

    with patch("search.routes.filter.duckdb_connect", recording_connect):
        execute_filter_query(
            index_file_location=index_file_location,
            columns=["name", ROW_IDX_COLUMN],
            where="",
            orderby='"age"',
            limit=10,
            offset=0,
        )

    [(threads, async_threads, memory_limit, temp_directory)] = settings
    assert threads == DUCKDB_QUERY_CONFIG["threads"]
    assert async_threads == DUCKDB_QUERY_CONFIG["async_threads"]
    with duckdb.connect(config={"memory_limit": str(DUCKDB_QUERY_CONFIG["memory_limit"])}) as expected:
        assert memory_limit == expected.sql("SELECT current_setting('memory_limit')").fetchall()[0][0]
    assert temp_directory == spill_directories[0]
    assert not os.path.exists(temp_directory)


@pytest.mark.parametrize("where", ['"non-existing-column"=30', '"name"=30', '"name">30'])
def test_execute_filter_query_raises(where: str, index_file_location: str) -> None:
    columns, limit, offset = ["name", "gender", "age"], 100, 0
    with pytest.raises(InvalidParameterError):
        _ = execute_filter_query(
            index_file_location=index_file_location,
            columns=columns,
            where=where,
            orderby="",
            limit=limit,
            offset=offset,
        )


async def test_create_response(ds: Dataset, app_config: AppConfig, storage_client: StorageClient) -> None:
    dataset, config, split = "ds", "default", "train"
    pa_table = pa.Table.from_pydict(
        {
            ROW_IDX_COLUMN: [2, 3, 4, 5],
            "name": ["Marie", "Paul", "Leo", "Simone"],
            "gender": ["female", "male", "male", "female"],
            "age": [35, 30, 25, 30],
        }
    )
    response = await create_response(
        dataset=dataset,
        revision="revision",
        config=config,
        split=split,
        storage_client=storage_client,
        hf_endpoint="not-needed",
        hf_token=None,
        pa_table=pa_table,
        offset=0,
        length=100,
        features=ds.features,
        num_rows_total=4,
        partial=False,
        use_row_idx_column=True,
    )
    assert response == {
        "features": [
            {"feature_idx": 0, "name": "name", "type": {"dtype": "string", "_type": "Value"}},
            {"feature_idx": 1, "name": "gender", "type": {"dtype": "string", "_type": "Value"}},
            {"feature_idx": 2, "name": "age", "type": {"dtype": "int64", "_type": "Value"}},
        ],
        "rows": [
            {"row_idx": 2, "row": {"name": "Marie", "gender": "female", "age": 35}, "truncated_cells": []},
            {"row_idx": 3, "row": {"name": "Paul", "gender": "male", "age": 30}, "truncated_cells": []},
            {"row_idx": 4, "row": {"name": "Leo", "gender": "male", "age": 25}, "truncated_cells": []},
            {"row_idx": 5, "row": {"name": "Simone", "gender": "female", "age": 30}, "truncated_cells": []},
        ],
        "num_rows_total": 4,
        "num_rows_per_page": 100,
        "partial": False,
        # the four rows of the filter result were asked for: there is nothing left in the slice
        "next_offset": 4,
        "slice_truncated": False,
    }
