# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

import logging
import random
import re
from http import HTTPStatus
from typing import Literal, Optional

import anyio
import duckdb
import pyarrow as pa
from datasets import Features, Value
from libapi.authentication import auth_check
from libapi.duckdb import (
    get_cache_entry_from_parquet_metadata_job,
    get_index_file_location_and_build_if_missing,
)
from libapi.exceptions import (
    ApiError,
    InvalidParameterError,
    ResponseNotFoundError,
    UnexpectedApiError,
    UnprocessableIndexError,
)
from libapi.request import (
    get_request_parameter,
    get_request_parameter_length,
    get_request_parameter_offset,
)
from libapi.response import create_response
from libapi.utils import (
    Endpoint,
    get_json_api_error_response,
    get_json_error_response,
    get_json_ok_response,
)
from libcommon.constants import ROW_IDX_COLUMN
from libcommon.duckdb_utils import duckdb_connect, key_sql
from libcommon.exceptions import ParquetBrotliCompressionNotSupportedError
from libcommon.parquet_utils import EmptyParquetMetadataError, get_split_parquet_files
from libcommon.prometheus import StepProfiler
from libcommon.storage import StrPath, clean_dir
from libcommon.storage_client import StorageClient
from starlette.requests import Request
from starlette.responses import Response

FILTER_QUERY = """\
    SELECT {columns}
    FROM data
    {where}
    {orderby}
    LIMIT {limit}
    OFFSET {offset}"""

FILTER_COUNT_QUERY = """\
    SELECT COUNT(*)
    FROM data
    {where}"""

SQL_INVALID_SYMBOLS = "|".join([";", "--", r"/\*", r"\*/"])
SQL_INVALID_SYMBOLS_PATTERN = re.compile(rf"(?:{SQL_INVALID_SYMBOLS})", flags=re.IGNORECASE)

SQL_MATCH_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
SQL_MATCH_VARCHAR = r"'([^']|'')*'"  # ' is escaped with ''
SQL_MATCH_KEY = r'"([^"]|"")+"'  # " is escaped with ""
SQL_MATCH_COL = rf"{SQL_MATCH_KEY}(\.{SQL_MATCH_KEY})*"  # allow sub-columns
SQL_MATCH_ARGS = f"({SQL_MATCH_NUMBER}|{SQL_MATCH_VARCHAR}|,| )*"
SQL_MATCH_FUNC = rf"(?:len|length|lower|replace|upper)\({SQL_MATCH_ARGS}\)"
SQL_MATCH_TRANSFORMED_COL = rf"\(?{SQL_MATCH_COL}\)?(\.{SQL_MATCH_FUNC})?"
SQL_MATCH_OP = r"(?:=|!=|<>|<=|>=|<|>|~|LIKE|ILIKE|GLOB|SIMILAR TO|IS|IS NOT)"
SQL_MATCH_BOOL_OR_NULL = r"(?:true|false|null)"
SQL_MATCH_VAL = f"({SQL_MATCH_NUMBER}|{SQL_MATCH_VARCHAR}|{SQL_MATCH_BOOL_OR_NULL})"
SQL_MATCH_COND = r"(?:and|or)"
SQL_MATCH_EXPR = rf"\(?{SQL_MATCH_TRANSFORMED_COL} ?{SQL_MATCH_OP} ?{SQL_MATCH_VAL}\)?"
SQL_MATCH_DIRECTION = r"(?:asc|desc)"

SQL_MATCH_WHERE = f"^{SQL_MATCH_EXPR}( {SQL_MATCH_COND} {SQL_MATCH_EXPR})*$"
SQL_MATCH_ORDERBY = f"^{SQL_MATCH_TRANSFORMED_COL}( {SQL_MATCH_DIRECTION})?$"

SQL_PARAMETER_PATTERNS: dict[Literal["where", "orderby"], re.Pattern[str]] = {
    "where": re.compile(SQL_MATCH_WHERE, flags=re.IGNORECASE),
    "orderby": re.compile(SQL_MATCH_ORDERBY, flags=re.IGNORECASE),
}

logger = logging.getLogger(__name__)


def create_filter_endpoint(
    duckdb_index_file_directory: StrPath,
    cached_assets_storage_client: StorageClient,
    parquet_metadata_directory: StrPath,
    blocked_datasets: list[str],
    hf_endpoint: str,
    hf_token: Optional[str] = None,
    hf_jwt_public_keys: Optional[list[str]] = None,
    hf_jwt_algorithm: Optional[str] = None,
    hf_jwt_issuers: Optional[list[str]] = None,
    external_auth_url: Optional[str] = None,
    hf_timeout_seconds: Optional[float] = None,
    max_age_long: int = 0,
    max_age_short: int = 0,
    storage_clients: Optional[list[StorageClient]] = None,
    extensions_directory: Optional[str] = None,
    shared_index_directory: Optional[str] = None,
    clean_cache_proba: float = 0.0,
    expiredTimeIntervalSeconds: int = 60,
    max_split_size_bytes: int = 5_000_000_000,
) -> Endpoint:
    async def filter_endpoint(request: Request) -> Response:
        revision: Optional[str] = None
        with StepProfiler(method="filter_endpoint", step="all"):
            try:
                with StepProfiler(method="filter_endpoint", step="validate parameters"):
                    dataset = get_request_parameter(request, "dataset", required=True)
                    config = get_request_parameter(request, "config", required=True)
                    split = get_request_parameter(request, "split", required=True)
                    where = get_request_parameter(request, "where")
                    validate_query_parameter(where, "where")
                    orderby = get_request_parameter(request, "orderby")
                    validate_query_parameter(orderby, "orderby")
                    offset = get_request_parameter_offset(request)
                    length = get_request_parameter_length(request)
                    logger.info(
                        "/filter, dataset=%s, config=%s, split=%s, where_length=%d, orderby_length=%d, offset=%d, length=%d",
                        dataset,
                        config,
                        split,
                        len(where),
                        len(orderby),
                        offset,
                        length,
                    )
                with StepProfiler(method="filter_endpoint", step="check authentication"):
                    # If auth_check fails, it will raise an exception that will be caught below
                    await auth_check(
                        dataset=dataset,
                        external_auth_url=external_auth_url,
                        request=request,
                        hf_jwt_public_keys=hf_jwt_public_keys,
                        hf_jwt_algorithm=hf_jwt_algorithm,
                        hf_jwt_issuers=hf_jwt_issuers,
                        hf_timeout_seconds=hf_timeout_seconds,
                    )

                with StepProfiler(method="filter_endpoint", step="build index if missing"):
                    # get parquet urls and dataset_info
                    parquet_metadata_response = get_cache_entry_from_parquet_metadata_job(
                        dataset=dataset,
                        config=config,
                        hf_endpoint=hf_endpoint,
                        hf_token=hf_token,
                        hf_timeout_seconds=hf_timeout_seconds,
                        blocked_datasets=blocked_datasets,
                        storage_clients=storage_clients,
                    )
                    revision = parquet_metadata_response["dataset_git_revision"]
                    if parquet_metadata_response["http_status"] != HTTPStatus.OK:
                        return get_json_error_response(
                            content=parquet_metadata_response["content"],
                            status_code=parquet_metadata_response["http_status"],
                            max_age=max_age_short,
                            error_code=parquet_metadata_response["error_code"],
                            revision=revision,
                        )
                    content_parquet_metadata = parquet_metadata_response["content"]
                    try:
                        split_parquet_files = get_split_parquet_files(
                            content_parquet_metadata["parquet_files_metadata"], config=config, split=split
                        )
                    except EmptyParquetMetadataError:
                        raise ResponseNotFoundError("Not found.") from None
                    index_file_location, partial = await get_index_file_location_and_build_if_missing(
                        duckdb_index_file_directory=duckdb_index_file_directory,
                        dataset=dataset,
                        config=config,
                        split=split,
                        revision=revision,
                        hf_token=hf_token,
                        max_split_size_bytes=max_split_size_bytes,
                        extensions_directory=extensions_directory,
                        parquet_metadata_directory=parquet_metadata_directory,
                        split_parquet_files=split_parquet_files,
                        features=content_parquet_metadata["features"],
                        shared_index_directory=shared_index_directory,
                    )
                    # features must contain the row idx column for full_text_search
                    features = Features.from_dict(content_parquet_metadata["features"])
                    features[ROW_IDX_COLUMN] = Value("int64")
                    columns = list(features.keys())

                with StepProfiler(method="filter_endpoint", step="execute filter query"):
                    try:
                        num_rows_total, pa_table = await anyio.to_thread.run_sync(
                            execute_filter_query,
                            index_file_location,
                            columns,
                            where,
                            orderby,
                            length,
                            offset,
                            extensions_directory,
                        )
                    except OSError as err:
                        # The index file is corrupted (e.g., from an interrupted build).
                        # Clean it up so the next request triggers a rebuild.
                        logger.warning(
                            "Corrupted index file for %s/%s/%s: %s. Removing and will rebuild on next request.",
                            dataset,
                            config,
                            split,
                            err,
                        )
                        try:
                            import os

                            os.remove(index_file_location)
                        except OSError:
                            pass  # File might already be removed
                        raise UnprocessableIndexError(
                            f"The dataset index is corrupted and being rebuilt: {err}"
                        ) from err
                    # no need to do it every time
                    # TODO: Will be moved to another process in parallel
                    if random.random() < clean_cache_proba:  # nosec
                        with StepProfiler(method="filter_endpoint", step="clean old indexes"):
                            clean_dir(
                                duckdb_index_file_directory,
                                expiredTimeIntervalSeconds,
                            )
                with StepProfiler(method="filter_endpoint", step="create response"):
                    response = await create_response(
                        dataset=dataset,
                        revision=revision,
                        config=config,
                        split=split,
                        storage_client=cached_assets_storage_client,
                        hf_endpoint=hf_endpoint,
                        hf_token=hf_token,
                        pa_table=pa_table,
                        offset=offset,
                        features=features or Features.from_arrow_schema(pa_table.schema),
                        num_rows_total=num_rows_total,
                        partial=partial,
                        use_row_idx_column=True,
                    )
                with StepProfiler(method="filter_endpoint", step="generate the OK response"):
                    return get_json_ok_response(content=response, max_age=max_age_long, revision=revision)
            except Exception as e:
                error = (
                    e
                    if isinstance(e, (ApiError, ParquetBrotliCompressionNotSupportedError))
                    else UnexpectedApiError("Unexpected error.", e)
                )
                with StepProfiler(method="filter_endpoint", step="generate API error response"):
                    return get_json_api_error_response(error=error, max_age=max_age_short, revision=revision)

    return filter_endpoint


def execute_filter_query(
    index_file_location: str,
    columns: list[str],
    where: str,
    orderby: str,
    limit: int,
    offset: int,
    extensions_directory: Optional[str] = None,
) -> tuple[int, pa.Table]:
    with duckdb_connect(
        database=index_file_location, extensions_directory=extensions_directory, read_only=True
    ) as con:
        filter_query = FILTER_QUERY.format(
            columns=",".join([key_sql(column) for column in columns]),
            where=f"WHERE {where}" if where else "",
            orderby=f"ORDER BY {orderby}" if orderby else "",
            limit=limit,
            offset=offset,
        )
        filter_count_query = FILTER_COUNT_QUERY.format(where=f"WHERE {where}" if where else "")
        try:
            pa_table = con.sql(filter_query).arrow().read_all()
            num_rows_total = con.sql(filter_count_query).fetchall()[0][0]
        except duckdb.Error as err:
            raise InvalidParameterError(message="A query parameter is invalid") from err
    return num_rows_total, pa_table


def validate_query_parameter(parameter_value: str, parameter_name: Literal["where", "orderby"]) -> None:
    if SQL_INVALID_SYMBOLS_PATTERN.search(parameter_value) or (
        parameter_value and not SQL_PARAMETER_PATTERNS[parameter_name].fullmatch(parameter_value)
    ):
        raise InvalidParameterError(message=f"Parameter '{parameter_name}' contains errors or invalid symbols")
