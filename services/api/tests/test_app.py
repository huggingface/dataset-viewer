# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

from http import HTTPStatus
from typing import Optional
from unittest.mock import AsyncMock, patch

import pytest
from libcommon.simple_cache import upsert_response
from starlette.testclient import TestClient

from api.app import create_app_with_config
from api.config import AppConfig, EndpointConfig


@pytest.fixture(scope="module")
def client(
    monkeypatch_session: pytest.MonkeyPatch, app_config: AppConfig, endpoint_config: EndpointConfig
) -> TestClient:
    return TestClient(create_app_with_config(app_config=app_config, endpoint_config=endpoint_config))


def test_cors(client: TestClient, first_dataset_endpoint: str) -> None:
    origin = "http://localhost:3000"
    method = "GET"
    header = "X-Requested-With"
    response = client.options(
        f"{first_dataset_endpoint}?dataset=dataset1",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": header,
        },
    )
    assert response.status_code == 200
    assert (
        origin in [o.strip() for o in response.headers["Access-Control-Allow-Origin"].split(",")]
        or response.headers["Access-Control-Allow-Origin"] == "*"
    )
    assert (
        header in [o.strip() for o in response.headers["Access-Control-Allow-Headers"].split(",")]
        or response.headers["Access-Control-Expose-Headers"] == "*"
    )
    assert (
        method in [o.strip() for o in response.headers["Access-Control-Allow-Methods"].split(",")]
        or response.headers["Access-Control-Expose-Headers"] == "*"
    )
    assert response.headers["Access-Control-Allow-Credentials"] == "true"


def test_get_healthcheck(client: TestClient) -> None:
    response = client.get("/healthcheck")
    assert response.status_code == 200
    assert response.text == "ok"


def test_get_endpoint(client: TestClient, first_dataset_endpoint: str) -> None:
    # missing parameter
    response = client.get(first_dataset_endpoint)
    assert response.status_code == 422
    # empty parameter
    response = client.get(f"{first_dataset_endpoint}?dataset=")
    assert response.status_code == 422


@pytest.mark.parametrize("dataset", (None, ""))
def test_get_dataset_missing_parameter(
    client: TestClient,
    dataset: Optional[str],
    first_dataset_endpoint: str,
) -> None:
    response = client.get(first_dataset_endpoint, params={"dataset": dataset, "config": None, "split": None})
    assert response.status_code == 422


# this test might fail someday, if `first_split_endpoint` fixture appears to be not an only-split-level endpoint
@pytest.mark.parametrize(
    "dataset,config,split",
    [
        (None, None, None),
        ("a", None, None),
        ("a", "b", None),
        ("a", "b", ""),
    ],
)
def test_get_split_missing_parameter(
    client: TestClient,
    dataset: Optional[str],
    config: Optional[str],
    split: Optional[str],
    first_split_endpoint: str,
) -> None:
    response = client.get(first_split_endpoint, params={"dataset": dataset, "config": config, "split": split})
    assert response.status_code == 422


def test_metrics(client: TestClient) -> None:
    response = client.get("/healthcheck")
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    lines = text.split("\n")
    # examples:
    # starlette_requests_total{method="GET",path_template="/metrics"} 1.0
    # method_steps_processing_time_seconds_sum{method="healthcheck_endpoint",step="all"} 1.6772013623267412e-05
    metrics = {
        parts[0]: float(parts[1]) for line in lines if line and line[0] != "#" and (parts := line.rsplit(" ", 1))
    }

    # the metrics should contain at least the following
    starlette_requests_metric = 'starlette_requests_total{method="GET",path_template="/metrics"}'
    steps_processing_time_metric = 'method_steps_processing_time_seconds_sum{method="healthcheck_endpoint",step="all"}'
    for name in [starlette_requests_metric, steps_processing_time_metric]:
        assert name in metrics, metrics
        assert metrics[name] > 0, metrics


def test_cached_dataset_error_stored_as_500_is_served_as_501(client: TestClient) -> None:
    dataset = "empty-dataset"
    content = {"error": "The dataset is empty."}
    upsert_response(
        kind="dataset-split-names",
        dataset=dataset,
        dataset_git_revision="revision",
        content=content,
        http_status=HTTPStatus.INTERNAL_SERVER_ERROR,
        error_code="EmptyDatasetError",
    )
    with patch("api.routes.endpoint.auth_check", new=AsyncMock()):
        response = client.get("/splits", params={"dataset": dataset})
    assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
    assert response.headers["X-Error-Code"] == "EmptyDatasetError"
    assert response.json() == content
