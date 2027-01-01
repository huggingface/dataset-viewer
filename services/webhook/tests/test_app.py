# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.


import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from webhook.app import create_app_with_config
from webhook.config import AppConfig, WebhookConfig

from .signing_helpers import SigningKeyPair


@pytest.fixture(scope="module")
def client(monkeypatch_session: pytest.MonkeyPatch, app_config: AppConfig) -> TestClient:
    return TestClient(create_app_with_config(app_config=app_config))


def test_cors(client: TestClient) -> None:
    origin = "http://localhost:3000"
    method = "GET"
    header = "X-Requested-With"
    response = client.options(
        "/webhook",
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


def test_webhook_rejects_unsigned(client: TestClient) -> None:
    payload = {"event": "add", "repo": {"type": "dataset", "name": "org/dataset", "private": False}, "scope": "repo"}
    assert client.post("/webhook", json=payload).status_code == 401


def test_webhook_signed_request_through_app_factory(app_config: AppConfig) -> None:
    endpoint_id = "632c22b3df82fca9e3b46154"
    key = SigningKeyPair.generate()
    jwks_body = json.dumps({"keys": [key.to_jwk()]}).encode("utf-8")

    class _JwksHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/api/keys/webhooks" else 404)
            self.end_headers()
            if self.path == "/api/keys/webhooks":
                self.wfile.write(jwks_body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _JwksHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        signed_config = replace(
            app_config,
            common=replace(app_config.common, hf_endpoint=f"http://127.0.0.1:{server.server_port}"),
            webhook=WebhookConfig(endpoint_id=endpoint_id),
        )
        raw_body = json.dumps(
            {"event": "add", "repo": {"type": "dataset", "name": "org/dataset", "private": False}, "scope": "repo"}
        ).encode("utf-8")
        headers = {
            **key.sign_headers(
                body=raw_body, endpoint_id=endpoint_id, webhook_id="msg_app_1", timestamp=int(time.time())
            ),
            "content-type": "application/json",
        }
        signed_client = TestClient(create_app_with_config(app_config=signed_config))
        with patch("webhook.routes.webhook.process_payload") as mock_process:
            assert signed_client.post("/webhook", content=raw_body, headers=headers).status_code == 200
            assert signed_client.post("/webhook", content=raw_body, headers=headers).status_code == 401
            mock_process.assert_called_once()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
