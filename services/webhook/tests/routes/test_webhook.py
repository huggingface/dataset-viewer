# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import json
from collections.abc import Mapping
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from webhook.app import create_app_with_config
from webhook.config import AppConfig, WebhookConfig
from webhook.routes.webhook import (
    MoonWebhookV2Payload,
    UpdatedRefDict,
    create_webhook_endpoint,
    parse_payload,
    process_payload,
)
from webhook.signature import WebhookSignatureVerifier

from ..signing_helpers import SigningKeyPair


@pytest.mark.parametrize(
    "payload,raises",
    [
        (
            {"event": "add", "repo": {"type": "dataset", "name": "webhook-test", "gitalyUid": "123"}, "scope": "repo"},
            False,
        ),
        (
            {
                "event": "move",
                "movedTo": "webhook-test",
                "repo": {"type": "dataset", "name": "previous-name", "gitalyUid": "123"},
                "scope": "repo",
            },
            False,
        ),
        ({"event": "add", "repo": {"type": "dataset", "name": "webhook-test"}, "scope": "repo"}, False),
        (
            {
                "event": "doesnotexist",
                "repo": {"type": "dataset", "name": "webhook-test", "gitalyUid": "123"},
                "scope": "repo",
            },
            True,
        ),
        (
            {
                "event": "update",
                "scope": "repo.content",
                "repo": {
                    "type": "dataset",
                    "name": "AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                    "id": "63bab13ae0f4fee16cebf084",
                    "private": False,
                    "url": {
                        "web": "https://huggingface.co/datasets/AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                        "api": "https://huggingface.co/api/datasets/AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                    },
                    "headSha": "c926e6ce93cbd5a6eaf0895abd48776cc5bae638",
                    "gitalyUid": "c5afeca93171cfa1f6c138ef683df4a53acffd8c86283ab8e7e338df369d2fff",
                    "authorId": "6394b8740b746ac6a969bd51",
                    "tags": [],
                },
                "webhook": {"id": "632c22b3df82fca9e3b46154", "version": 2},
            },
            False,
        ),
        (
            {
                "event": "update",
                "repo": {"type": "dataset", "name": "AresEkb/prof_standards_sbert_large_mt_nlu_ru", "headSha": "abc"},
                "scope": "repo.content",
            },
            False,
        ),
    ],
)
def test_parse_payload(
    payload: Mapping[str, Any],
    raises: bool,
) -> None:
    if raises:
        with pytest.raises(Exception):
            parse_payload(payload)
    else:
        parse_payload(payload)


@pytest.mark.parametrize(
    "payload,does_update",
    [
        (
            {
                "event": "add",
                "repo": {"type": "dataset", "name": "webhook-test", "gitalyUid": "123", "private": False},
                "scope": "repo",
            },
            True,
        ),
        (
            {
                "event": "move",
                "movedTo": "webhook-test",
                "repo": {"type": "dataset", "name": "previous-name", "gitalyUid": "123", "private": False},
                "scope": "repo",
            },
            True,
        ),
        (
            {"event": "add", "repo": {"type": "dataset", "name": "webhook-test", "private": False}, "scope": "repo"},
            True,
        ),
        (
            {
                "event": "doesnotexist",
                "repo": {"type": "dataset", "name": "webhook-test", "gitalyUid": "123", "private": False},
                "scope": "repo",
            },
            False,
        ),
        (
            {
                "event": "update",
                "scope": "repo.content",
                "repo": {
                    "type": "dataset",
                    "name": "AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                    "id": "63bab13ae0f4fee16cebf084",
                    "private": False,
                    "url": {
                        "web": "https://huggingface.co/datasets/AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                        "api": "https://huggingface.co/api/datasets/AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                    },
                    "headSha": "c926e6ce93cbd5a6eaf0895abd48776cc5bae638",
                    "gitalyUid": "c5afeca93171cfa1f6c138ef683df4a53acffd8c86283ab8e7e338df369d2fff",
                    "authorId": "6394b8740b746ac6a969bd51",
                    "tags": [],
                },
                "webhook": {"id": "632c22b3df82fca9e3b46154", "version": 2},
            },
            True,
        ),
        (
            {
                "event": "update",
                "repo": {
                    "type": "dataset",
                    "name": "AresEkb/prof_standards_sbert_large_mt_nlu_ru",
                    "headSha": "abc",
                    "private": False,
                },
                "scope": "repo.content",
            },
            True,
        ),
        (
            {
                "event": "add",
                "scope": "discussion.comment",
                "repo": {
                    "type": "dataset",
                    "name": "allenai/c4",
                    "id": "621ffdd236468d709f182a80",
                    "private": False,
                    "url": {
                        "web": "https://huggingface.co/datasets/allenai/c4",
                        "api": "https://huggingface.co/api/datasets/allenai/c4",
                    },
                    "gitalyUid": "efe8f46938ffc097e3451ddd714b6e95d2aed3bf0b33ee13b48674103ae98292",
                    "authorId": "5e70f3648ce3c604d78fe132",
                    "tags": [],
                },
                "discussion": {
                    "id": "659e0e0f1723f371c9ee8745",
                    "title": "Cannot load dataset from hf hub",
                    "url": {
                        "web": "https://huggingface.co/datasets/allenai/c4/discussions/7",
                        "api": "https://huggingface.co/api/datasets/allenai/c4/discussions/7",
                    },
                    "status": "open",
                    "author": {"id": "649e3f263914db6cf8e8ab1f"},
                    "num": 7,
                    "isPullRequest": False,
                },
                "comment": {
                    "id": "659ec0352ede35f008a65c2b",
                    "author": {"id": "5e9ecfc04957053f60648a3e"},
                    "content": 'Hi ! The \'allenai--c4\' configuration doesn"t exist for this dataset (it"s a legacy scheme from old versions of the `datasets` library)\n\nYou can try this instead:\n\n```python\nfrom datasets import load_dataset\ntraindata = load_dataset(\n "allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train"\n)\nvaldata = load_dataset(\n "allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation"\n)\n```',
                    "hidden": False,
                    "url": {
                        "web": "https://huggingface.co/datasets/allenai/c4/discussions/7#659ec0352ede35f008a65c2b"
                    },
                },
                "webhook": {"id": "632c22b3df82fca9e3b46154", "version": 2},
            },
            False,
        ),
    ],
)
def test_process_payload(
    payload: MoonWebhookV2Payload,
    does_update: bool,
) -> None:
    with patch("webhook.routes.webhook.delete_dataset") as mock_delete_dataset:
        with patch("webhook.routes.webhook.update_dataset") as mock_update_dataset:
            process_payload(payload, blocked_datasets=[], hf_endpoint="https://huggingface.co")
            assert mock_delete_dataset.call_count == int(does_update)
            assert mock_update_dataset.call_count == int(does_update)


@pytest.mark.parametrize("event", ["update", "move"])
def test_process_payload_keeps_the_ref_branches(event: str) -> None:
    payload: MoonWebhookV2Payload = {
        **_update_payload([]),
        "event": event,  # type: ignore[typeddict-item]
        "movedTo": "org/new-name" if event == "move" else None,
    }
    with (
        patch("webhook.routes.webhook.get_current_revision", return_value="old-head"),
        patch("webhook.routes.webhook.delete_dataset") as mock_delete_dataset,
        patch("webhook.routes.webhook.update_dataset") as mock_update_dataset,
    ):
        process_payload(payload, blocked_datasets=[], hf_endpoint="https://huggingface.co", committer_hf_token="token")
    mock_delete_dataset.assert_called_once_with(dataset="org/dataset", storage_clients=None)
    assert mock_update_dataset.call_args.kwargs["committer_hf_token"] == "token"


def _update_payload(updated_refs: list[UpdatedRefDict]) -> MoonWebhookV2Payload:
    return {
        "event": "update",
        "movedTo": None,
        "scope": "repo.content",
        "repo": {"type": "dataset", "name": "org/dataset", "private": False, "headSha": "new-head"},
        "updatedRefs": updated_refs,
        "updatedConfig": None,
    }


CONVERT_REFS: list[UpdatedRefDict] = [
    {"ref": "refs/convert/parquet", "oldSha": "a", "newSha": "b"},
    {"ref": "refs/convert/duckdb", "oldSha": "c", "newSha": "d"},
]


@pytest.mark.parametrize(
    "updated_refs,current_revision,does_delete,does_update",
    [
        # a worker committed to refs/convert/*: nothing to do
        (CONVERT_REFS[:1], "new-head", False, False),
        (CONVERT_REFS, "new-head", False, False),
        # the webhook of the last commit on main was missed: update the dataset without deleting it
        (CONVERT_REFS[:1], "old-head", False, True),
        (CONVERT_REFS, "old-head", False, True),
        ([{"ref": None, "oldSha": "a", "newSha": "b"}], "new-head", False, False),
        (
            [
                {"ref": "refs/convert/parquet", "oldSha": "a", "newSha": "b"},
                {"ref": "refs/heads/dev", "oldSha": "c", "newSha": "d"},
            ],
            "old-head",
            True,
            True,
        ),
        ([{"ref": "refs/heads/dev", "oldSha": "c", "newSha": "d"}], "old-head", True, True),
    ],
)
def test_process_payload_convert_refs(
    updated_refs: list[UpdatedRefDict], current_revision: str, does_delete: bool, does_update: bool
) -> None:
    with (
        patch("webhook.routes.webhook.get_current_revision", return_value=current_revision),
        patch("webhook.routes.webhook.delete_dataset") as mock_delete_dataset,
        patch("webhook.routes.webhook.update_dataset") as mock_update_dataset,
    ):
        process_payload(_update_payload(updated_refs), blocked_datasets=[], hf_endpoint="https://huggingface.co")
        assert mock_delete_dataset.call_count == int(does_delete)
        assert mock_update_dataset.call_count == int(does_update)


EXPECTED_ENDPOINT_ID = "ep_test_webhook"
FIXED_NOW = 1_700_000_050.0
VALID_WEBHOOK_PAYLOAD: dict[str, Any] = {
    "event": "add",
    "repo": {"type": "dataset", "name": "org/dataset", "private": False},
    "scope": "repo",
}


def _create_route_client(
    *,
    hf_webhook_secret: Optional[str] = None,
    signature_verifier: Optional[WebhookSignatureVerifier] = None,
    max_body_bytes: Optional[int] = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    endpoint_kwargs: dict[str, Any] = {
        "blocked_datasets": [],
        "hf_endpoint": "https://huggingface.co",
        "hf_webhook_secret": hf_webhook_secret,
        "signature_verifier": signature_verifier,
    }
    if max_body_bytes is not None:
        endpoint_kwargs["max_body_bytes"] = max_body_bytes
    app = Starlette(
        routes=[
            Route(
                "/webhook",
                endpoint=create_webhook_endpoint(**endpoint_kwargs),
                methods=["POST"],
            )
        ]
    )
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def _create_verifier_with_keys(
    keys: list[dict[str, Any]],
    *,
    status_code: int = 200,
    endpoint_id: str = EXPECTED_ENDPOINT_ID,
) -> WebhookSignatureVerifier:
    def handler(_request: httpx.Request) -> httpx.Response:
        if status_code != 200:
            return httpx.Response(status_code, text="error")
        return httpx.Response(200, json={"keys": keys})

    return WebhookSignatureVerifier(
        hf_endpoint="https://huggingface.co",
        endpoint_id=endpoint_id,
        transport=httpx.MockTransport(handler),
        wall_clock=lambda: FIXED_NOW,
        monotonic_clock=lambda: 1000.0,
    )


def test_webhook_route_valid_mldsa65_signature_and_replay() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(hf_webhook_secret="legacy-secret", signature_verifier=verifier)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD, separators=(",", ":")).encode("utf-8")
    headers = key.sign_headers(
        body=raw_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-route-1",
        timestamp=int(FIXED_NOW),
    )

    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "content-type": "application/json"},
        )
        assert resp.status_code == 200, resp.text
        assert mock_process.call_count == 1

        # Replaying the exact same delivery must fail with 401 and not re-process
        resp_replay = client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "content-type": "application/json"},
        )
        assert resp_replay.status_code == 401, resp_replay.text
        assert mock_process.call_count == 1


def test_webhook_route_binds_configured_endpoint_id_never_request_headers() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(signature_verifier=verifier)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD).encode("utf-8")

    # Signature bound to configured WEBHOOK_ENDPOINT_ID succeeds even with spoofed headers
    good_headers = key.sign_headers(
        body=raw_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-ep-1",
        timestamp=int(FIXED_NOW),
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={
                **good_headers,
                "X-Webhook-Endpoint-Id": "ep_attacker",
                "Host": "evil.example.com",
                "X-Forwarded-Proto": "http",
                "content-type": "application/json",
            },
        )
        assert resp.status_code == 200, resp.text
        assert mock_process.call_count == 1

    # Signature bound to a different endpoint_id (even if advertised in request headers) is rejected
    evil_headers = key.sign_headers(
        body=raw_body,
        endpoint_id="ep_attacker",
        webhook_id="msg-ep-2",
        timestamp=int(FIXED_NOW),
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={
                **evil_headers,
                "X-Webhook-Endpoint-Id": "ep_attacker",
                "content-type": "application/json",
            },
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0


def test_webhook_route_no_downgrade_to_secret_when_signature_present() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(hf_webhook_secret="legacy-secret", signature_verifier=verifier)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD).encode("utf-8")

    # Invalid signature (wrong FIPS 204 context) + valid x-webhook-secret must NOT fall back to secret
    bad_headers = key.sign_headers(
        body=raw_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-bad-ctx",
        timestamp=int(FIXED_NOW),
        context=b"",
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={**bad_headers, "x-webhook-secret": "legacy-secret", "content-type": "application/json"},
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0

    # Partial signature headers (Webhook-Signature without Webhook-Id/Timestamp) must NOT fall back to secret
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={
                "Webhook-Signature": bad_headers["Webhook-Signature"],
                "x-webhook-secret": "legacy-secret",
                "content-type": "application/json",
            },
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0

    # Empty Webhook-Signature header must NOT fall back to secret
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={
                "Webhook-Signature": "",
                "x-webhook-secret": "legacy-secret",
                "content-type": "application/json",
            },
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0


def test_webhook_route_signed_request_falls_back_to_secret_when_endpoint_id_unset() -> None:
    key = SigningKeyPair.generate()
    client = _create_route_client(hf_webhook_secret="legacy-secret", signature_verifier=None)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD).encode("utf-8")
    headers = key.sign_headers(body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, timestamp=int(FIXED_NOW))

    # Safe rollout: when WEBHOOK_ENDPOINT_ID is unset, ignore Webhook-Signature and use X-Webhook-Secret
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "x-webhook-secret": "legacy-secret", "content-type": "application/json"},
        )
        assert resp.status_code == 200, resp.text
        assert mock_process.call_count == 1

    # Missing or wrong X-Webhook-Secret is still rejected when WEBHOOK_ENDPOINT_ID is unset
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_missing = client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "content-type": "application/json"},
        )
        assert resp_missing.status_code == 400, resp_missing.text
        resp_wrong = client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "x-webhook-secret": "wrong", "content-type": "application/json"},
        )
        assert resp_wrong.status_code == 400, resp_wrong.text
        assert mock_process.call_count == 0

    # If neither WEBHOOK_ENDPOINT_ID nor secret is configured, signed request is rejected
    unconfigured_client = _create_route_client(hf_webhook_secret=None, signature_verifier=None)
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_unconf = unconfigured_client.post(
            "/webhook",
            content=raw_body,
            headers={**headers, "content-type": "application/json"},
        )
        assert resp_unconf.status_code == 400, resp_unconf.text
        assert mock_process.call_count == 0


def test_webhook_route_tampered_body_expired_and_jwks_unavailable() -> None:
    key = SigningKeyPair.generate()
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD).encode("utf-8")

    # Tampered body
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(signature_verifier=verifier)
    headers = key.sign_headers(
        body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, webhook_id="msg-tamper", timestamp=int(FIXED_NOW)
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body + b" ",
            headers={**headers, "content-type": "application/json"},
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0

    # Expired signature (> 5 minutes old)
    expired_headers = key.sign_headers(
        body=raw_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        timestamp=int(FIXED_NOW) - 301,
        webhook_id="msg-expired",
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            content=raw_body,
            headers={**expired_headers, "content-type": "application/json"},
        )
        assert resp.status_code == 401, resp.text
        assert mock_process.call_count == 0

    # JWKS unavailable -> 503
    unavail_verifier = _create_verifier_with_keys([], status_code=503)
    unavail_client = _create_route_client(signature_verifier=unavail_verifier)
    valid_headers = key.sign_headers(
        body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, webhook_id="msg-unavail", timestamp=int(FIXED_NOW)
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = unavail_client.post(
            "/webhook",
            content=raw_body,
            headers={**valid_headers, "content-type": "application/json"},
        )
        assert resp.status_code == 503, resp.text
        assert mock_process.call_count == 0


def test_webhook_route_legacy_secret_fallback_and_unconfigured_rejection() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(hf_webhook_secret="legacy-secret", signature_verifier=verifier)

    # Unsigned request with valid legacy secret succeeds during dual-mode rollout
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = client.post(
            "/webhook",
            json=VALID_WEBHOOK_PAYLOAD,
            headers={"x-webhook-secret": "legacy-secret"},
        )
        assert resp.status_code == 200, resp.text
        assert mock_process.call_count == 1

    # Unsigned request with wrong or missing legacy secret is rejected
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_missing = client.post("/webhook", json=VALID_WEBHOOK_PAYLOAD)
        assert resp_missing.status_code == 400
        resp_wrong = client.post("/webhook", json=VALID_WEBHOOK_PAYLOAD, headers={"x-webhook-secret": "wrong"})
        assert resp_wrong.status_code == 400
        assert mock_process.call_count == 0

    # Unsigned request when hf_webhook_secret is unset (even if signature_verifier is configured) is rejected
    signed_only_client = _create_route_client(hf_webhook_secret=None, signature_verifier=verifier)
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = signed_only_client.post(
            "/webhook",
            json=VALID_WEBHOOK_PAYLOAD,
            headers={"x-webhook-secret": "legacy-secret"},
        )
        assert resp.status_code == 400
        assert mock_process.call_count == 0


def test_webhook_route_process_payload_failure_allows_redelivery() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    client = _create_route_client(signature_verifier=verifier, raise_server_exceptions=False)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD, separators=(",", ":")).encode("utf-8")
    headers = key.sign_headers(
        body=raw_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-transient-500",
        timestamp=int(FIXED_NOW),
    )

    # First delivery fails transiently in process_payload -> 500 and must NOT poison replay cache
    with patch("webhook.routes.webhook.process_payload", side_effect=RuntimeError("transient error")) as mock_fail:
        resp_err = client.post("/webhook", content=raw_body, headers={**headers, "content-type": "application/json"})
        assert resp_err.status_code == 500
        assert mock_fail.call_count == 1

    # Redelivery with the exact same Webhook-Id succeeds -> 200 and now records replay
    with patch("webhook.routes.webhook.process_payload") as mock_ok:
        resp_ok = client.post("/webhook", content=raw_body, headers={**headers, "content-type": "application/json"})
        assert resp_ok.status_code == 200, resp_ok.text
        assert mock_ok.call_count == 1

        # Subsequent replay after successful processing is rejected with 401
        resp_replay = client.post(
            "/webhook", content=raw_body, headers={**headers, "content-type": "application/json"}
        )
        assert resp_replay.status_code == 401, resp_replay.text
        assert mock_ok.call_count == 1


def test_webhook_route_oversized_body_413_and_headers_validated_before_body() -> None:
    key = SigningKeyPair.generate()
    verifier = _create_verifier_with_keys([key.to_jwk()])
    max_bytes = 256
    client = _create_route_client(
        hf_webhook_secret="legacy-secret",
        signature_verifier=verifier,
        max_body_bytes=max_bytes,
    )
    oversized_body = b"{" + b" " * (max_bytes + 64) + b"}"

    # Valid headers + oversized body -> 413
    valid_headers = key.sign_headers(
        body=oversized_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-oversized",
        timestamp=int(FIXED_NOW),
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_413 = client.post(
            "/webhook",
            content=oversized_body,
            headers={**valid_headers, "content-type": "application/json"},
        )
        assert resp_413.status_code == 413, resp_413.text
        assert mock_process.call_count == 0

    # Invalid signature headers + oversized body -> 401 (headers rejected BEFORE reading body)
    expired_headers = key.sign_headers(
        body=oversized_body,
        endpoint_id=EXPECTED_ENDPOINT_ID,
        webhook_id="msg-oversized-expired",
        timestamp=int(FIXED_NOW) - 301,
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_401 = client.post(
            "/webhook",
            content=oversized_body,
            headers={**expired_headers, "content-type": "application/json"},
        )
        assert resp_401.status_code == 401, resp_401.text
        assert mock_process.call_count == 0

    # Unsigned request with valid secret + oversized body (both Content-Length and chunked stream) -> 413
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_secret_413 = client.post(
            "/webhook",
            content=oversized_body,
            headers={"x-webhook-secret": "legacy-secret", "content-type": "application/json"},
        )
        assert resp_secret_413.status_code == 413, resp_secret_413.text

        resp_stream_413 = client.post(
            "/webhook",
            content=iter([b"a" * 100, b"a" * 100, b"a" * 100]),
            headers={"x-webhook-secret": "legacy-secret", "content-type": "application/json"},
        )
        assert resp_stream_413.status_code == 413, resp_stream_413.text
        assert mock_process.call_count == 0


def test_webhook_route_5000_digit_timestamp_returns_401_and_key_miss_outage_returns_503() -> None:
    key1 = SigningKeyPair.generate()
    key2 = SigningKeyPair.generate()
    outage = False

    def handler(_request: httpx.Request) -> httpx.Response:
        if outage:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json={"keys": [key1.to_jwk()]})

    verifier = WebhookSignatureVerifier(
        hf_endpoint="https://huggingface.co",
        endpoint_id=EXPECTED_ENDPOINT_ID,
        transport=httpx.MockTransport(handler),
        wall_clock=lambda: FIXED_NOW,
        monotonic_clock=lambda: 1000.0,
    )
    client = _create_route_client(signature_verifier=verifier, raise_server_exceptions=False)
    raw_body = json.dumps(VALID_WEBHOOK_PAYLOAD).encode("utf-8")

    # 5,000-digit Webhook-Timestamp must return 401 (never 500)
    sig_token = key1.sign_token(
        body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, webhook_id="msg-5000", timestamp=int(FIXED_NOW)
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_huge = client.post(
            "/webhook",
            content=raw_body,
            headers={
                "Webhook-Id": "msg-5000",
                "Webhook-Timestamp": "1" + "0" * 4999,
                "Webhook-Signature": sig_token,
                "content-type": "application/json",
            },
        )
        assert resp_huge.status_code == 401, resp_huge.text
        assert mock_process.call_count == 0

    # Seed cache with key1, then simulate Hub JWKS outage and a request signed with rotated key2 -> 503
    h1 = key1.sign_headers(
        body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, webhook_id="msg-seed", timestamp=int(FIXED_NOW)
    )
    with patch("webhook.routes.webhook.process_payload"):
        assert client.post("/webhook", content=raw_body, headers=h1).status_code == 200

    outage = True
    h2 = key2.sign_headers(
        body=raw_body, endpoint_id=EXPECTED_ENDPOINT_ID, webhook_id="msg-key2", timestamp=int(FIXED_NOW)
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_503 = client.post("/webhook", content=raw_body, headers=h2)
        assert resp_503.status_code == 503, resp_503.text
        assert mock_process.call_count == 0


def test_app_lifespan_prewarms_jwks_non_fatally() -> None:
    app_config = AppConfig(webhook=WebhookConfig(endpoint_id=EXPECTED_ENDPOINT_ID))
    mock_resource = MagicMock()
    mock_resource.is_available.return_value = True

    with (
        patch("webhook.app.CacheMongoResource", return_value=mock_resource),
        patch("webhook.app.QueueMongoResource", return_value=mock_resource),
        patch("webhook.app.StorageClient"),
        patch.object(WebhookSignatureVerifier, "warm", new_callable=AsyncMock, return_value=False) as mock_warm,
    ):
        app = create_app_with_config(app_config=app_config)
        with TestClient(app) as client:
            assert client.get("/healthcheck").status_code == 200
        mock_warm.assert_awaited_once()


def test_webhook_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEBHOOK_ENDPOINT_ID", raising=False)
    assert WebhookConfig.from_env().endpoint_id is None

    monkeypatch.setenv("WEBHOOK_ENDPOINT_ID", "   ")
    assert WebhookConfig.from_env().endpoint_id is None

    monkeypatch.setenv("WEBHOOK_ENDPOINT_ID", f" {EXPECTED_ENDPOINT_ID} ")
    assert WebhookConfig.from_env().endpoint_id == EXPECTED_ENDPOINT_ID
