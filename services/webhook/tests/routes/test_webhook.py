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

from ..signing_helpers import DEFAULT_ENDPOINT_ID, FIXED_NOW, SigningKeyPair, make_verifier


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


_KEY1 = SigningKeyPair.generate()
_KEY2 = SigningKeyPair.generate()
RAW_PAYLOAD = json.dumps(
    {"event": "add", "repo": {"type": "dataset", "name": "org/dataset", "private": False}, "scope": "repo"},
    separators=(",", ":"),
).encode("utf-8")


def _route_client(
    verifier: Optional[WebhookSignatureVerifier],
    *,
    max_body_bytes: Optional[int] = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    kwargs: dict[str, Any] = {
        "blocked_datasets": [],
        "hf_endpoint": "https://huggingface.co",
        "signature_verifier": verifier,
    }
    if max_body_bytes is not None:
        kwargs["max_body_bytes"] = max_body_bytes
    return TestClient(
        Starlette(routes=[Route("/webhook", endpoint=create_webhook_endpoint(**kwargs), methods=["POST"])]),
        raise_server_exceptions=raise_server_exceptions,
    )


def test_webhook_route_valid_signature_replay_and_endpoint_id_binding() -> None:
    client = _route_client(make_verifier([_KEY1.to_jwk()]))
    headers = {**_KEY1.sign_headers(body=RAW_PAYLOAD, webhook_id="m-1"), "content-type": "application/json"}

    with patch("webhook.routes.webhook.process_payload") as mock_process:
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=headers).status_code == 200
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=headers).status_code == 401
        assert mock_process.call_count == 1

        # Succeeds with spoofed request headers when signed for configured endpoint_id
        good = _KEY1.sign_headers(body=RAW_PAYLOAD, webhook_id="m-ep-1")
        spoofed = {**good, "X-Webhook-Endpoint-Id": "ep_attacker", "Host": "evil.example", "X-Forwarded-Proto": "http"}
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=spoofed).status_code == 200
        assert mock_process.call_count == 2

        # Rejects signature bound to attacker endpoint_id even if advertised in headers
        evil = _KEY1.sign_headers(body=RAW_PAYLOAD, endpoint_id="ep_attacker", webhook_id="m-ep-2")
        resp = client.post("/webhook", content=RAW_PAYLOAD, headers={**evil, "X-Webhook-Endpoint-Id": "ep_attacker"})
        assert resp.status_code == 401 and mock_process.call_count == 2


@pytest.mark.parametrize(
    "case",
    [
        "unsigned",
        "legacy_secret",
        "wrong_context",
        "partial_headers",
        "empty_sig",
        "tampered_body",
        "expired",
        "ts_5000",
    ],
)
def test_webhook_route_401_rejections(case: str) -> None:
    client = _route_client(make_verifier([_KEY1.to_jwk()]), raise_server_exceptions=False)
    body = RAW_PAYLOAD
    headers: dict[str, str] = {"content-type": "application/json"}
    if case == "legacy_secret":
        headers["x-webhook-secret"] = "legacy-secret"
    elif case == "wrong_context":
        headers.update(_KEY1.sign_headers(body=body, webhook_id="m-ctx", context=b""))
        headers["x-webhook-secret"] = "legacy-secret"
    elif case == "partial_headers":
        headers["Webhook-Signature"] = _KEY1.sign_token(body=body, webhook_id="m-partial")
    elif case == "empty_sig":
        headers["Webhook-Signature"] = ""
    elif case == "tampered_body":
        headers.update(_KEY1.sign_headers(body=body, webhook_id="m-tamper"))
        body = body + b" "
    elif case == "expired":
        headers.update(_KEY1.sign_headers(body=body, webhook_id="m-exp", timestamp=int(FIXED_NOW) - 301))
    elif case == "ts_5000":
        headers.update(
            {
                "Webhook-Id": "m-5000",
                "Webhook-Timestamp": "1" + "0" * 4999,
                "Webhook-Signature": _KEY1.sign_token(body=body, webhook_id="m-5000"),
            }
        )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        assert client.post("/webhook", content=body, headers=headers).status_code == 401
        assert mock_process.call_count == 0


def test_webhook_route_unconfigured_and_process_failure_redelivery() -> None:
    unconf = _route_client(None)
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        assert (
            unconf.post("/webhook", content=RAW_PAYLOAD, headers=_KEY1.sign_headers(body=RAW_PAYLOAD)).status_code
            == 401
        )
        assert unconf.post("/webhook", content=RAW_PAYLOAD).status_code == 401
        assert mock_process.call_count == 0

    client = _route_client(make_verifier([_KEY1.to_jwk()]), raise_server_exceptions=False)
    headers = {**_KEY1.sign_headers(body=RAW_PAYLOAD, webhook_id="msg-500"), "content-type": "application/json"}
    with patch("webhook.routes.webhook.process_payload", side_effect=RuntimeError("transient")) as mock_fail:
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=headers).status_code == 500
        assert mock_fail.call_count == 1
    with patch("webhook.routes.webhook.process_payload") as mock_ok:
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=headers).status_code == 200
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=headers).status_code == 401
        assert mock_ok.call_count == 1


def test_webhook_route_oversized_body_413_and_header_check_before_body() -> None:
    client = _route_client(make_verifier([_KEY1.to_jwk()]), max_body_bytes=256)
    big = b"{" + b" " * 320 + b"}"
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp_big = client.post("/webhook", content=big, headers=_KEY1.sign_headers(body=big, webhook_id="m-big"))
        assert resp_big.status_code == 413
        stream_h = _KEY1.sign_headers(body=b"a" * 300, webhook_id="m-stream")
        assert client.post("/webhook", content=iter([b"a" * 100] * 3), headers=stream_h).status_code == 413
        # Invalid/missing headers fail with 401 BEFORE body limit check
        expired = _KEY1.sign_headers(body=big, webhook_id="m-big-exp", timestamp=int(FIXED_NOW) - 301)
        assert client.post("/webhook", content=big, headers=expired).status_code == 401
        assert client.post("/webhook", content=big).status_code == 401
        assert mock_process.call_count == 0


def test_webhook_route_jwks_unavailable_and_key_miss_outage_503() -> None:
    unavail = _route_client(make_verifier([], status_code=503))
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        resp = unavail.post("/webhook", content=RAW_PAYLOAD, headers=_KEY1.sign_headers(body=RAW_PAYLOAD))
        assert resp.status_code == 503 and mock_process.call_count == 0

    outage = False
    client = _route_client(
        make_verifier(
            lambda _req: httpx.Response(503) if outage else httpx.Response(200, json={"keys": [_KEY1.to_jwk()]})
        )
    )
    with patch("webhook.routes.webhook.process_payload") as mock_process:
        h1 = _KEY1.sign_headers(body=RAW_PAYLOAD, webhook_id="m1")
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=h1).status_code == 200
        outage = True
        h2 = _KEY2.sign_headers(body=RAW_PAYLOAD, webhook_id="m2")
        assert client.post("/webhook", content=RAW_PAYLOAD, headers=h2).status_code == 503
        assert mock_process.call_count == 1


def test_app_lifespan_prewarms_jwks_non_fatally_and_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_resource = MagicMock()
    mock_resource.is_available.return_value = True
    with (
        patch("webhook.app.CacheMongoResource", return_value=mock_resource),
        patch("webhook.app.QueueMongoResource", return_value=mock_resource),
        patch("webhook.app.StorageClient"),
        patch.object(WebhookSignatureVerifier, "warm", new_callable=AsyncMock, return_value=False) as mock_warm,
    ):
        app = create_app_with_config(AppConfig(webhook=WebhookConfig(endpoint_id=DEFAULT_ENDPOINT_ID)))
        with TestClient(app) as client:
            assert client.get("/healthcheck").status_code == 200
        mock_warm.assert_awaited_once()

    monkeypatch.delenv("WEBHOOK_ENDPOINT_ID", raising=False)
    assert WebhookConfig.from_env().endpoint_id is None
    monkeypatch.setenv("WEBHOOK_ENDPOINT_ID", "   ")
    assert WebhookConfig.from_env().endpoint_id is None
    monkeypatch.setenv("WEBHOOK_ENDPOINT_ID", f" {DEFAULT_ENDPOINT_ID} ")
    assert WebhookConfig.from_env().endpoint_id == DEFAULT_ENDPOINT_ID
