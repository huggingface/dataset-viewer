# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import base64
from typing import Any

import httpx2 as httpx
import pytest
from cryptography.hazmat.primitives import serialization
from starlette.datastructures import Headers

from webhook.signature import (
    MAX_SAFE_TIMESTAMP,
    MAX_SIGNATURE_CANDIDATES,
    MAX_SIGNATURE_HEADER_BYTES,
    MAX_SIGNATURE_TOKENS,
    V3H_SIGNATURE_BASE64_CHARS,
    HeaderMap,
    WebhookSignatureError,
    WebhookSignatureReplayError,
    WebhookSignatureUnavailableError,
    WebhookSignatureVerifier,
    parse_jwks,
    validate_endpoint_id,
)

from .signing_helpers import DEFAULT_ENDPOINT_ID, DEFAULT_HF_ENDPOINT, FIXED_NOW, Clock, SigningKeyPair, make_verifier

# Official known-answer test vectors from standard-webhooks/standard-webhooks#415
# (FIPS 204 pure ML-DSA-65, context="standard-webhooks/v3h")
_OFFICIAL_PRIMARY_PUB_STD_B64 = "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"
_OFFICIAL_JSON_SIG = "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"
_OFFICIAL_WRONG_CONTEXT_EMPTY_SIG = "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"
_OFFICIAL_MISSING_ENDPOINT_PREFIX_SIG = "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"

_KEY1 = SigningKeyPair.generate()
_KEY2 = SigningKeyPair.generate()
_KEY3 = SigningKeyPair.generate()


def _verify(verifier: WebhookSignatureVerifier, headers: HeaderMap, body: bytes = b"{}") -> str:
    return asyncio.run(verifier.verify(headers=headers, body=body))


def _no_fetch_verifier() -> WebhookSignatureVerifier:
    def fail(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("JWKS endpoint should not be called")

    return make_verifier(fail)


def test_validate_endpoint_id() -> None:
    for ok in ("ep_2fVZdC8Kx9TR4ZoCqHWt3NnLgRb", "65a1f2c3d4e5f6a7b8c9d0e1", "webhook-prod-1"):
        assert validate_endpoint_id(ok) == ok
    for bad in ("", "   ", " ep_lead", "ep_trail ", "ep.dot", "ep space", "ep\r\ninject", "ep\x00null"):
        with pytest.raises(ValueError):
            validate_endpoint_id(bad)


def test_parse_jwks_skips_unknown_and_malformed_entries() -> None:
    bad_payloads: tuple[Any, ...] = ([], {}, {"keys": "not-a-list"})
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            parse_jwks(bad)

    key2_no_use = {k: v for k, v in _KEY2.to_jwk().items() if k != "use"}
    parsed = parse_jwks(
        {
            "keys": [
                "not-a-dict",
                {"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "use": "sig", "x": "AAAA"},
                {"kty": "AKP", "alg": "ML-DSA-87", "use": "sig", "pub": "AAAA"},
                {"kty": "AKP", "alg": "ML-DSA-65", "use": "enc", "pub": _KEY1.pub_b64url},
                {"kty": "AKP", "alg": "ML-DSA-65", "key_ops": ["sign"], "pub": _KEY1.pub_b64url},
                {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "pub": 123},
                {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "pub": "short"},
                {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "pub": _KEY1.pub_b64url + "="},
                _KEY1.to_jwk(),
                _KEY1.to_jwk(),  # duplicate deduplicated
                key2_no_use,  # omitted "use" accepted
            ]
        }
    )
    assert [
        k.public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw) for k in parsed
    ] == [_KEY1.pub_bytes, _KEY2.pub_bytes]


def test_lazy_load_does_not_fetch_on_init() -> None:
    verifier = _no_fetch_verifier()
    assert verifier.jwks_url == f"{DEFAULT_HF_ENDPOINT}/api/keys/webhooks"
    assert verifier.endpoint_id == DEFAULT_ENDPOINT_ID


@pytest.mark.parametrize(
    "sig_b64,should_pass",
    [
        (_OFFICIAL_WRONG_CONTEXT_EMPTY_SIG, False),
        (_OFFICIAL_MISSING_ENDPOINT_PREFIX_SIG, False),
        (_OFFICIAL_JSON_SIG, True),
    ],
)
def test_official_v3h_known_answer_vectors(sig_b64: str, should_pass: bool) -> None:
    pub_b64url = base64.urlsafe_b64encode(base64.b64decode(_OFFICIAL_PRIMARY_PUB_STD_B64)).rstrip(b"=").decode("ascii")
    jwk = {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "kid": "official-primary", "pub": pub_b64url}
    ts, msg_id = 1_674_087_231, "msg_2KWPBgLlAfxdpx2AI54pPJ85f4W"
    verifier = make_verifier([jwk], endpoint_id="ep_2fVZdC8Kx9TR4ZoCqHWt3NnLgRb", wall_clock=Clock(float(ts)))
    headers = {"Webhook-Id": msg_id, "Webhook-Timestamp": str(ts), "Webhook-Signature": f"v3h,{sig_b64}"}
    body = b'{"test": 2432232314}'

    if should_pass:
        assert _verify(verifier, headers, body) == msg_id
    else:
        with pytest.raises(WebhookSignatureError, match="verification failed"):
            _verify(verifier, headers, body)


def test_valid_signature_replay_and_failed_verify_no_poison() -> None:
    fetches = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetches
        fetches += 1
        assert str(request.url) == f"{DEFAULT_HF_ENDPOINT}/api/keys/webhooks"
        return httpx.Response(200, json={"keys": [_KEY1.to_jwk()]})

    verifier = make_verifier(handler)
    utf8_body = '{"event":"update","repo":{"type":"dataset","name":"org/ünïcödé ✓"},"scope":"repo"}'.encode("utf-8")
    headers = _KEY1.sign_headers(body=utf8_body, webhook_id="msg-1")

    assert _verify(verifier, headers, utf8_body) == "msg-1" and fetches == 1
    with pytest.raises(WebhookSignatureReplayError):
        _verify(verifier, headers, utf8_body)

    binary_body = bytes(range(256))
    assert _verify(verifier, _KEY1.sign_headers(body=binary_body, webhook_id="msg-bin"), binary_body) == "msg-bin"
    assert fetches == 1

    # Failed verification must not poison replay cache for the same Webhook-Id
    with pytest.raises(WebhookSignatureError):
        _verify(verifier, _KEY2.sign_headers(webhook_id="msg-same"))
    assert _verify(verifier, _KEY1.sign_headers(webhook_id="msg-same")) == "msg-same"


def test_replay_cache_bounded_eviction_future_skew_and_expiry() -> None:
    wall = Clock(FIXED_NOW)
    verifier = make_verifier([_KEY1.to_jwk()], wall_clock=wall, replay_cache_max_size=2)
    h1 = _KEY1.sign_headers(webhook_id="m1", timestamp=int(wall()))
    assert _verify(verifier, h1) == "m1"
    wall.advance(10.0)
    h2 = _KEY1.sign_headers(webhook_id="m2", timestamp=int(wall()))
    assert _verify(verifier, h2) == "m2"
    wall.advance(10.0)
    h3 = _KEY1.sign_headers(webhook_id="m3", timestamp=int(wall()))
    assert _verify(verifier, h3) == "m3"  # evicts oldest (m1)
    for blocked in (h2, h3):
        with pytest.raises(WebhookSignatureReplayError):
            _verify(verifier, blocked)

    # Future-skewed delivery at now+300 stays blocked at now+301 and now+600, then expires after future_ts+301
    wall2 = Clock(FIXED_NOW)
    v2 = make_verifier([_KEY1.to_jwk()], wall_clock=wall2)
    h_skew = _KEY1.sign_headers(webhook_id="msg-skew", timestamp=int(FIXED_NOW) + 300)
    assert _verify(v2, h_skew) == "msg-skew"
    for step in (301.0, 299.0):  # now+301, then now+600
        wall2.advance(step)
        with pytest.raises(WebhookSignatureReplayError):
            _verify(v2, h_skew)
    wall2.advance(2.0)
    assert _verify(v2, _KEY1.sign_headers(webhook_id="msg-skew", timestamp=int(wall2()))) == "msg-skew"


@pytest.mark.parametrize(
    "kwargs,body_suffix",
    [
        ({"context": None}, b""),
        ({"context": b"Standard-Webhooks/v3h"}, b""),
        ({"endpoint_id": "ep_other_webhook"}, b""),
        ({}, b" "),
    ],
)
def test_crypto_rejections(kwargs: dict[str, Any], body_suffix: bytes) -> None:
    verifier = make_verifier([_KEY1.to_jwk()])
    body = b'{"event":"add"}'
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        _verify(verifier, _KEY1.sign_headers(body=body, webhook_id="msg-bad", **kwargs), body + body_suffix)


_BAD_CANONICAL_TS = (
    "",
    "-1",
    "+1700000050",
    "01700000050",
    "00",
    "1700000050.0",
    " 1700000050",
    "1700000050 ",
    "²",
    "bad",
    "1" + "0" * 4999,
)


@pytest.mark.parametrize(
    "header,value,match",
    [
        *[("Webhook-Timestamp", s, "canonical unsigned integer") for s in _BAD_CANONICAL_TS],
        ("Webhook-Timestamp", str(MAX_SAFE_TIMESTAMP + 1), "maximum safe integer"),
        ("Webhook-Timestamp", str(int(FIXED_NOW) - 301), "tolerance"),
        ("Webhook-Timestamp", str(int(FIXED_NOW) + 301), "tolerance"),
        ("Webhook-Timestamp", "0", "tolerance"),
        ("Webhook-Timestamp", f"{int(FIXED_NOW)}\r\nEvil: 1", "canonical"),
        ("Webhook-Id", "msg.dot", "Invalid Webhook-Id"),
        ("Webhook-Id", "m\r\nEvil: 1", "Invalid Webhook-Id"),
        ("Webhook-Signature", "v3h,AAAA\r\nEvil: 1", "3309"),
        ("Webhook-Signature", "v3h," + "A" * (MAX_SIGNATURE_HEADER_BYTES - 3), "maximum size"),
        ("Webhook-Signature", "é" * (MAX_SIGNATURE_HEADER_BYTES // 2 + 1), "maximum size"),
        ("Webhook-Signature", " ".join(["v1,AAAA"] * (MAX_SIGNATURE_TOKENS + 1)), "Too many tokens"),
        ("Webhook-Signature", "v1,AAAA v2a," + "A" * 88, "No v3h"),
        *[
            ("Webhook-Signature", "v3h," + "A" * n, "3309")
            for n in (0, 64, V3H_SIGNATURE_BASE64_CHARS - 1, V3H_SIGNATURE_BASE64_CHARS + 1)
        ],
    ],
)
def test_header_timestamp_and_token_rejections_before_jwks(header: str, value: str, match: str) -> None:
    headers = {**_KEY1.sign_headers(webhook_id="msg-hdr"), header: value}
    with pytest.raises(WebhookSignatureError, match=match):
        _verify(_no_fetch_verifier(), headers)


def test_timestamp_boundaries_and_duplicate_headers() -> None:
    verifier = make_verifier([_KEY1.to_jwk()])
    for wid, ts in (("msg-past", int(FIXED_NOW) - 300), ("msg-future", int(FIXED_NOW) + 300)):
        assert _verify(verifier, _KEY1.sign_headers(webhook_id=wid, timestamp=ts)) == wid
    epoch_v = make_verifier([_KEY1.to_jwk()], wall_clock=Clock(0.0))
    assert _verify(epoch_v, _KEY1.sign_headers(webhook_id="m0", timestamp=0)) == "m0"

    base = _KEY1.sign_headers()
    for dup in (b"webhook-id", b"webhook-timestamp", b"webhook-signature"):
        raw = [(k.lower().encode(), v.encode()) for k, v in base.items()] + [(dup, b"extra")]
        with pytest.raises(WebhookSignatureError, match="present exactly once"):
            _verify(_no_fetch_verifier(), Headers(raw=raw))


def test_signature_candidate_cap_malformed_skip_and_dedup() -> None:
    body = b'{"ok":true}'
    valid_token = _KEY1.sign_token(body=body, webhook_id="msg-cap")
    ts = str(int(FIXED_NOW))

    # 8 short v3h tokens + 9th valid v3h token exceeds MAX_SIGNATURE_CANDIDATES before JWKS
    nine = " ".join(["v3h,short"] * MAX_SIGNATURE_CANDIDATES + [valid_token])
    with pytest.raises(WebhookSignatureError, match="3309"):
        _verify(
            _no_fetch_verifier(), {"Webhook-Id": "msg-cap", "Webhook-Timestamp": ts, "Webhook-Signature": nine}, body
        )

    # Non-v3h + 7 short v3h + 8th valid succeeds, and malformed v3h tokens are skipped
    verifier = make_verifier([_KEY1.to_jwk()])
    eight = " ".join(["v1,legacy"] + ["v3h,short"] * (MAX_SIGNATURE_CANDIDATES - 1) + [valid_token])
    assert (
        _verify(verifier, {"Webhook-Id": "msg-cap", "Webhook-Timestamp": ts, "Webhook-Signature": eight}, body)
        == "msg-cap"
    )

    for idx, bad in enumerate(
        ("v3h," + "!" * V3H_SIGNATURE_BASE64_CHARS, "v3h," + "A" * (V3H_SIGNATURE_BASE64_CHARS - 1) + "=", "v3h,short")
    ):
        wid = f"msg-mixed-{idx}"
        assert _verify(verifier, _KEY1.sign_headers(body=body, webhook_id=wid, prepend_tokens=(bad,)), body) == wid

    # Duplicate identical v3h tokens are deduplicated
    dup = {"Webhook-Id": "msg-dedup", "Webhook-Timestamp": ts, "Webhook-Signature": f"{valid_token} {valid_token}"}
    assert len(verifier.parse_headers(dup).candidates) == 1


def test_key_rotation_eviction_throttle_unchanged_skip_and_miss_outage() -> None:
    state: dict[str, Any] = {"keys": [_KEY1.to_jwk(), _KEY2.to_jwk()], "status": 200, "fetches": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        state["fetches"] += 1
        return (
            httpx.Response(200, json={"keys": list(state["keys"])})
            if state["status"] == 200
            else httpx.Response(state["status"])
        )

    mono = Clock(1000.0)
    verifier = make_verifier(handler, monotonic_clock=mono)

    assert _verify(verifier, _KEY1.sign_headers(webhook_id="m1")) == "m1"
    assert _verify(verifier, _KEY2.sign_headers(webhook_id="m2")) == "m2"
    assert state["fetches"] == 1

    # Rotate to [key3]: miss triggers refresh, succeeds, and evicts key1; within 30s throttle avoids refetch
    state["keys"] = [_KEY3.to_jwk()]
    mono.advance(5.0)
    assert _verify(verifier, _KEY3.sign_headers(webhook_id="m3")) == "m3" and state["fetches"] == 2
    mono.advance(5.0)
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        _verify(verifier, _KEY1.sign_headers(webhook_id="m4"))
    assert state["fetches"] == 2

    # After 30s throttle, unchanged key set skips redundant ML-DSA re-verification
    mono.advance(30.0)
    verify_calls = 0
    orig_verify = WebhookSignatureVerifier._verify_against_keys

    def counting_verify(*args: Any, **kwargs: Any) -> bool:
        nonlocal verify_calls
        verify_calls += 1
        return orig_verify(*args, **kwargs)

    verifier._verify_against_keys = counting_verify  # type: ignore[method-assign]
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        _verify(verifier, _KEY1.sign_headers(webhook_id="m5"))
    assert state["fetches"] == 3 and verify_calls == 1

    # Hub outage on key miss -> 503 (never 401), 5s backoff suppresses fetch, then recovery succeeds
    mono.advance(31.0)
    state["status"] = 503
    h_miss = _KEY2.sign_headers(webhook_id="m6")
    with pytest.raises(WebhookSignatureUnavailableError):
        _verify(verifier, h_miss)
    mono.advance(2.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        _verify(verifier, h_miss)
    assert state["fetches"] == 4
    mono.advance(4.0)
    state["status"], state["keys"] = 200, [_KEY2.to_jwk()]
    assert _verify(verifier, h_miss) == "m6" and state["fetches"] == 5


def test_ttl_refresh_empty_jwks_backoff_stale_ceiling_and_cold_start() -> None:
    mode, fetches = "503", 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetches
        fetches += 1
        if mode in ("503", "500"):
            return httpx.Response(int(mode))
        if mode == "empty":
            return httpx.Response(200, json={"keys": []})
        return httpx.Response(200, json={"keys": [(_KEY1 if mode == "key1" else _KEY2).to_jwk()]})

    mono = Clock(1000.0)
    verifier = make_verifier(handler, monotonic_clock=mono)

    # Cold start 503 + 5s failure backoff -> recovers with key1
    h1 = _KEY1.sign_headers(webhook_id="m1")
    with pytest.raises(WebhookSignatureUnavailableError):
        _verify(verifier, h1)
    mono.advance(2.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        _verify(verifier, h1)
    assert fetches == 1
    mono.advance(4.0)
    mode = "key1"
    assert _verify(verifier, h1) == "m1" and fetches == 2

    # Past 10m TTL: empty JWKS preserves key1; 5s backoff skips fetch; 500 still serves within 1h
    mode = "empty"
    mono.advance(601.0)
    assert _verify(verifier, _KEY1.sign_headers(webhook_id="m2")) == "m2" and fetches == 3
    mono.advance(2.0)
    assert _verify(verifier, _KEY1.sign_headers(webhook_id="m3")) == "m3" and fetches == 3
    mode = "500"
    mono.advance(10.0)
    assert _verify(verifier, _KEY1.sign_headers(webhook_id="m4")) == "m4" and fetches == 4

    # Past 1h hard stale ceiling -> 503; recovers with key2 after backoff
    mono.advance(3100.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        _verify(verifier, _KEY1.sign_headers(webhook_id="m5"))
    assert fetches == 5
    mode = "key2"
    mono.advance(6.0)
    assert _verify(verifier, _KEY2.sign_headers(webhook_id="m6")) == "m6" and fetches == 6


def test_jwks_redirects_disabled_and_warm_is_non_fatal() -> None:
    redirect, fetches = True, 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetches
        fetches += 1
        if redirect:
            return httpx.Response(302, headers={"Location": "https://evil.example/api/keys/webhooks"})
        return httpx.Response(200, json={"keys": [_KEY1.to_jwk()]})

    mono = Clock(1000.0)
    verifier = make_verifier(handler, monotonic_clock=mono)

    assert asyncio.run(verifier.warm()) is False and fetches == 1
    mono.advance(6.0)
    redirect = False
    assert asyncio.run(verifier.warm()) is True and fetches == 2
    assert _verify(verifier, _KEY1.sign_headers(webhook_id="msg-warm")) == "msg-warm" and fetches == 2
