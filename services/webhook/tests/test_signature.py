# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import base64
from typing import Any, Optional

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
    WebhookSignatureError,
    WebhookSignatureReplayError,
    WebhookSignatureUnavailableError,
    WebhookSignatureVerifier,
    has_signature_header,
    parse_jwks,
    validate_endpoint_id,
)

from .signing_helpers import SigningKeyPair

ENDPOINT_ID = "ep_test_webhook"
HF_ENDPOINT = "https://huggingface.co"
NOW_WALL = 1_700_000_050.0

# Official known-answer test vectors from standard-webhooks/standard-webhooks#415
# (Go crypto/mldsa deterministic pure ML-DSA-65, FIPS 204, context="standard-webhooks/v3h")
_OFFICIAL_PRIMARY_PUB_STD_B64 = (
    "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"
    "CgUeAvLoRE8="
)
_OFFICIAL_JSON_SIG = (
    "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"
)
_OFFICIAL_WRONG_CONTEXT_EMPTY_SIG = (
    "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"
)
_OFFICIAL_MISSING_ENDPOINT_PREFIX_SIG = (
    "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"
)


class _Clock:
    def __init__(self, initial: float) -> None:
        self.value = initial

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _make_verifier(
    handler: Any,
    *,
    endpoint_id: str = ENDPOINT_ID,
    monotonic_clock: Optional[_Clock] = None,
    wall_clock: Optional[_Clock] = None,
    replay_cache_max_size: int = 100_000,
) -> WebhookSignatureVerifier:
    mono = monotonic_clock or _Clock(1000.0)
    wall = wall_clock or _Clock(NOW_WALL)
    return WebhookSignatureVerifier(
        hf_endpoint=HF_ENDPOINT,
        endpoint_id=endpoint_id,
        transport=httpx.MockTransport(handler),
        monotonic_clock=mono,
        wall_clock=wall,
        replay_cache_max_size=replay_cache_max_size,
    )


@pytest.mark.parametrize(
    "valid_id",
    [
        "ep_2fVZdC8Kx9TR4ZoCqHWt3NnLgRb",
        "65a1f2c3d4e5f6a7b8c9d0e1",
        "webhook-prod-1",
    ],
)
def test_validate_endpoint_id(valid_id: str) -> None:
    assert validate_endpoint_id(valid_id) == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "   ",
        " ep_leading",
        "ep_trailing ",
        "ep.with.dot",
        "ep with space",
        "ep\r\ninjected",
        "ep\x00null",
    ],
)
def test_validate_endpoint_id_rejects_invalid(invalid_id: str) -> None:
    with pytest.raises(ValueError):
        validate_endpoint_id(invalid_id)


def test_parse_jwks_skips_unknown_and_malformed_entries() -> None:
    key = SigningKeyPair.generate()
    payload = {
        "keys": [
            "not-a-dict",
            {"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "use": "sig", "kid": "ed-1", "x": "AAAA"},
            {"kty": "AKP", "alg": "ML-DSA-87", "use": "sig", "kid": "future-87", "pub": "AAAA"},
            {"kty": "AKP", "alg": "ML-DSA-65", "use": "enc", "kid": "wrong-use", "pub": key.pub_b64url},
            {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "kid": "bad-pub", "pub": "short"},
            {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "kid": "padded-pub", "pub": key.pub_b64url + "="},
            key.to_jwk(),
            key.to_jwk(),  # duplicate public key is deduplicated
        ]
    }
    parsed = parse_jwks(payload)
    assert len(parsed) == 1
    assert (
        parsed[0].public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        == key.pub_bytes
    )


def test_lazy_load_does_not_fetch_on_init() -> None:
    called = False

    def fail_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        raise AssertionError("JWKS endpoint should not be called during __init__")

    verifier = _make_verifier(fail_handler)
    assert not called
    assert verifier.jwks_url == f"{HF_ENDPOINT}/api/keys/webhooks"
    assert verifier.endpoint_id == ENDPOINT_ID


def test_official_v3h_known_answer_vectors() -> None:
    pub_raw = base64.b64decode(_OFFICIAL_PRIMARY_PUB_STD_B64)
    pub_b64url = base64.urlsafe_b64encode(pub_raw).rstrip(b"=").decode("ascii")
    jwk = {
        "kty": "AKP",
        "alg": "ML-DSA-65",
        "use": "sig",
        "kid": "official-primary",
        "pub": pub_b64url,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [jwk]})

    endpoint_id = "ep_2fVZdC8Kx9TR4ZoCqHWt3NnLgRb"
    msg_id = "msg_2KWPBgLlAfxdpx2AI54pPJ85f4W"
    timestamp = 1_674_087_231
    body = b'{"test": 2432232314}'

    verifier = _make_verifier(handler, endpoint_id=endpoint_id, wall_clock=_Clock(float(timestamp)))

    # Negative vector: signed with empty FIPS 204 context instead of b"standard-webhooks/v3h"
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": msg_id,
                    "Webhook-Timestamp": str(timestamp),
                    "Webhook-Signature": f"v3h,{_OFFICIAL_WRONG_CONTEXT_EMPTY_SIG}",
                },
                body=body,
            )
        )

    # Negative vector: signed without endpoint_id prefix
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": msg_id,
                    "Webhook-Timestamp": str(timestamp),
                    "Webhook-Signature": f"v3h,{_OFFICIAL_MISSING_ENDPOINT_PREFIX_SIG}",
                },
                body=body,
            )
        )

    # Positive vector: official JSON known-answer vector verifies cleanly
    verified_id = asyncio.run(
        verifier.verify(
            headers={
                "Webhook-Id": msg_id,
                "Webhook-Timestamp": str(timestamp),
                "Webhook-Signature": f"v3h,{_OFFICIAL_JSON_SIG}",
            },
            body=body,
        )
    )
    assert verified_id == msg_id


def test_valid_mldsa65_signature_and_replay_rejection() -> None:
    key = SigningKeyPair.generate()
    fetch_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        assert str(request.url) == f"{HF_ENDPOINT}/api/keys/webhooks"
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall)
    body = '{"event":"update","repo":{"type":"dataset","name":"org/ünïcödé ✓"},"scope":"repo"}'.encode("utf-8")
    headers = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-1", timestamp=int(NOW_WALL))

    verified_id = asyncio.run(verifier.verify(headers=headers, body=body))
    assert verified_id == "msg-1"
    assert fetch_count == 1

    # Immediate replay must be rejected
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(headers=headers, body=body))

    # Different Webhook-Id with fresh signature succeeds using cached key
    headers2 = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-2", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=headers2, body=body)) == "msg-2"
    assert fetch_count == 1

    # Binary body bytes are verified verbatim
    binary_body = bytes(range(256))
    headers_bin = key.sign_headers(
        body=binary_body, endpoint_id=ENDPOINT_ID, webhook_id="msg-bin", timestamp=int(NOW_WALL)
    )
    assert asyncio.run(verifier.verify(headers=headers_bin, body=binary_body)) == "msg-bin"


def test_failed_verification_does_not_populate_replay_cache() -> None:
    key = SigningKeyPair.generate()
    other_key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"ok":true}'

    # First attempt with wrong key fails crypto verification
    bad_headers = other_key.sign_headers(
        body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-same", timestamp=int(NOW_WALL)
    )
    with pytest.raises(WebhookSignatureError):
        asyncio.run(verifier.verify(headers=bad_headers, body=body))

    # Legitimate delivery with same Webhook-Id must still succeed
    good_headers = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-same", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=good_headers, body=body)) == "msg-same"


def test_replay_cache_bounded_eviction() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall, replay_cache_max_size=2)
    body = b"{}"

    h1 = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-1", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=h1, body=body)) == "msg-1"

    wall.advance(10.0)
    h2 = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-2", timestamp=int(wall()))
    assert asyncio.run(verifier.verify(headers=h2, body=body)) == "msg-2"

    wall.advance(10.0)
    h3 = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-3", timestamp=int(wall()))
    # Inserting msg-3 evicts earliest-expiring msg-1
    assert asyncio.run(verifier.verify(headers=h3, body=body)) == "msg-3"

    # msg-2 and msg-3 remain blocked
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(headers=h2, body=body))
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(headers=h3, body=body))


def test_wrong_context_wrong_endpoint_and_tampered_body() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"event":"add","repo":{"type":"dataset","name":"a/b"},"scope":"repo"}'

    # Empty FIPS 204 context rejected
    h_empty_ctx = key.sign_headers(
        body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-ctx-1", timestamp=int(NOW_WALL), context=None
    )
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h_empty_ctx, body=body))

    # Wrong case FIPS 204 context rejected
    h_wrong_ctx = key.sign_headers(
        body=body,
        endpoint_id=ENDPOINT_ID,
        webhook_id="msg-ctx-2",
        timestamp=int(NOW_WALL),
        context=b"Standard-Webhooks/v3h",
    )
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h_wrong_ctx, body=body))

    # Wrong endpoint_id rejected
    h_wrong_ep = key.sign_headers(
        body=body, endpoint_id="ep_other_webhook", webhook_id="msg-ep", timestamp=int(NOW_WALL)
    )
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h_wrong_ep, body=body))

    # Tampered body rejected
    h_valid = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-tamper", timestamp=int(NOW_WALL))
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h_valid, body=body + b" "))


def test_signature_header_limits_enforced_before_jwks_or_decode() -> None:
    key = SigningKeyPair.generate()
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"a":1}'
    valid_token = key.sign_token(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-lim", timestamp=int(NOW_WALL))

    # > 32,768 ASCII bytes rejected before split/decode/JWKS
    oversized_ascii = "v3h," + "A" * (MAX_SIGNATURE_HEADER_BYTES - 3)
    assert len(oversized_ascii.encode("utf-8")) == MAX_SIGNATURE_HEADER_BYTES + 1
    with pytest.raises(WebhookSignatureError, match="maximum size"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": oversized_ascii,
                },
                body=body,
            )
        )

    # <= 32,768 chars but > 32,768 UTF-8 bytes rejected before split/decode/JWKS
    oversized_utf8 = "é" * (MAX_SIGNATURE_HEADER_BYTES // 2 + 1)
    assert len(oversized_utf8) <= MAX_SIGNATURE_HEADER_BYTES
    assert len(oversized_utf8.encode("utf-8")) > MAX_SIGNATURE_HEADER_BYTES
    with pytest.raises(WebhookSignatureError, match="maximum size"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": oversized_utf8,
                },
                body=body,
            )
        )

    # > 32 space-delimited tokens rejected before decode/JWKS
    too_many_tokens = " ".join(["v1,AAAA"] * MAX_SIGNATURE_TOKENS + [valid_token])
    assert len(too_many_tokens.split(" ")) == MAX_SIGNATURE_TOKENS + 1
    with pytest.raises(WebhookSignatureError, match="Too many tokens"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": too_many_tokens,
                },
                body=body,
            )
        )

    # Non-v3h tokens only (v1, v2a) rejected before JWKS
    with pytest.raises(WebhookSignatureError, match="No v3h"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": "v1,AAAA v2a," + "A" * 88,
                },
                body=body,
            )
        )

    # v3h token whose base64 body is not 4412 chars rejected before decode/JWKS
    for bad_len in (0, 64, V3H_SIGNATURE_BASE64_CHARS - 1, V3H_SIGNATURE_BASE64_CHARS + 1):
        with pytest.raises(WebhookSignatureError, match="3309"):
            asyncio.run(
                verifier.verify(
                    headers={
                        "Webhook-Id": "msg-lim",
                        "Webhook-Timestamp": str(int(NOW_WALL)),
                        "Webhook-Signature": "v3h," + "A" * bad_len,
                    },
                    body=body,
                )
            )

    # At most 8 v3h tokens considered: 8 short v3h tokens + 9th valid v3h token must fail before JWKS
    nine_v3h_header = " ".join(["v3h,short"] * MAX_SIGNATURE_CANDIDATES + [valid_token])
    with pytest.raises(WebhookSignatureError, match="3309"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": nine_v3h_header,
                },
                body=body,
            )
        )

    assert not called

    # Non-v3h tokens + 7 short v3h tokens + 8th valid v3h token succeeds
    eight_v3h_header = " ".join(["v1,legacy"] + ["v3h,short"] * (MAX_SIGNATURE_CANDIDATES - 1) + [valid_token])
    assert (
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-lim",
                    "Webhook-Timestamp": str(int(NOW_WALL)),
                    "Webhook-Signature": eight_v3h_header,
                },
                body=body,
            )
        )
        == "msg-lim"
    )
    assert called


def test_timestamp_canonical_and_tolerance_validation() -> None:
    key = SigningKeyPair.generate()
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall)
    body = b"{}"
    base_sig = key.sign_token(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-ts", timestamp=int(NOW_WALL))

    # Non-canonical timestamps rejected before JWKS fetch
    for bad_ts in (
        "",
        "-1",
        "+1700000050",
        "01700000050",
        "00",
        "1700000050.0",
        " 1700000050",
        "1700000050 ",
        "²",
        "not-a-number",
    ):
        with pytest.raises(WebhookSignatureError, match="canonical unsigned integer"):
            asyncio.run(
                verifier.verify(
                    headers={
                        "Webhook-Id": "msg-ts",
                        "Webhook-Timestamp": bad_ts,
                        "Webhook-Signature": base_sig,
                    },
                    body=body,
                )
            )

    # Exceeds MAX_SAFE_TIMESTAMP
    with pytest.raises(WebhookSignatureError, match="maximum safe integer"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-ts",
                    "Webhook-Timestamp": str(MAX_SAFE_TIMESTAMP + 1),
                    "Webhook-Signature": base_sig,
                },
                body=body,
            )
        )

    # Too old (> 300s in the past)
    h_old = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-old", timestamp=int(NOW_WALL) - 301)
    with pytest.raises(WebhookSignatureError, match="too old"):
        asyncio.run(verifier.verify(headers=h_old, body=body))

    # Too far in the future (> 300s ahead)
    h_future = key.sign_headers(
        body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-future", timestamp=int(NOW_WALL) + 301
    )
    with pytest.raises(WebhookSignatureError, match="too far in the future"):
        asyncio.run(verifier.verify(headers=h_future, body=body))

    # Canonical "0" is parsed and rejected by tolerance when now is far later
    with pytest.raises(WebhookSignatureError, match="too old"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-zero",
                    "Webhook-Timestamp": "0",
                    "Webhook-Signature": base_sig,
                },
                body=body,
            )
        )

    assert not called

    # Exact ±300s boundaries are accepted
    h_past_edge = key.sign_headers(
        body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-past-edge", timestamp=int(NOW_WALL) - 300
    )
    assert asyncio.run(verifier.verify(headers=h_past_edge, body=body)) == "msg-past-edge"

    h_future_edge = key.sign_headers(
        body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-future-edge", timestamp=int(NOW_WALL) + 300
    )
    assert asyncio.run(verifier.verify(headers=h_future_edge, body=body)) == "msg-future-edge"

    # Canonical "0" is accepted when wall clock is within 300s of epoch 0
    epoch_verifier = _make_verifier(handler, wall_clock=_Clock(0.0))
    h_epoch = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-epoch", timestamp=0)
    assert asyncio.run(epoch_verifier.verify(headers=h_epoch, body=body)) == "msg-epoch"


def test_key_rotation_multi_key_eviction_and_miss_refresh_throttle() -> None:
    key1 = SigningKeyPair.generate()
    key2 = SigningKeyPair.generate()
    active_keys: list[dict[str, Any]] = [key1.to_jwk(), key2.to_jwk()]
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        return httpx.Response(200, json={"keys": list(active_keys)})

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)
    body = b"{}"

    # When both keys are published, signatures from either key verify with a single fetch
    h1 = key1.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-1", timestamp=int(NOW_WALL))
    h2 = key2.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-2", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=h1, body=body)) == "msg-1"
    assert asyncio.run(verifier.verify(headers=h2, body=body)) == "msg-2"
    assert fetch_count == 1

    # Rotate Hub keys: publish ONLY key3 (key1 and key2 removed)
    key3 = SigningKeyPair.generate()
    active_keys[:] = [key3.to_jwk()]
    mono.advance(5.0)

    # Signed with new key3 misses cached keys -> triggers 30s-throttled refresh -> retries once -> succeeds
    h3 = key3.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-3", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=h3, body=body)) == "msg-3"
    assert fetch_count == 2

    # Old key1 was evicted on wholesale swap; miss refresh is throttled within 30s
    mono.advance(5.0)
    h1_after = key1.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-4", timestamp=int(NOW_WALL))
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h1_after, body=body))
    assert fetch_count == 2  # Throttled!

    # After 30s throttle elapses, miss triggers a single refresh and still rejects revoked key1
    mono.advance(30.0)
    h1_after2 = key1.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-5", timestamp=int(NOW_WALL))
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h1_after2, body=body))
    assert fetch_count == 3


def test_ttl_refresh_failure_backoff_and_stale_ceiling() -> None:
    key1 = SigningKeyPair.generate()
    key2 = SigningKeyPair.generate()
    mode = "key1"
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        if mode == "key1":
            return httpx.Response(200, json={"keys": [key1.to_jwk()]})
        if mode == "empty":
            return httpx.Response(200, json={"keys": []})
        if mode == "error":
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"keys": [key2.to_jwk()]})

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)
    body = b"{}"

    # Initial load succeeds
    assert (
        asyncio.run(
            verifier.verify(
                headers=key1.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-1", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
        == "msg-1"
    )
    assert fetch_count == 1

    # Advance past 10m TTL; Hub returns empty key set -> must NOT wipe cached key1
    mode = "empty"
    mono.advance(601.0)
    assert (
        asyncio.run(
            verifier.verify(
                headers=key1.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-2", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
        == "msg-2"
    )
    assert fetch_count == 2

    # Within 5s failure backoff, another request must NOT hit the JWKS endpoint
    mono.advance(2.0)
    assert (
        asyncio.run(
            verifier.verify(
                headers=key1.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-3", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
        == "msg-3"
    )
    assert fetch_count == 2

    # After 5s backoff expires, Hub returns 500; still within 1h stale ceiling so cached key1 works
    mode = "error"
    mono.advance(10.0)
    assert (
        asyncio.run(
            verifier.verify(
                headers=key1.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-4", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
        == "msg-4"
    )
    assert fetch_count == 3

    # Advance past 1h hard stale ceiling -> must fail with WebhookSignatureUnavailableError (503)
    mono.advance(3100.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(
            verifier.verify(
                headers=key1.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-5", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
    assert fetch_count == 4

    # Once JWKS recovers after backoff, verifier recovers automatically with key2
    mode = "key2"
    mono.advance(6.0)
    assert (
        asyncio.run(
            verifier.verify(
                headers=key2.sign_headers(
                    body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-6", timestamp=int(NOW_WALL)
                ),
                body=body,
            )
        )
        == "msg-6"
    )
    assert fetch_count == 5


def test_initial_jwks_failure_and_backoff() -> None:
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        return httpx.Response(503, text="unavailable")

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)
    key = SigningKeyPair.generate()
    body = b"{}"
    headers = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, timestamp=int(NOW_WALL))

    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(headers=headers, body=body))
    assert fetch_count == 1

    # Immediate retry within 5s backoff fails without hitting network
    mono.advance(2.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(headers=headers, body=body))
    assert fetch_count == 1

    # After 5s backoff, retries once
    mono.advance(4.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(headers=headers, body=body))
    assert fetch_count == 2


def test_header_injection_invalid_webhook_id_and_duplicates() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b"{}"
    base_headers = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, timestamp=int(NOW_WALL))

    # Duplicate Webhook-Id header rejected
    dup_id_headers = Headers(
        raw=[(k.lower().encode(), v.encode()) for k, v in base_headers.items()] + [(b"webhook-id", b"msg-other")]
    )
    with pytest.raises(WebhookSignatureError, match="Webhook-Id"):
        asyncio.run(verifier.verify(headers=dup_id_headers, body=body))

    # Duplicate Webhook-Timestamp header rejected
    dup_ts_headers = Headers(
        raw=[(k.lower().encode(), v.encode()) for k, v in base_headers.items()]
        + [(b"webhook-timestamp", str(int(NOW_WALL)).encode())]
    )
    with pytest.raises(WebhookSignatureError, match="Webhook-Timestamp"):
        asyncio.run(verifier.verify(headers=dup_ts_headers, body=body))

    # Duplicate Webhook-Signature header rejected
    dup_sig_headers = Headers(
        raw=[(k.lower().encode(), v.encode()) for k, v in base_headers.items()]
        + [(b"webhook-signature", base_headers["Webhook-Signature"].encode())]
    )
    with pytest.raises(WebhookSignatureError, match="Webhook-Signature"):
        asyncio.run(verifier.verify(headers=dup_sig_headers, body=body))

    # Dot in Webhook-Id rejected
    dot_id_headers = {**base_headers, "Webhook-Id": "msg.with.dot"}
    with pytest.raises(WebhookSignatureError, match="Invalid Webhook-Id"):
        asyncio.run(verifier.verify(headers=dot_id_headers, body=body))

    # CRLF injection in headers rejected
    for header_name in ("Webhook-Id", "Webhook-Timestamp", "Webhook-Signature"):
        crlf_headers = {**base_headers, header_name: base_headers[header_name] + "\r\nEvil: true"}
        with pytest.raises(WebhookSignatureError):
            asyncio.run(verifier.verify(headers=crlf_headers, body=body))

    assert has_signature_header({"Webhook-Signature": "v3h,AAAA"})
    assert has_signature_header({"webhook-signature": ""})
    assert has_signature_header(Headers({"Webhook-Signature": "v3h,AAAA"}))
    assert not has_signature_header({"x-webhook-secret": "s"})
    assert not has_signature_header(Headers({"x-webhook-secret": "s"}))
    assert not has_signature_header({"Webhook-Id": "msg-1", "Webhook-Timestamp": str(int(NOW_WALL))})


def test_5000_digit_timestamp_raises_signature_error_not_value_error() -> None:
    key = SigningKeyPair.generate()
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b"{}"
    sig = key.sign_token(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-huge-ts", timestamp=int(NOW_WALL))

    with pytest.raises(WebhookSignatureError, match="canonical unsigned integer"):
        asyncio.run(
            verifier.verify(
                headers={
                    "Webhook-Id": "msg-huge-ts",
                    "Webhook-Timestamp": "1" + "0" * 4999,
                    "Webhook-Signature": sig,
                },
                body=body,
            )
        )
    assert not called


def test_malformed_v3h_token_skipped_when_valid_v3h_token_present() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"ok":true}'

    malformed_tokens = (
        "v3h," + "!" * V3H_SIGNATURE_BASE64_CHARS,  # right length, invalid base64
        "v3h," + "A" * (V3H_SIGNATURE_BASE64_CHARS - 1) + "=",  # right length, padded -> 3308 bytes
        "v3h,short",  # wrong length
    )
    for idx, bad_token in enumerate(malformed_tokens):
        wid = f"msg-mixed-{idx}"
        headers = key.sign_headers(
            body=body,
            endpoint_id=ENDPOINT_ID,
            webhook_id=wid,
            timestamp=int(NOW_WALL),
            prepend_tokens=(bad_token,),
        )
        assert asyncio.run(verifier.verify(headers=headers, body=body)) == wid


def test_future_skewed_replay_and_replay_cache_expiry() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall)
    body = b"{}"

    # Future-skewed message at now + 300 must remain blocked throughout its full 600s validity window
    future_ts = int(NOW_WALL) + 300
    h_future = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-skew", timestamp=future_ts)
    assert asyncio.run(verifier.verify(headers=h_future, body=body)) == "msg-skew"

    # At now + 301 (still within ±300s of future_ts), replay must be rejected
    wall.advance(301.0)
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(headers=h_future, body=body))

    # At now + 600 (exact upper edge of ±300s validity for future_ts), replay must still be rejected
    wall.advance(299.0)
    assert wall() == NOW_WALL + 600.0
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(headers=h_future, body=body))

    # After replay entry expires (now > future_ts + 300 + 1), the same Webhook-Id with a fresh timestamp is accepted
    wall.advance(2.0)
    h_fresh = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-skew", timestamp=int(wall()))
    assert asyncio.run(verifier.verify(headers=h_fresh, body=body)) == "msg-skew"


def test_key_miss_refresh_failure_raises_unavailable_and_unchanged_skips_reverify() -> None:
    key1 = SigningKeyPair.generate()
    key2 = SigningKeyPair.generate()
    mode = "key1"
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        if mode == "error":
            return httpx.Response(503, text="outage")
        if mode == "key2":
            return httpx.Response(200, json={"keys": [key2.to_jwk()]})
        return httpx.Response(200, json={"keys": [key1.to_jwk()]})

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)
    body = b"{}"

    # Initial load caches key1
    h1 = key1.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-1", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=h1, body=body)) == "msg-1"
    assert fetch_count == 1

    # Unchanged key set returned on miss refresh skips redundant ML-DSA verification
    verify_calls = 0
    original_verify = WebhookSignatureVerifier._verify_against_keys

    def counting_verify(*args: Any, **kwargs: Any) -> bool:
        nonlocal verify_calls
        verify_calls += 1
        return original_verify(*args, **kwargs)

    verifier._verify_against_keys = counting_verify  # type: ignore[method-assign]
    h2_miss = key2.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-2", timestamp=int(NOW_WALL))
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(headers=h2_miss, body=body))
    assert fetch_count == 2
    assert verify_calls == 1  # Refreshed key list was identical to cached -> skipped redundant ML-DSA check

    # After 30s throttle elapses, Hub suffers an outage during key rotation -> must raise 503, not 401
    mono.advance(31.0)
    mode = "error"
    h2_outage = key2.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-3", timestamp=int(NOW_WALL))
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(headers=h2_outage, body=body))
    assert fetch_count == 3

    # Subsequent miss during 5s failure backoff also raises 503 without hitting network
    mono.advance(2.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(headers=h2_outage, body=body))
    assert fetch_count == 3

    # Once 5s failure backoff expires and Hub recovers with key2, verification succeeds
    mono.advance(4.0)
    mode = "key2"
    assert asyncio.run(verifier.verify(headers=h2_outage, body=body)) == "msg-3"
    assert fetch_count == 4


def test_jwks_redirects_disabled_and_warm_is_non_fatal() -> None:
    key = SigningKeyPair.generate()
    mode = "redirect"
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        if mode == "redirect":
            return httpx.Response(302, headers={"Location": "https://evil.example/api/keys/webhooks"})
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)

    # 302 redirect must not be followed; warm() returns False and never raises
    assert asyncio.run(verifier.warm()) is False
    assert fetch_count == 1

    # After failure backoff expires and Hub serves 200, warm() caches keys and verify needs no fetch
    mono.advance(6.0)
    mode = "ok"
    assert asyncio.run(verifier.warm()) is True
    assert fetch_count == 2

    body = b"{}"
    headers = key.sign_headers(body=body, endpoint_id=ENDPOINT_ID, webhook_id="msg-warm", timestamp=int(NOW_WALL))
    assert asyncio.run(verifier.verify(headers=headers, body=body)) == "msg-warm"
    assert fetch_count == 2
