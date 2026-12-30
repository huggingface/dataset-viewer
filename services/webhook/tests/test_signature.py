# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import base64
import hashlib
from typing import Any, Optional

import httpx2 as httpx
import pytest
from starlette.datastructures import Headers

from webhook.signature import (
    WebhookSignatureError,
    WebhookSignatureReplayError,
    WebhookSignatureUnavailableError,
    WebhookSignatureVerifier,
    has_signature_headers,
    normalize_target_uri,
    parse_jwks,
)

from .signing_helpers import SigningKeyPair

TARGET_URI = "https://datasets-server.huggingface.co/webhook"
HF_ENDPOINT = "https://huggingface.co"
NOW_WALL = 1_700_000_050.0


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
    expected_target_uri: str = TARGET_URI,
    monotonic_clock: Optional[_Clock] = None,
    wall_clock: Optional[_Clock] = None,
    replay_cache_max_size: int = 100_000,
) -> WebhookSignatureVerifier:
    mono = monotonic_clock or _Clock(1000.0)
    wall = wall_clock or _Clock(NOW_WALL)
    return WebhookSignatureVerifier(
        hf_endpoint=HF_ENDPOINT,
        expected_target_uri=expected_target_uri,
        transport=httpx.MockTransport(handler),
        monotonic_clock=mono,
        wall_clock=wall,
        replay_cache_max_size=replay_cache_max_size,
    )


@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("https://datasets-server.huggingface.co/webhook", "https://datasets-server.huggingface.co/webhook"),
        ("HTTPS://Datasets-Server.HuggingFace.Co:443/webhook", "https://datasets-server.huggingface.co/webhook"),
        ("http://example.com:80/webhook", "http://example.com/webhook"),
        ("http://localhost:8080/webhook", "http://localhost:8080/webhook"),
        (
            "https://user:pass@datasets-server.huggingface.co/webhook#frag",
            "https://datasets-server.huggingface.co/webhook",
        ),
        ("https://datasets-server.huggingface.co/webhook?", "https://datasets-server.huggingface.co/webhook"),
        (
            "https://datasets-server.huggingface.co/webhook?a=1#frag",
            "https://datasets-server.huggingface.co/webhook?a=1",
        ),
        ("https://datasets-server.huggingface.co", "https://datasets-server.huggingface.co/"),
        ("https://[::1]:8443/webhook?", "https://[::1]:8443/webhook"),
    ],
)
def test_normalize_target_uri(raw_url: str, expected: str) -> None:
    assert normalize_target_uri(raw_url) == expected


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "ftp://datasets-server.huggingface.co/webhook",
        "/webhook",
        "https:///webhook",
        "https://example.com/webhook\r\nX-Injected: 1",
        "https://example.com/webhook with space",
    ],
)
def test_normalize_target_uri_rejects_invalid(invalid_url: str) -> None:
    with pytest.raises(ValueError):
        normalize_target_uri(invalid_url)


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
        ]
    }
    parsed = parse_jwks(payload)
    assert list(parsed.keys()) == [key.kid]


def test_lazy_load_does_not_fetch_on_init() -> None:
    called = False

    def fail_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        raise AssertionError("JWKS endpoint should not be called during __init__")

    verifier = _make_verifier(fail_handler)
    assert not called
    assert verifier.jwks_url == f"{HF_ENDPOINT}/api/keys/webhooks"
    assert verifier.expected_target_uri == TARGET_URI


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
    body = b'{"event":"update","repo":{"type":"dataset","name":"org/ds"},"scope":"repo"}'
    headers = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-1")

    verified_id = asyncio.run(verifier.verify(method="POST", headers=headers, body=body))
    assert verified_id == "wh-1"
    assert fetch_count == 1

    # Immediate replay must be rejected
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(method="POST", headers=headers, body=body))

    # Different Webhook-Id with fresh signature succeeds using cached key
    headers2 = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-2")
    assert asyncio.run(verifier.verify(method="POST", headers=headers2, body=body)) == "wh-2"
    assert fetch_count == 1


def test_failed_verification_does_not_populate_replay_cache() -> None:
    key = SigningKeyPair.generate()
    other_key = SigningKeyPair.generate(kid=key.kid)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"ok":true}'

    # First attempt with wrong key fails crypto verification
    bad_headers = other_key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-same")
    with pytest.raises(WebhookSignatureError):
        asyncio.run(verifier.verify(method="POST", headers=bad_headers, body=body))

    # Legitimate delivery with same Webhook-Id must still succeed!
    good_headers = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-same")
    assert asyncio.run(verifier.verify(method="POST", headers=good_headers, body=body)) == "wh-same"


def test_replay_cache_bounded_eviction() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall, replay_cache_max_size=2)
    body = b"{}"

    h1 = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-1", expires=int(NOW_WALL) + 100)
    h2 = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-2", expires=int(NOW_WALL) + 200)
    h3 = key.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-3", expires=int(NOW_WALL) + 300)

    assert asyncio.run(verifier.verify(method="POST", headers=h1, body=body)) == "wh-1"
    assert asyncio.run(verifier.verify(method="POST", headers=h2, body=body)) == "wh-2"
    # Inserting wh-3 evicts earliest-expiring wh-1
    assert asyncio.run(verifier.verify(method="POST", headers=h3, body=body)) == "wh-3"
    # wh-2 and wh-3 remain blocked
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(method="POST", headers=h2, body=body))
    with pytest.raises(WebhookSignatureReplayError):
        asyncio.run(verifier.verify(method="POST", headers=h3, body=body))


def test_rejects_wrong_tag_alg_components_and_sig_length() -> None:
    key = SigningKeyPair.generate()
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"a":1}'

    # Wrong tag (user webhook tag instead of system webhook tag) — rejected before JWKS fetch
    h_wrong_tag = key.sign_headers(body=body, target_uri=TARGET_URI, tag="hf-webhook")
    with pytest.raises(WebhookSignatureError, match="tag"):
        asyncio.run(verifier.verify(method="POST", headers=h_wrong_tag, body=body))

    # Missing tag
    h_no_tag = key.sign_headers(body=body, target_uri=TARGET_URI, tag=None)
    with pytest.raises(WebhookSignatureError, match="tag"):
        asyncio.run(verifier.verify(method="POST", headers=h_no_tag, body=body))

    # Wrong alg
    h_wrong_alg = key.sign_headers(body=body, target_uri=TARGET_URI, alg="ed25519")
    with pytest.raises(WebhookSignatureError, match="alg"):
        asyncio.run(verifier.verify(method="POST", headers=h_wrong_alg, body=body))

    # Missing covered component
    h_missing_comp = key.sign_headers(
        body=body,
        target_uri=TARGET_URI,
        covered_components=("@method", "@target-uri", "content-digest"),
    )
    with pytest.raises(WebhookSignatureError, match="covered components"):
        asyncio.run(verifier.verify(method="POST", headers=h_missing_comp, body=body))

    # Extra / reordered covered components
    h_reordered = key.sign_headers(
        body=body,
        target_uri=TARGET_URI,
        covered_components=("@target-uri", "@method", "content-digest", "webhook-id"),
    )
    with pytest.raises(WebhookSignatureError, match="covered components"):
        asyncio.run(verifier.verify(method="POST", headers=h_reordered, body=body))

    # Covered component with parameters (;req)
    h_comp_param = key.sign_headers(body=body, target_uri=TARGET_URI)
    h_comp_param["Signature-Input"] = h_comp_param["Signature-Input"].replace('"@method"', '"@method";req')
    with pytest.raises(WebhookSignatureError, match="parameters"):
        asyncio.run(verifier.verify(method="POST", headers=h_comp_param, body=body))

    # Wrong signature length (not 3309 bytes)
    h_short_sig = key.sign_headers(body=body, target_uri=TARGET_URI, sig_bytes_override=b"\x00" * 64)
    with pytest.raises(WebhookSignatureError, match="3309"):
        asyncio.run(verifier.verify(method="POST", headers=h_short_sig, body=body))

    # All cheap header checks failed before touching JWKS endpoint
    assert not called


def test_timestamp_window_validation() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    wall = _Clock(NOW_WALL)
    verifier = _make_verifier(handler, wall_clock=wall)
    body = b"{}"

    # Expired signature (now > expires)
    h_expired = key.sign_headers(
        body=body, target_uri=TARGET_URI, created=int(NOW_WALL) - 400, expires=int(NOW_WALL) - 1
    )
    with pytest.raises(WebhookSignatureError, match="expired"):
        asyncio.run(verifier.verify(method="POST", headers=h_expired, body=body))

    # Created too far in the future (> now + 60)
    h_future = key.sign_headers(
        body=body, target_uri=TARGET_URI, created=int(NOW_WALL) + 61, expires=int(NOW_WALL) + 361
    )
    with pytest.raises(WebhookSignatureError, match="future"):
        asyncio.run(verifier.verify(method="POST", headers=h_future, body=body))

    # Lifetime > 3600s
    h_long = key.sign_headers(body=body, target_uri=TARGET_URI, created=int(NOW_WALL), expires=int(NOW_WALL) + 3601)
    with pytest.raises(WebhookSignatureError, match="lifetime"):
        asyncio.run(verifier.verify(method="POST", headers=h_long, body=body))

    # expires < created
    h_inverted = key.sign_headers(body=body, target_uri=TARGET_URI, created=int(NOW_WALL), expires=int(NOW_WALL) - 10)
    with pytest.raises(WebhookSignatureError, match="validity window"):
        asyncio.run(verifier.verify(method="POST", headers=h_inverted, body=body))

    # Negative timestamps
    h_neg = key.sign_headers(body=body, target_uri=TARGET_URI, created=-1, expires=100)
    with pytest.raises(WebhookSignatureError, match="non-negative"):
        asyncio.run(verifier.verify(method="POST", headers=h_neg, body=body))

    # Within 60s forward clock skew is accepted
    h_skew = key.sign_headers(
        body=body, target_uri=TARGET_URI, created=int(NOW_WALL) + 60, expires=int(NOW_WALL) + 360, webhook_id="wh-skew"
    )
    assert asyncio.run(verifier.verify(method="POST", headers=h_skew, body=body)) == "wh-skew"


def test_tampered_body_and_wrong_target_uri() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b'{"event":"add","repo":{"type":"dataset","name":"a/b"},"scope":"repo"}'
    headers = key.sign_headers(body=body, target_uri=TARGET_URI)

    # Tampered body fails Content-Digest check
    with pytest.raises(WebhookSignatureError, match="Content-Digest"):
        asyncio.run(verifier.verify(method="POST", headers=headers, body=body + b" "))

    # Signed for a different @target-uri (e.g. spoofed host) fails signature verification
    headers_wrong_uri = key.sign_headers(body=body, target_uri="https://evil.example.com/webhook")
    with pytest.raises(WebhookSignatureError, match="verification failed"):
        asyncio.run(verifier.verify(method="POST", headers=headers_wrong_uri, body=body))

    # Multi-algorithm Content-Digest (e.g. sha-512 + sha-256) is accepted when properly signed
    sha512_b64 = base64.b64encode(hashlib.sha512(body).digest()).decode("ascii")
    sha256_b64 = base64.b64encode(hashlib.sha256(body).digest()).decode("ascii")
    multi_digest = f"sha-512=:{sha512_b64}:, sha-256=:{sha256_b64}:"
    headers_multi = key.sign_headers(body=body, target_uri=TARGET_URI, content_digest=multi_digest, webhook_id="wh-m")
    assert asyncio.run(verifier.verify(method="POST", headers=headers_multi, body=body)) == "wh-m"


def test_key_rotation_eviction_and_unknown_kid_throttle() -> None:
    key1 = SigningKeyPair.generate()
    key2 = SigningKeyPair.generate()
    active_keys: list[dict[str, Any]] = [key1.to_jwk()]
    fetch_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        return httpx.Response(200, json={"keys": list(active_keys)})

    mono = _Clock(1000.0)
    verifier = _make_verifier(handler, monotonic_clock=mono)
    body = b"{}"

    # Initial verification loads key1
    h1 = key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-1")
    assert asyncio.run(verifier.verify(method="POST", headers=h1, body=body)) == "wh-1"
    assert fetch_count == 1

    # Rotate Hub keys: publish ONLY key2 (key1 removed)
    active_keys[:] = [key2.to_jwk()]
    mono.advance(5.0)

    # Signed with new key2 triggers on-demand unknown-kid refresh and succeeds
    h2 = key2.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-2")
    assert asyncio.run(verifier.verify(method="POST", headers=h2, body=body)) == "wh-2"
    assert fetch_count == 2

    # Old key1 was evicted on wholesale swap; unknown-kid refresh is throttled within 30s
    mono.advance(5.0)
    h1_after = key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-3")
    with pytest.raises(WebhookSignatureError, match="Unknown signing key id"):
        asyncio.run(verifier.verify(method="POST", headers=h1_after, body=body))
    assert fetch_count == 2  # Throttled!

    # After 30s throttle elapses, an unknown kid triggers a single refresh
    mono.advance(30.0)
    h1_after2 = key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-4")
    with pytest.raises(WebhookSignatureError, match="Unknown signing key id"):
        asyncio.run(verifier.verify(method="POST", headers=h1_after2, body=body))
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
                method="POST",
                headers=key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-1"),
                body=body,
            )
        )
        == "wh-1"
    )
    assert fetch_count == 1

    # Advance past 10m TTL; Hub returns empty key set -> must NOT wipe cached key1
    mode = "empty"
    mono.advance(601.0)
    assert (
        asyncio.run(
            verifier.verify(
                method="POST",
                headers=key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-2"),
                body=body,
            )
        )
        == "wh-2"
    )
    assert fetch_count == 2

    # Within 5s failure backoff, another request must NOT hit the JWKS endpoint
    mono.advance(2.0)
    assert (
        asyncio.run(
            verifier.verify(
                method="POST",
                headers=key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-3"),
                body=body,
            )
        )
        == "wh-3"
    )
    assert fetch_count == 2

    # After 5s backoff expires, Hub is returning 500; still within 1h stale ceiling so cached key1 works
    mode = "error"
    mono.advance(10.0)
    assert (
        asyncio.run(
            verifier.verify(
                method="POST",
                headers=key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-4"),
                body=body,
            )
        )
        == "wh-4"
    )
    assert fetch_count == 3

    # Advance past 1h hard stale ceiling -> must fail with WebhookSignatureUnavailableError (503)
    mono.advance(3100.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(
            verifier.verify(
                method="POST",
                headers=key1.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-5"),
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
                method="POST",
                headers=key2.sign_headers(body=body, target_uri=TARGET_URI, webhook_id="wh-6"),
                body=body,
            )
        )
        == "wh-6"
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
    headers = key.sign_headers(body=body, target_uri=TARGET_URI)

    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(method="POST", headers=headers, body=body))
    assert fetch_count == 1

    # Immediate retry within 5s backoff fails without hitting network
    mono.advance(2.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(method="POST", headers=headers, body=body))
    assert fetch_count == 1

    # After 5s backoff, retries once
    mono.advance(4.0)
    with pytest.raises(WebhookSignatureUnavailableError):
        asyncio.run(verifier.verify(method="POST", headers=headers, body=body))
    assert fetch_count == 2


def test_header_injection_and_duplicate_checks() -> None:
    key = SigningKeyPair.generate()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": [key.to_jwk()]})

    verifier = _make_verifier(handler)
    body = b"{}"
    base_headers = key.sign_headers(body=body, target_uri=TARGET_URI)

    # Duplicate Webhook-Id header rejected
    dup_headers = Headers(
        raw=[(k.lower().encode(), v.encode()) for k, v in base_headers.items()] + [(b"webhook-id", b"wh-other")]
    )
    with pytest.raises(WebhookSignatureError, match="Webhook-Id"):
        asyncio.run(verifier.verify(method="POST", headers=dup_headers, body=body))

    # CRLF injection in Webhook-Id rejected
    crlf_headers = {**base_headers, "Webhook-Id": "wh-1\r\nEvil: true"}
    with pytest.raises(WebhookSignatureError, match="line break"):
        asyncio.run(verifier.verify(method="POST", headers=crlf_headers, body=body))

    # Duplicate key in Signature-Input rejected
    dup_sig_input = {
        **base_headers,
        "Signature-Input": f"{base_headers['Signature-Input']}, {base_headers['Signature-Input']}",
    }
    with pytest.raises(WebhookSignatureError, match="Duplicate"):
        asyncio.run(verifier.verify(method="POST", headers=dup_sig_input, body=body))

    assert has_signature_headers({"Signature": "sig1=:AA==:"})
    assert has_signature_headers({"signature-input": "sig1=()"})
    assert not has_signature_headers({"x-webhook-secret": "s"})
