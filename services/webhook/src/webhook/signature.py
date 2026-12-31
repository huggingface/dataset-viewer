# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Verification for Hub system webhooks signed with Standard Webhooks `v3h` (ML-DSA-65).

Notes:
- `v3h` is the experimental draft ML-DSA-65 extension to Standard Webhooks
  (https://github.com/standard-webhooks/standard-webhooks/pull/415).
- The in-memory `Webhook-Id` replay cache is bounded and per-process (best-effort per
  worker; duplicate deliveries routed to different workers/pods are not deduplicated
  across processes).
"""

import asyncio
import base64
import binascii
import heapq
import logging
import re
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

import httpx2 as httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
from starlette.datastructures import Headers

JWKS_PATH = "/api/keys/webhooks"

EXPECTED_JWK_KTY = "AKP"
EXPECTED_JWK_ALG = "ML-DSA-65"
EXPECTED_JWK_USE = "sig"

V3H_SIGNATURE_PREFIX = "v3h,"
V3H_CONTEXT = b"standard-webhooks/v3h"

ML_DSA_65_PUBLIC_KEY_SIZE = 1952
ML_DSA_65_SIGNATURE_SIZE = 3309
V3H_SIGNATURE_BASE64_CHARS = 4412

MAX_SIGNATURE_HEADER_BYTES = 32_768
MAX_SIGNATURE_TOKENS = 32
MAX_SIGNATURE_CANDIDATES = 8
MAX_SAFE_TIMESTAMP = 9_007_199_254_740_991
TIMESTAMP_TOLERANCE_SECONDS = 300
MAX_WEBHOOK_ID_LENGTH = 1024

DEFAULT_JWKS_TTL_SECONDS = 600.0
DEFAULT_KEY_MISS_REFRESH_THROTTLE_SECONDS = 30.0
DEFAULT_FAILURE_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_STALE_SECONDS = 3600.0
DEFAULT_REPLAY_CACHE_MAX_SIZE = 100_000
DEFAULT_JWKS_TIMEOUT_SECONDS = 5.0

# Same reasoning as AUTH_CHECK_SSL_CONTEXT in libapi/authentication.py:
# reuse a single stdlib SSLContext to avoid per-request truststore/SSLContext setup overhead.
_SSL_CONTEXT = ssl.create_default_context()
# Bounded to 16 digits (MAX_SAFE_TIMESTAMP has 16 digits) so int(raw) can never hit
# Python's integer string conversion digit limit.
_CANONICAL_UINT_RE = re.compile(r"0|[1-9][0-9]{0,15}", re.ASCII)
_B64URL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


class WebhookSignatureError(Exception):
    """Raised when a Standard Webhooks v3h signature is malformed, invalid, expired, or replayed."""


class WebhookSignatureReplayError(WebhookSignatureError):
    """Raised when a previously verified Webhook-Id is replayed within its replay window."""


class WebhookSignatureUnavailableError(Exception):
    """Raised when webhook signing keys cannot be fetched or cached keys have exceeded maximum staleness."""


@dataclass(frozen=True)
class ParsedSignatureHeaders:
    """Validated Standard Webhooks `v3h` headers ready for body verification and replay recording."""

    webhook_id: str
    timestamp: int
    candidates: tuple[bytes, ...]
    verified_at: float


def has_signature_header(headers: Union[Headers, Mapping[str, str]]) -> bool:
    """Return True if the `Webhook-Signature` header is present."""
    if isinstance(headers, Headers):
        return "webhook-signature" in headers
    return any(key.lower() == "webhook-signature" for key in headers)


def validate_endpoint_id(endpoint_id: str) -> str:
    """Validate a configured Hub webhook endpoint ID for Standard Webhooks `v3h` binding."""
    if not endpoint_id or endpoint_id != endpoint_id.strip():
        raise ValueError("Webhook endpoint_id must not be empty or have surrounding whitespace")
    if "." in endpoint_id:
        raise ValueError("Webhook endpoint_id must not contain '.'")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in endpoint_id):
        raise ValueError("Webhook endpoint_id must not contain whitespace or control characters")
    return endpoint_id


def _decode_base64url_nopad(value: str) -> bytes:
    if not value or "=" in value or len(value) % 4 == 1:
        raise ValueError("Invalid unpadded base64url encoding")
    if not all(ch in _B64URL_CHARS for ch in value):
        raise ValueError("Invalid base64url characters")
    padded = value + "=" * (-len(value) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as err:
        raise ValueError("Invalid base64url data") from err
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != value:
        raise ValueError("Non-canonical base64url encoding")
    return raw


def _decode_standard_base64(value: str) -> bytes:
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, ValueError) as err:
        raise WebhookSignatureError("Invalid base64 signature") from err
    if base64.b64encode(raw).decode("ascii") != value:
        raise WebhookSignatureError("Non-canonical base64 signature")
    return raw


def parse_jwks(payload: Any) -> list[MLDSA65PublicKey]:
    """Parse an RFC 7517 JWKS JSON payload for ML-DSA-65 signing keys.

    Per RFC 7517, unfamiliar or malformed individual entries are skipped rather than
    failing the entire key set.
    """
    if not isinstance(payload, dict):
        raise ValueError("JWKS payload must be a JSON object")
    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list):
        raise ValueError("JWKS payload must contain a 'keys' list")

    keys: list[MLDSA65PublicKey] = []
    seen_pub: set[bytes] = set()
    for index, entry in enumerate(raw_keys):
        if not isinstance(entry, dict):
            logging.debug(f"Skipping non-object JWK entry #{index}")
            continue
        if entry.get("kty") != EXPECTED_JWK_KTY or entry.get("alg") != EXPECTED_JWK_ALG:
            continue
        use = entry.get("use")
        if use is not None and use != EXPECTED_JWK_USE:
            continue
        key_ops = entry.get("key_ops")
        if key_ops is not None and (not isinstance(key_ops, list) or "verify" not in key_ops):
            continue
        pub = entry.get("pub")
        if not isinstance(pub, str) or not pub:
            logging.warning(f"Skipping ML-DSA-65 JWK entry #{index}: missing or invalid 'pub'")
            continue
        try:
            pub_bytes = _decode_base64url_nopad(pub)
            if len(pub_bytes) != ML_DSA_65_PUBLIC_KEY_SIZE:
                raise ValueError(
                    f"Expected {ML_DSA_65_PUBLIC_KEY_SIZE}-byte ML-DSA-65 public key, got {len(pub_bytes)}"
                )
            public_key = MLDSA65PublicKey.from_public_bytes(pub_bytes)
        except Exception as err:
            logging.warning(f"Skipping malformed ML-DSA-65 JWK entry #{index}: {err}")
            continue
        if pub_bytes in seen_pub:
            logging.debug(f"Skipping duplicate ML-DSA-65 JWK entry #{index}")
            continue
        seen_pub.add(pub_bytes)
        keys.append(public_key)
    return keys


def _get_header_values(headers: Union[Headers, Mapping[str, str]], name: str) -> list[str]:
    if isinstance(headers, Headers):
        return list(headers.getlist(name))
    target = name.lower()
    return [value for key, value in headers.items() if key.lower() == target]


def _parse_webhook_id(headers: Union[Headers, Mapping[str, str]]) -> str:
    values = _get_header_values(headers, "webhook-id")
    if len(values) != 1:
        raise WebhookSignatureError("Webhook-Id header must be present exactly once")
    webhook_id = values[0].strip(" \t")
    if (
        not webhook_id
        or "." in webhook_id
        or len(webhook_id) > MAX_WEBHOOK_ID_LENGTH
        or not all(0x20 <= ord(ch) <= 0x7E for ch in webhook_id)
    ):
        raise WebhookSignatureError("Invalid Webhook-Id header")
    return webhook_id


def _parse_webhook_timestamp(
    headers: Union[Headers, Mapping[str, str]],
    *,
    now: float,
    tolerance_seconds: int,
) -> int:
    values = _get_header_values(headers, "webhook-timestamp")
    if len(values) != 1:
        raise WebhookSignatureError("Webhook-Timestamp header must be present exactly once")
    raw = values[0]
    if not _CANONICAL_UINT_RE.fullmatch(raw):
        raise WebhookSignatureError("Webhook-Timestamp must be a canonical unsigned integer")
    timestamp = int(raw)
    if timestamp > MAX_SAFE_TIMESTAMP:
        raise WebhookSignatureError("Webhook-Timestamp exceeds maximum safe integer")
    if now - timestamp > tolerance_seconds:
        raise WebhookSignatureError("Webhook-Timestamp is too old")
    if timestamp - now > tolerance_seconds:
        raise WebhookSignatureError("Webhook-Timestamp is too far in the future")
    return timestamp


def _parse_v3h_candidates(headers: Union[Headers, Mapping[str, str]]) -> tuple[bytes, ...]:
    values = _get_header_values(headers, "webhook-signature")
    if len(values) != 1:
        raise WebhookSignatureError("Webhook-Signature header must be present exactly once")
    raw = values[0]
    if len(raw.encode("utf-8")) > MAX_SIGNATURE_HEADER_BYTES:
        raise WebhookSignatureError("Webhook-Signature header exceeds maximum size")

    tokens = raw.split(" ", MAX_SIGNATURE_TOKENS + 1)
    if len(tokens) > MAX_SIGNATURE_TOKENS:
        raise WebhookSignatureError("Too many tokens in Webhook-Signature header")

    candidates: list[bytes] = []
    seen_v3h = 0
    for token in tokens:
        if not token.startswith(V3H_SIGNATURE_PREFIX):
            continue
        if seen_v3h >= MAX_SIGNATURE_CANDIDATES:
            break
        seen_v3h += 1
        sig_b64 = token[len(V3H_SIGNATURE_PREFIX) :]
        # 3309 bytes is an exact multiple of 3 (1103 * 3), so canonical base64 is always 4412 chars with no '='.
        if len(sig_b64) != V3H_SIGNATURE_BASE64_CHARS or "=" in sig_b64:
            continue
        try:
            sig_bytes = _decode_standard_base64(sig_b64)
        except WebhookSignatureError:
            continue
        candidates.append(sig_bytes)

    if seen_v3h == 0:
        raise WebhookSignatureError("No v3h signature token found in Webhook-Signature header")
    if not candidates:
        raise WebhookSignatureError("No valid 3309-byte v3h signature found in Webhook-Signature header")
    return tuple(candidates)


class _ReplayCache:
    """Bounded per-process Webhook-Id replay cache keyed until entry expiration."""

    def __init__(self, max_size: int = DEFAULT_REPLAY_CACHE_MAX_SIZE) -> None:
        if max_size <= 0:
            raise ValueError("replay_cache_max_size must be positive")
        self._max_size = max_size
        self._entries: dict[str, float] = {}
        self._heap: list[tuple[float, str]] = []

    def contains(self, webhook_id: str, now: float) -> bool:
        expires = self._entries.get(webhook_id)
        if expires is None:
            return False
        if expires < now:
            del self._entries[webhook_id]
            return False
        return True

    def record(self, webhook_id: str, expires: float, now: float) -> bool:
        existing = self._entries.get(webhook_id)
        if existing is not None:
            if existing >= now:
                return False
            del self._entries[webhook_id]

        self._purge_expired(now)
        while len(self._entries) >= self._max_size and self._heap:
            exp, wid = heapq.heappop(self._heap)
            if self._entries.get(wid) == exp:
                del self._entries[wid]

        self._entries[webhook_id] = expires
        heapq.heappush(self._heap, (expires, webhook_id))
        if len(self._heap) > 2 * self._max_size:
            self._heap = [(exp, wid) for wid, exp in self._entries.items()]
            heapq.heapify(self._heap)
        return True

    def _purge_expired(self, now: float) -> None:
        while self._heap and self._heap[0][0] < now:
            exp, wid = heapq.heappop(self._heap)
            if self._entries.get(wid) == exp:
                del self._entries[wid]


class WebhookSignatureVerifier:
    """Verifies experimental Standard Webhooks `v3h` (ML-DSA-65) Hub system webhook signatures.

    Maintains a cached key set from `{hf_endpoint}/api/keys/webhooks` and a best-effort
    per-process bounded `Webhook-Id` replay cache covering the full ±tolerance window.
    """

    def __init__(
        self,
        hf_endpoint: str,
        endpoint_id: str,
        *,
        jwks_path: str = JWKS_PATH,
        ttl_seconds: float = DEFAULT_JWKS_TTL_SECONDS,
        key_miss_refresh_throttle_seconds: float = DEFAULT_KEY_MISS_REFRESH_THROTTLE_SECONDS,
        failure_backoff_seconds: float = DEFAULT_FAILURE_BACKOFF_SECONDS,
        max_stale_seconds: float = DEFAULT_MAX_STALE_SECONDS,
        timestamp_tolerance_seconds: int = TIMESTAMP_TOLERANCE_SECONDS,
        replay_cache_max_size: int = DEFAULT_REPLAY_CACHE_MAX_SIZE,
        timeout_seconds: float = DEFAULT_JWKS_TIMEOUT_SECONDS,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        monotonic_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._endpoint_id = validate_endpoint_id(endpoint_id)
        self._jwks_url = f"{hf_endpoint.rstrip('/')}{jwks_path}"
        self._ttl_seconds = ttl_seconds
        self._key_miss_refresh_throttle_seconds = key_miss_refresh_throttle_seconds
        self._failure_backoff_seconds = failure_backoff_seconds
        self._max_stale_seconds = max_stale_seconds
        self._timestamp_tolerance_seconds = timestamp_tolerance_seconds
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._monotonic = monotonic_clock
        self._wall_clock = wall_clock

        self._keys: list[MLDSA65PublicKey] = []
        self._keys_fingerprint: frozenset[bytes] = frozenset()
        self._last_success_at: Optional[float] = None
        self._last_failure_at: Optional[float] = None
        self._last_key_miss_refresh_at: Optional[float] = None
        self._lock = asyncio.Lock()
        self._replay_cache = _ReplayCache(max_size=replay_cache_max_size)

    @property
    def endpoint_id(self) -> str:
        return self._endpoint_id

    @property
    def jwks_url(self) -> str:
        return self._jwks_url

    def _in_failure_backoff(self, now: float) -> bool:
        return self._last_failure_at is not None and (now - self._last_failure_at) < self._failure_backoff_seconds

    def _key_miss_refresh_throttled(self, now: float) -> bool:
        return (
            self._last_key_miss_refresh_at is not None
            and (now - self._last_key_miss_refresh_at) < self._key_miss_refresh_throttle_seconds
        )

    def _ensure_not_stale(self, now: float) -> None:
        if self._last_success_at is None or (now - self._last_success_at) > self._max_stale_seconds:
            raise WebhookSignatureUnavailableError("Cached webhook signing keys have exceeded maximum staleness")

    async def _fetch_and_swap_keys(self) -> bool:
        try:
            async with httpx.AsyncClient(
                verify=_SSL_CONTEXT,
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(self._jwks_url, timeout=self._timeout_seconds)
                response.raise_for_status()
                payload = response.json()
            parsed = parse_jwks(payload)
            if not parsed:
                raise ValueError("JWKS response contained no usable ML-DSA-65 signing keys")
            fingerprint = frozenset(
                key.public_bytes(
                    encoding=serialization.Encoding.Raw,
                    format=serialization.PublicFormat.Raw,
                )
                for key in parsed
            )
        except Exception as err:
            self._last_failure_at = self._monotonic()
            logging.warning(f"Failed to fetch webhook signing keys from {self._jwks_url}: {err}")
            return False

        self._keys = parsed
        self._keys_fingerprint = fingerprint
        self._last_success_at = self._monotonic()
        self._last_failure_at = None
        return True

    async def _refresh(
        self,
        *,
        force: bool = False,
        previous_fingerprint: Optional[frozenset[bytes]] = None,
    ) -> tuple[list[MLDSA65PublicKey], frozenset[bytes]]:
        """Ensure signing keys are loaded and fresh.

        With `force=False`: loads lazily on cold start, refreshes once TTL elapses, and
        falls back to cached keys within `max_stale_seconds` if a refresh fails.
        With `force=True` (verification miss): refreshes immediately unless throttled and
        raises `WebhookSignatureUnavailableError` on fetch failure or active failure backoff
        so a Hub outage is not masked as 401.
        """
        now = self._monotonic()
        if force:
            if previous_fingerprint is not None and self._keys_fingerprint != previous_fingerprint:
                self._ensure_not_stale(now)
                return self._keys, self._keys_fingerprint
            if self._in_failure_backoff(now):
                raise WebhookSignatureUnavailableError("Webhook signing keys are unavailable (in failure backoff)")
            if not self._key_miss_refresh_throttled(now):
                async with self._lock:
                    now = self._monotonic()
                    if previous_fingerprint is not None and self._keys_fingerprint != previous_fingerprint:
                        self._ensure_not_stale(now)
                        return self._keys, self._keys_fingerprint
                    if self._in_failure_backoff(now):
                        raise WebhookSignatureUnavailableError(
                            "Webhook signing keys are unavailable (in failure backoff)"
                        )
                    if not self._key_miss_refresh_throttled(now):
                        if not await self._fetch_and_swap_keys():
                            raise WebhookSignatureUnavailableError("Failed to refresh webhook signing keys")
                        self._last_key_miss_refresh_at = self._monotonic()
            self._ensure_not_stale(self._monotonic())
            return self._keys, self._keys_fingerprint

        last_success_at = self._last_success_at
        needs_cold_load = last_success_at is None
        needs_ttl_refresh = last_success_at is not None and (now - last_success_at) >= self._ttl_seconds
        if needs_cold_load or needs_ttl_refresh:
            if self._in_failure_backoff(now):
                if needs_cold_load:
                    raise WebhookSignatureUnavailableError("Webhook signing keys are unavailable (in failure backoff)")
            else:
                async with self._lock:
                    now = self._monotonic()
                    last_success_at = self._last_success_at
                    needs_cold_load = last_success_at is None
                    needs_ttl_refresh = last_success_at is not None and (now - last_success_at) >= self._ttl_seconds
                    if needs_cold_load or needs_ttl_refresh:
                        if self._in_failure_backoff(now):
                            if needs_cold_load:
                                raise WebhookSignatureUnavailableError(
                                    "Webhook signing keys are unavailable (in failure backoff)"
                                )
                        elif not await self._fetch_and_swap_keys() and needs_cold_load:
                            raise WebhookSignatureUnavailableError("Failed to fetch webhook signing keys")

        self._ensure_not_stale(self._monotonic())
        return self._keys, self._keys_fingerprint

    async def warm(self) -> bool:
        """Best-effort JWKS pre-warm for app startup; never raises."""
        try:
            await self._refresh(force=False)
            return True
        except Exception as err:
            logging.warning(f"Failed to pre-warm webhook signing keys from {self._jwks_url}: {err}")
            return False

    @staticmethod
    def _verify_against_keys(
        candidate_signatures: Sequence[bytes],
        content_bytes: bytes,
        keys: Sequence[MLDSA65PublicKey],
    ) -> bool:
        for sig_bytes in candidate_signatures:
            for public_key in keys:
                try:
                    public_key.verify(sig_bytes, content_bytes, context=V3H_CONTEXT)
                    return True
                except InvalidSignature:
                    continue
        return False

    def parse_headers(self, headers: Union[Headers, Mapping[str, str]]) -> ParsedSignatureHeaders:
        """Validate `Webhook-Id`, `Webhook-Timestamp`, `Webhook-Signature`, and replay cache before reading body."""
        webhook_id = _parse_webhook_id(headers)
        now = self._wall_clock()
        timestamp = _parse_webhook_timestamp(headers, now=now, tolerance_seconds=self._timestamp_tolerance_seconds)
        candidates = _parse_v3h_candidates(headers)

        if self._replay_cache.contains(webhook_id, now=now):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")

        return ParsedSignatureHeaders(
            webhook_id=webhook_id,
            timestamp=timestamp,
            candidates=candidates,
            verified_at=now,
        )

    def record_delivery(self, parsed: ParsedSignatureHeaders) -> bool:
        """Record a successfully processed `Webhook-Id` in the best-effort per-process replay cache."""
        now = max(parsed.verified_at, self._wall_clock())
        replay_expires = max(now, float(parsed.timestamp)) + self._timestamp_tolerance_seconds + 1.0
        return self._replay_cache.record(parsed.webhook_id, expires=replay_expires, now=now)

    async def verify_body(
        self,
        parsed: ParsedSignatureHeaders,
        body: bytes,
        *,
        record_replay: bool = True,
    ) -> str:
        """Verify ML-DSA-65 signature for pre-validated headers against exact raw body bytes.

        Set `record_replay=False` to defer `record_delivery(parsed)` until downstream
        processing succeeds, so transient 500s do not lock out Hub retries.
        """
        content_bytes = f"{self._endpoint_id}.{parsed.webhook_id}.{parsed.timestamp}.".encode("utf-8") + body

        keys, fingerprint = await self._refresh(force=False)
        if not self._verify_against_keys(parsed.candidates, content_bytes, keys):
            refreshed_keys, refreshed_fingerprint = await self._refresh(force=True, previous_fingerprint=fingerprint)
            if refreshed_fingerprint == fingerprint or not self._verify_against_keys(
                parsed.candidates, content_bytes, refreshed_keys
            ):
                raise WebhookSignatureError("ML-DSA-65 signature verification failed")

        if record_replay and not self.record_delivery(parsed):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {parsed.webhook_id}")
        return parsed.webhook_id

    async def verify(
        self,
        *,
        headers: Union[Headers, Mapping[str, str]],
        body: bytes,
        record_replay: bool = True,
    ) -> str:
        """Verify Standard Webhooks `v3h` (ML-DSA-65) headers and exact raw body bytes.

        Returns the verified `Webhook-Id`.
        """
        parsed = self.parse_headers(headers)
        return await self.verify_body(parsed, body, record_replay=record_replay)
