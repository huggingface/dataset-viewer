# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import base64
import binascii
import heapq
import logging
import re
import ssl
import time
from collections.abc import Callable, Mapping
from typing import Any, Optional, Union

import httpx2 as httpx
from cryptography.exceptions import InvalidSignature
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
DEFAULT_REPLAY_CACHE_TTL_SECONDS = 300.0
DEFAULT_JWKS_TIMEOUT_SECONDS = 5.0

_SSL_CONTEXT = ssl.create_default_context()
_CANONICAL_UINT_RE = re.compile(r"0|[1-9][0-9]*", re.ASCII)
_B64_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
_B64URL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


class WebhookSignatureError(Exception):
    """Raised when a Standard Webhooks v3h signature is malformed, invalid, expired, or replayed."""


class WebhookSignatureReplayError(WebhookSignatureError):
    """Raised when a previously verified Webhook-Id is replayed within its replay window."""


class WebhookSignatureUnavailableError(Exception):
    """Raised when webhook signing keys cannot be fetched or cached keys have exceeded maximum staleness."""


def has_signature_headers(headers: Union[Headers, Mapping[str, str]]) -> bool:
    """Return True if the `Webhook-Signature` header is present."""
    return bool(_get_header_values(headers, "webhook-signature"))


def validate_endpoint_id(endpoint_id: str) -> str:
    """Validate a configured Hub webhook endpoint ID for Standard Webhooks `v3h` binding."""
    if not isinstance(endpoint_id, str):
        raise ValueError("Webhook endpoint_id must be a string")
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
    if not value or not all(ch in _B64_CHARS for ch in value):
        raise WebhookSignatureError("Invalid base64 signature")
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, ValueError) as err:
        raise WebhookSignatureError("Invalid base64 signature") from err
    if base64.b64encode(raw).decode("ascii") != value:
        raise WebhookSignatureError("Non-canonical base64 signature")
    return raw


def parse_jwks(payload: Any) -> dict[str, MLDSA65PublicKey]:
    """Parse an RFC 7517 JWKS JSON payload for ML-DSA-65 signing keys.

    Per RFC 7517, unfamiliar or malformed individual entries are skipped rather than
    failing the entire key set.
    """
    if not isinstance(payload, dict):
        raise ValueError("JWKS payload must be a JSON object")
    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list):
        raise ValueError("JWKS payload must contain a 'keys' list")

    keys: dict[str, MLDSA65PublicKey] = {}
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
        kid = entry.get("kid")
        pub = entry.get("pub")
        if not isinstance(kid, str) or not kid or not isinstance(pub, str) or not pub:
            logging.warning(f"Skipping ML-DSA-65 JWK entry #{index}: missing or invalid 'kid'/'pub'")
            continue
        try:
            pub_bytes = _decode_base64url_nopad(pub)
            if len(pub_bytes) != ML_DSA_65_PUBLIC_KEY_SIZE:
                raise ValueError(
                    f"Expected {ML_DSA_65_PUBLIC_KEY_SIZE}-byte ML-DSA-65 public key, got {len(pub_bytes)}"
                )
            public_key = MLDSA65PublicKey.from_public_bytes(pub_bytes)
        except Exception as err:
            logging.warning(f"Skipping malformed ML-DSA-65 JWK entry #{index} (kid={kid!r}): {err}")
            continue
        if kid in keys:
            logging.warning(f"Skipping duplicate JWK kid={kid!r}")
            continue
        keys[kid] = public_key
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
    raw = values[0]
    if "\r" in raw or "\n" in raw:
        raise WebhookSignatureError("Webhook-Id header contains forbidden line break")
    webhook_id = raw.strip()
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
    if "\r" in raw or "\n" in raw:
        raise WebhookSignatureError("Webhook-Timestamp header contains forbidden line break")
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


def _parse_v3h_candidates(headers: Union[Headers, Mapping[str, str]]) -> list[bytes]:
    values = _get_header_values(headers, "webhook-signature")
    if len(values) != 1:
        raise WebhookSignatureError("Webhook-Signature header must be present exactly once")
    raw = values[0]
    if "\r" in raw or "\n" in raw:
        raise WebhookSignatureError("Webhook-Signature header contains forbidden line break")
    if len(raw) > MAX_SIGNATURE_HEADER_BYTES or len(raw.encode("utf-8")) > MAX_SIGNATURE_HEADER_BYTES:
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
        if len(sig_b64) != V3H_SIGNATURE_BASE64_CHARS:
            continue
        try:
            sig_bytes = _decode_standard_base64(sig_b64)
        except WebhookSignatureError:
            continue
        if len(sig_bytes) != ML_DSA_65_SIGNATURE_SIZE:
            continue
        candidates.append(sig_bytes)

    if seen_v3h == 0:
        raise WebhookSignatureError("No v3h signature token found in Webhook-Signature header")
    if not candidates:
        raise WebhookSignatureError("No valid 3309-byte v3h signature found in Webhook-Signature header")
    return candidates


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
    """Verifies Standard Webhooks `v3h` (ML-DSA-65) Hub system webhook signatures."""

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
        replay_cache_ttl_seconds: float = DEFAULT_REPLAY_CACHE_TTL_SECONDS,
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
        self._replay_cache_ttl_seconds = replay_cache_ttl_seconds
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._monotonic = monotonic_clock
        self._wall_clock = wall_clock

        self._keys: dict[str, MLDSA65PublicKey] = {}
        self._keys_version = 0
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
            async with httpx.AsyncClient(verify=_SSL_CONTEXT, transport=self._transport) as client:
                response = await client.get(self._jwks_url, timeout=self._timeout_seconds)
                response.raise_for_status()
                payload = response.json()
            parsed = parse_jwks(payload)
            if not parsed:
                raise ValueError("JWKS response contained no usable ML-DSA-65 signing keys")
        except Exception as err:
            self._last_failure_at = self._monotonic()
            logging.warning(f"Failed to fetch webhook signing keys from {self._jwks_url}: {err}")
            return False

        self._keys = parsed
        self._keys_version += 1
        self._last_success_at = self._monotonic()
        self._last_failure_at = None
        return True

    async def _get_public_keys(self) -> tuple[tuple[MLDSA65PublicKey, ...], int]:
        now = self._monotonic()

        if self._last_success_at is None:
            if self._in_failure_backoff(now):
                raise WebhookSignatureUnavailableError("Webhook signing keys are unavailable (in failure backoff)")
            async with self._lock:
                if self._last_success_at is None:
                    now = self._monotonic()
                    if self._in_failure_backoff(now):
                        raise WebhookSignatureUnavailableError(
                            "Webhook signing keys are unavailable (in failure backoff)"
                        )
                    if not await self._fetch_and_swap_keys():
                        raise WebhookSignatureUnavailableError("Failed to fetch webhook signing keys")

        now = self._monotonic()
        if self._last_success_at is not None and (now - self._last_success_at) >= self._ttl_seconds:
            if not self._in_failure_backoff(now):
                async with self._lock:
                    now = self._monotonic()
                    if (
                        self._last_success_at is not None
                        and (now - self._last_success_at) >= self._ttl_seconds
                        and not self._in_failure_backoff(now)
                    ):
                        await self._fetch_and_swap_keys()

        self._ensure_not_stale(self._monotonic())
        return tuple(self._keys.values()), self._keys_version

    async def _refresh_keys_on_miss(self, failed_version: int) -> Optional[tuple[MLDSA65PublicKey, ...]]:
        if self._keys_version != failed_version:
            self._ensure_not_stale(self._monotonic())
            return tuple(self._keys.values())

        now = self._monotonic()
        if not self._key_miss_refresh_throttled(now) and not self._in_failure_backoff(now):
            async with self._lock:
                if self._keys_version != failed_version:
                    self._ensure_not_stale(self._monotonic())
                    return tuple(self._keys.values())
                now = self._monotonic()
                self._ensure_not_stale(now)
                if not self._key_miss_refresh_throttled(now) and not self._in_failure_backoff(now):
                    self._last_key_miss_refresh_at = now
                    refreshed = await self._fetch_and_swap_keys()
                    self._ensure_not_stale(self._monotonic())
                    if refreshed:
                        return tuple(self._keys.values())

        self._ensure_not_stale(self._monotonic())
        return None

    @staticmethod
    def _verify_against_keys(
        candidate_signatures: list[bytes],
        content_bytes: bytes,
        keys: tuple[MLDSA65PublicKey, ...],
    ) -> bool:
        for sig_bytes in candidate_signatures:
            for public_key in keys:
                try:
                    public_key.verify(sig_bytes, content_bytes, context=V3H_CONTEXT)
                    return True
                except InvalidSignature:
                    continue
        return False

    async def verify(
        self,
        *,
        headers: Union[Headers, Mapping[str, str]],
        body: bytes,
    ) -> str:
        """Verify Standard Webhooks `v3h` (ML-DSA-65) headers and exact raw body bytes.

        Returns the verified `Webhook-Id`.
        """
        webhook_id = _parse_webhook_id(headers)
        now = self._wall_clock()
        timestamp = _parse_webhook_timestamp(headers, now=now, tolerance_seconds=self._timestamp_tolerance_seconds)
        candidate_signatures = _parse_v3h_candidates(headers)

        if self._replay_cache.contains(webhook_id, now=now):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")

        content_bytes = f"{self._endpoint_id}.{webhook_id}.{timestamp}.".encode("utf-8") + body

        keys, keys_version = await self._get_public_keys()
        if not self._verify_against_keys(candidate_signatures, content_bytes, keys):
            refreshed_keys = await self._refresh_keys_on_miss(keys_version)
            if refreshed_keys is None or not self._verify_against_keys(
                candidate_signatures, content_bytes, refreshed_keys
            ):
                raise WebhookSignatureError("ML-DSA-65 signature verification failed")

        replay_expires = max(
            now + self._replay_cache_ttl_seconds,
            float(timestamp + self._timestamp_tolerance_seconds),
        )
        if not self._replay_cache.record(webhook_id, expires=replay_expires, now=now):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")
        return webhook_id
