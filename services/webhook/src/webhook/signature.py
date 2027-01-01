# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Standard Webhooks `v3h` (ML-DSA-65) verification (standard-webhooks#415) with bounded per-process replay cache."""

import asyncio
import base64
import logging
import re
import ssl
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

import httpx2 as httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
from starlette.datastructures import Headers

JWKS_PATH = "/api/keys/webhooks"
V3H_SIGNATURE_PREFIX = "v3h,"
V3H_CONTEXT = b"standard-webhooks/v3h"
ML_DSA_65_PUBLIC_KEY_SIZE = 1952
ML_DSA_65_SIGNATURE_SIZE = 3309
V3H_SIGNATURE_BASE64_CHARS = 4412  # 3309 bytes is a multiple of 3 (no '=' padding)
MAX_SIGNATURE_HEADER_BYTES = 32_768
MAX_SIGNATURE_TOKENS = 32
MAX_SIGNATURE_CANDIDATES = 8
MAX_SAFE_TIMESTAMP = 9_007_199_254_740_991
TIMESTAMP_TOLERANCE_SECONDS = 300
MAX_WEBHOOK_ID_LENGTH = 1024
JWKS_TTL_SECONDS = 600.0
KEY_MISS_REFRESH_THROTTLE_SECONDS = 30.0
FAILURE_BACKOFF_SECONDS = 5.0
MAX_STALE_SECONDS = 3600.0
REPLAY_CACHE_MAX_SIZE = 100_000
JWKS_TIMEOUT_SECONDS = 5.0

# Reuse a single stdlib SSLContext to avoid per-request truststore/SSLContext overhead.
_SSL_CONTEXT = ssl.create_default_context()
# Bounded to 16 digits (matching MAX_SAFE_TIMESTAMP) so int() never hits Python's digit limit.
_CANONICAL_UINT_RE = re.compile(r"0|[1-9][0-9]{0,15}", re.ASCII)
_B64URL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
HeaderMap = Union[Headers, Mapping[str, str]]


class WebhookSignatureError(Exception):
    pass


class WebhookSignatureReplayError(WebhookSignatureError):
    pass


class WebhookSignatureUnavailableError(Exception):
    pass


@dataclass(frozen=True)
class ParsedSignatureHeaders:
    webhook_id: str
    timestamp: int
    candidates: tuple[bytes, ...]
    verified_at: float


def validate_endpoint_id(endpoint_id: str) -> str:
    if (
        not endpoint_id
        or endpoint_id != endpoint_id.strip()
        or "." in endpoint_id
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in endpoint_id)
    ):
        raise ValueError("Invalid webhook endpoint_id")
    return endpoint_id


def _parse_jwks_map(payload: Any) -> dict[bytes, MLDSA65PublicKey]:
    if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
        raise ValueError("JWKS payload must be a JSON object containing a 'keys' list")

    keys: dict[bytes, MLDSA65PublicKey] = {}
    for index, entry in enumerate(payload["keys"]):
        if (
            not isinstance(entry, dict)
            or entry.get("kty") != "AKP"
            or entry.get("alg") != "ML-DSA-65"
            or entry.get("use") not in (None, "sig")
        ):
            continue
        key_ops = entry.get("key_ops")
        if key_ops is not None and (not isinstance(key_ops, list) or "verify" not in key_ops):
            continue
        try:
            pub = entry.get("pub")
            if not isinstance(pub, str) or not pub or len(pub) % 4 == 1 or not _B64URL_CHARS.issuperset(pub):
                raise ValueError("missing or invalid unpadded base64url 'pub'")
            pub_bytes = base64.urlsafe_b64decode((pub + "=" * (-len(pub) % 4)).encode("ascii"))
            if base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode("ascii") != pub:
                raise ValueError("non-canonical base64url 'pub'")
            if len(pub_bytes) != ML_DSA_65_PUBLIC_KEY_SIZE:
                raise ValueError(f"Expected {ML_DSA_65_PUBLIC_KEY_SIZE}-byte key, got {len(pub_bytes)}")
            if pub_bytes not in keys:
                keys[pub_bytes] = MLDSA65PublicKey.from_public_bytes(pub_bytes)
        except Exception as err:
            logging.warning(f"Skipping malformed ML-DSA-65 JWK entry #{index}: {err}")
    return keys


def parse_jwks(payload: Any) -> list[MLDSA65PublicKey]:
    """Parse RFC 7517 JWKS JSON for ML-DSA-65 signing keys, skipping unfamiliar/malformed entries."""
    return list(_parse_jwks_map(payload).values())


def _single_header(headers: HeaderMap, name: str) -> str:
    values = (
        list(headers.getlist(name))
        if isinstance(headers, Headers)
        else [v for k, v in headers.items() if k.lower() == name.lower()]
    )
    if len(values) != 1:
        raise WebhookSignatureError(f"{name} header must be present exactly once")
    return values[0]


def _parse_v3h_candidates(headers: HeaderMap) -> tuple[bytes, ...]:
    raw = _single_header(headers, "Webhook-Signature")
    if len(raw.encode("utf-8")) > MAX_SIGNATURE_HEADER_BYTES:
        raise WebhookSignatureError("Webhook-Signature header exceeds maximum size")
    tokens = raw.split(" ", MAX_SIGNATURE_TOKENS + 1)
    if len(tokens) > MAX_SIGNATURE_TOKENS:
        raise WebhookSignatureError("Too many tokens in Webhook-Signature header")

    candidates: dict[bytes, None] = {}
    seen_v3h = 0
    for token in tokens:
        if not token.startswith(V3H_SIGNATURE_PREFIX):
            continue
        if seen_v3h >= MAX_SIGNATURE_CANDIDATES:
            break
        seen_v3h += 1
        sig_b64 = token[len(V3H_SIGNATURE_PREFIX) :]
        if len(sig_b64) != V3H_SIGNATURE_BASE64_CHARS or "=" in sig_b64:
            continue
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        except ValueError:
            continue
        if len(sig_bytes) == ML_DSA_65_SIGNATURE_SIZE and base64.b64encode(sig_bytes).decode("ascii") == sig_b64:
            candidates[sig_bytes] = None

    if not candidates:
        msg = "No v3h signature token found" if seen_v3h == 0 else "No valid 3309-byte v3h signature found"
        raise WebhookSignatureError(f"{msg} in Webhook-Signature header")
    return tuple(candidates)


class _ReplayCache:
    def __init__(self, max_size: int = REPLAY_CACHE_MAX_SIZE) -> None:
        if max_size <= 0:
            raise ValueError("replay_cache_max_size must be positive")
        self._max_size = max_size
        self._entries: dict[str, float] = {}

    def contains(self, webhook_id: str, now: float) -> bool:
        expires = self._entries.get(webhook_id)
        if expires is not None and expires >= now:
            return True
        self._entries.pop(webhook_id, None)
        return False

    def record(self, webhook_id: str, expires: float, now: float) -> bool:
        if self.contains(webhook_id, now):
            return False
        if len(self._entries) >= self._max_size:
            self._entries = {wid: exp for wid, exp in self._entries.items() if exp >= now}
            if len(self._entries) >= self._max_size:
                del self._entries[next(iter(self._entries))]
        self._entries[webhook_id] = expires
        return True


class WebhookSignatureVerifier:
    def __init__(
        self,
        hf_endpoint: str,
        endpoint_id: str,
        *,
        replay_cache_max_size: int = REPLAY_CACHE_MAX_SIZE,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        monotonic_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.endpoint_id = validate_endpoint_id(endpoint_id)
        self.jwks_url = f"{hf_endpoint.rstrip('/')}{JWKS_PATH}"
        self._transport = transport
        self._monotonic = monotonic_clock
        self._wall_clock = wall_clock
        self._keys: dict[bytes, MLDSA65PublicKey] = {}
        self._last_success_at: Optional[float] = None
        self._last_failure_at: Optional[float] = None
        self._last_key_miss_refresh_at: Optional[float] = None
        self._lock = asyncio.Lock()
        self._replay_cache = _ReplayCache(max_size=replay_cache_max_size)

    async def _fetch_and_swap_keys(self) -> bool:
        try:
            async with httpx.AsyncClient(
                verify=_SSL_CONTEXT, transport=self._transport, follow_redirects=False
            ) as client:
                response = await client.get(self.jwks_url, timeout=JWKS_TIMEOUT_SECONDS)
                response.raise_for_status()
                parsed = _parse_jwks_map(response.json())
            if not parsed:
                raise ValueError("JWKS response contained no usable ML-DSA-65 signing keys")
        except Exception as err:
            self._last_failure_at = self._monotonic()
            logging.warning(f"Failed to fetch webhook signing keys from {self.jwks_url}: {err}")
            return False
        self._keys = parsed
        self._last_success_at = self._monotonic()
        self._last_failure_at = None
        return True

    async def _refresh(
        self, *, force: bool = False, previous_keys: Optional[dict[bytes, MLDSA65PublicKey]] = None
    ) -> dict[bytes, MLDSA65PublicKey]:
        now = self._monotonic()
        if not force and self._last_success_at is not None and (now - self._last_success_at) < JWKS_TTL_SECONDS:
            return self._keys

        async with self._lock:
            now = self._monotonic()
            in_backoff = self._last_failure_at is not None and (now - self._last_failure_at) < FAILURE_BACKOFF_SECONDS
            if force:
                if previous_keys is not None and self._keys.keys() != previous_keys.keys():
                    pass
                elif in_backoff:
                    raise WebhookSignatureUnavailableError("Webhook signing keys unavailable (failure backoff)")
                elif (
                    self._last_key_miss_refresh_at is None
                    or (now - self._last_key_miss_refresh_at) >= KEY_MISS_REFRESH_THROTTLE_SECONDS
                ):
                    if not await self._fetch_and_swap_keys():
                        raise WebhookSignatureUnavailableError("Failed to refresh webhook signing keys")
                    self._last_key_miss_refresh_at = self._monotonic()
            elif (
                self._last_success_at is None or (now - self._last_success_at) >= JWKS_TTL_SECONDS
            ) and not in_backoff:
                await self._fetch_and_swap_keys()

        if self._last_success_at is None or (self._monotonic() - self._last_success_at) > MAX_STALE_SECONDS:
            raise WebhookSignatureUnavailableError("Webhook signing keys unavailable or exceeded max staleness")
        return self._keys

    async def warm(self) -> bool:
        try:
            await self._refresh(force=False)
            return True
        except Exception as err:
            logging.warning(f"Failed to pre-warm webhook signing keys from {self.jwks_url}: {err}")
            return False

    @staticmethod
    def _verify_against_keys(
        candidate_signatures: Sequence[bytes], content_bytes: bytes, keys: Iterable[MLDSA65PublicKey]
    ) -> bool:
        for sig_bytes in candidate_signatures:
            for public_key in keys:
                try:
                    public_key.verify(sig_bytes, content_bytes, context=V3H_CONTEXT)
                    return True
                except InvalidSignature:
                    continue
        return False

    def parse_headers(self, headers: HeaderMap) -> ParsedSignatureHeaders:
        webhook_id = _single_header(headers, "Webhook-Id").strip(" \t")
        if (
            not webhook_id
            or "." in webhook_id
            or len(webhook_id) > MAX_WEBHOOK_ID_LENGTH
            or not all(0x20 <= ord(ch) <= 0x7E for ch in webhook_id)
        ):
            raise WebhookSignatureError("Invalid Webhook-Id header")

        now = self._wall_clock()
        raw_ts = _single_header(headers, "Webhook-Timestamp")
        if not _CANONICAL_UINT_RE.fullmatch(raw_ts):
            raise WebhookSignatureError("Webhook-Timestamp must be a canonical unsigned integer")
        timestamp = int(raw_ts)
        if timestamp > MAX_SAFE_TIMESTAMP:
            raise WebhookSignatureError("Webhook-Timestamp exceeds maximum safe integer")
        if abs(now - timestamp) > TIMESTAMP_TOLERANCE_SECONDS:
            raise WebhookSignatureError("Webhook-Timestamp is outside allowed tolerance")

        candidates = _parse_v3h_candidates(headers)
        if self._replay_cache.contains(webhook_id, now=now):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")
        return ParsedSignatureHeaders(
            webhook_id=webhook_id, timestamp=timestamp, candidates=candidates, verified_at=now
        )

    def record_delivery(self, parsed: ParsedSignatureHeaders) -> bool:
        now = max(parsed.verified_at, self._wall_clock())
        expires = max(now, float(parsed.timestamp)) + TIMESTAMP_TOLERANCE_SECONDS + 1.0
        return self._replay_cache.record(parsed.webhook_id, expires=expires, now=now)

    async def verify_body(self, parsed: ParsedSignatureHeaders, body: bytes, *, record_replay: bool = True) -> str:
        content = f"{self.endpoint_id}.{parsed.webhook_id}.{parsed.timestamp}.".encode("utf-8") + body
        keys = await self._refresh(force=False)
        if not self._verify_against_keys(parsed.candidates, content, keys.values()):
            refreshed = await self._refresh(force=True, previous_keys=keys)
            if refreshed.keys() == keys.keys() or not self._verify_against_keys(
                parsed.candidates, content, refreshed.values()
            ):
                raise WebhookSignatureError("ML-DSA-65 signature verification failed")

        if record_replay and not self.record_delivery(parsed):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {parsed.webhook_id}")
        return parsed.webhook_id

    async def verify(self, *, headers: HeaderMap, body: bytes, record_replay: bool = True) -> str:
        return await self.verify_body(self.parse_headers(headers), body, record_replay=record_replay)
