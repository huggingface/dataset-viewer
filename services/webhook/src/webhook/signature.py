# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import asyncio
import base64
import binascii
import hashlib
import heapq
import hmac
import logging
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional, Union
from urllib.parse import urlsplit

import httpx2 as httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
from starlette.datastructures import Headers

JWKS_PATH = "/api/keys/webhooks"

EXPECTED_ALG = "ml-dsa-65"
EXPECTED_JWK_KTY = "AKP"
EXPECTED_JWK_ALG = "ML-DSA-65"
EXPECTED_JWK_USE = "sig"
EXPECTED_TAG = "hf-system-webhook"
EXPECTED_METHOD = "POST"
EXPECTED_COVERED_COMPONENTS = ("@method", "@target-uri", "content-digest", "webhook-id")

ML_DSA_65_PUBLIC_KEY_SIZE = 1952
ML_DSA_65_SIGNATURE_SIZE = 3309
SHA256_DIGEST_SIZE = 32

MAX_SIGNATURE_LIFETIME_SECONDS = 3600
MAX_CREATED_CLOCK_SKEW_SECONDS = 60
MAX_WEBHOOK_ID_LENGTH = 1024
MAX_SIGNATURE_DICT_MEMBERS = 8
MAX_DIGEST_DICT_MEMBERS = 16

DEFAULT_JWKS_TTL_SECONDS = 600.0
DEFAULT_UNKNOWN_KID_REFRESH_THROTTLE_SECONDS = 30.0
DEFAULT_FAILURE_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_STALE_SECONDS = 3600.0
DEFAULT_REPLAY_CACHE_MAX_SIZE = 100_000
DEFAULT_JWKS_TIMEOUT_SECONDS = 5.0

_SSL_CONTEXT = ssl.create_default_context()

_SF_KEY_FIRST_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz*")
_SF_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_.*-")
_SF_TOKEN_FIRST_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz*")
_SF_TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/!#$%&'*+-.^_`|~")
_B64_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
_B64URL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


class WebhookSignatureError(Exception):
    """Raised when an RFC 9421 webhook signature is malformed, invalid, expired, or replayed."""


class WebhookSignatureReplayError(WebhookSignatureError):
    """Raised when a previously verified Webhook-Id is replayed within its validity window."""


class WebhookSignatureUnavailableError(Exception):
    """Raised when webhook signing keys cannot be fetched or cached keys have exceeded maximum staleness."""


def has_signature_headers(headers: Union[Headers, Mapping[str, str]]) -> bool:
    """Return True if either `Signature` or `Signature-Input` header is present."""
    return bool(_get_header_values(headers, "signature") or _get_header_values(headers, "signature-input"))


def normalize_target_uri(url: str) -> str:
    """Normalize an expected webhook URL for RFC 9421 `@target-uri` binding.

    Lowercases scheme and host, strips userinfo, fragments, default ports (80/443),
    and empty `?`, and ensures a non-empty path (`/`).
    """
    if not isinstance(url, str):
        raise ValueError("Webhook URL must be a string")
    stripped = url.strip()
    if not stripped:
        raise ValueError("Webhook URL must not be empty")
    if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in stripped):
        raise ValueError("Webhook URL must contain only visible ASCII characters")
    parsed = urlsplit(stripped)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Webhook URL scheme must be http or https, got {scheme!r}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Webhook URL must include a hostname")
    try:
        port = parsed.port
    except ValueError as err:
        raise ValueError("Webhook URL has an invalid port") from err
    host = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
        netloc = f"{host}:{port}"
    else:
        netloc = host
    path = parsed.path or "/"
    normalized = f"{scheme}://{netloc}{path}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    return normalized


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
        raise WebhookSignatureError("Invalid base64 byte sequence")
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, ValueError) as err:
        raise WebhookSignatureError("Invalid base64 byte sequence") from err
    if base64.b64encode(raw).decode("ascii") != value:
        raise WebhookSignatureError("Non-canonical base64 byte sequence")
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


def _combine_header_values(values: list[str], header_name: str) -> str:
    cleaned: list[str] = []
    for value in values:
        if "\r" in value or "\n" in value:
            raise WebhookSignatureError(f"Header {header_name} contains forbidden line break")
        cleaned.append(value.strip())
    return ", ".join(cleaned)


@dataclass(frozen=True)
class _ParsedSignatureInput:
    label: str
    raw_params: str
    components: tuple[tuple[str, bool], ...]
    params: dict[str, Any]


class _SFParser:
    """Minimal strict RFC 8941 structured field parser for RFC 9421 / RFC 9530 headers."""

    def __init__(self, text: str) -> None:
        if "\r" in text or "\n" in text:
            raise WebhookSignatureError("Structured field contains forbidden line break")
        self._text = text
        self._len = len(text)
        self._pos = 0

    @property
    def pos(self) -> int:
        return self._pos

    def at_end(self) -> bool:
        return self._pos >= self._len

    def peek(self) -> Optional[str]:
        return self._text[self._pos] if self._pos < self._len else None

    def skip_ows(self) -> None:
        while self._pos < self._len and self._text[self._pos] in (" ", "\t"):
            self._pos += 1

    def skip_sp(self) -> None:
        while self._pos < self._len and self._text[self._pos] == " ":
            self._pos += 1

    def expect(self, char: str) -> None:
        if self._pos >= self._len or self._text[self._pos] != char:
            raise WebhookSignatureError(f"Expected {char!r} at position {self._pos}")
        self._pos += 1

    def parse_key(self) -> str:
        start = self._pos
        if self._pos >= self._len or self._text[self._pos] not in _SF_KEY_FIRST_CHARS:
            raise WebhookSignatureError(f"Invalid structured field key at position {self._pos}")
        self._pos += 1
        while self._pos < self._len and self._text[self._pos] in _SF_KEY_CHARS:
            self._pos += 1
        return self._text[start : self._pos]

    def parse_string(self) -> str:
        self.expect('"')
        out: list[str] = []
        while self._pos < self._len:
            ch = self._text[self._pos]
            self._pos += 1
            if ch == '"':
                return "".join(out)
            if ch == "\\":
                if self._pos >= self._len:
                    raise WebhookSignatureError("Unterminated escape in structured field string")
                escaped = self._text[self._pos]
                if escaped not in ('"', "\\"):
                    raise WebhookSignatureError("Invalid escape sequence in structured field string")
                out.append(escaped)
                self._pos += 1
                continue
            code = ord(ch)
            if code < 0x20 or code > 0x7E:
                raise WebhookSignatureError("Invalid character in structured field string")
            out.append(ch)
        raise WebhookSignatureError("Unterminated structured field string")

    def parse_byte_sequence(self) -> bytes:
        self.expect(":")
        start = self._pos
        while self._pos < self._len and self._text[self._pos] != ":":
            self._pos += 1
        if self._pos >= self._len:
            raise WebhookSignatureError("Unterminated structured field byte sequence")
        raw_b64 = self._text[start : self._pos]
        self._pos += 1
        return _decode_standard_base64(raw_b64)

    def parse_number(self) -> Union[int, float]:
        start = self._pos
        if self._pos < self._len and self._text[self._pos] == "-":
            self._pos += 1
        digits_start = self._pos
        while self._pos < self._len and self._text[self._pos].isascii() and self._text[self._pos].isdigit():
            self._pos += 1
        int_digits = self._pos - digits_start
        if int_digits == 0:
            raise WebhookSignatureError(f"Invalid number at position {start}")
        if self._pos < self._len and self._text[self._pos] == ".":
            if int_digits > 12:
                raise WebhookSignatureError("Decimal integer part too long")
            self._pos += 1
            frac_start = self._pos
            while self._pos < self._len and self._text[self._pos].isascii() and self._text[self._pos].isdigit():
                self._pos += 1
            frac_digits = self._pos - frac_start
            if frac_digits == 0 or frac_digits > 3:
                raise WebhookSignatureError("Invalid decimal fractional part")
            return float(self._text[start : self._pos])
        if int_digits > 15:
            raise WebhookSignatureError("Integer too long")
        return int(self._text[start : self._pos])

    def parse_boolean(self) -> bool:
        self.expect("?")
        if self._pos >= self._len or self._text[self._pos] not in ("0", "1"):
            raise WebhookSignatureError("Invalid structured field boolean")
        val = self._text[self._pos] == "1"
        self._pos += 1
        return val

    def parse_token(self) -> str:
        start = self._pos
        if self._pos >= self._len or self._text[self._pos] not in _SF_TOKEN_FIRST_CHARS:
            raise WebhookSignatureError(f"Invalid structured field token at position {self._pos}")
        self._pos += 1
        while self._pos < self._len and self._text[self._pos] in _SF_TOKEN_CHARS:
            self._pos += 1
        return self._text[start : self._pos]

    def parse_bare_item(self) -> Any:
        ch = self.peek()
        if ch is None:
            raise WebhookSignatureError("Unexpected end of structured field item")
        if ch == '"':
            return self.parse_string()
        if ch == ":":
            return self.parse_byte_sequence()
        if ch == "?":
            return self.parse_boolean()
        if ch == "-" or (ch.isascii() and ch.isdigit()):
            return self.parse_number()
        if ch in _SF_TOKEN_FIRST_CHARS:
            return self.parse_token()
        raise WebhookSignatureError(f"Unexpected structured field item character {ch!r} at position {self._pos}")

    def parse_parameters(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        while self.peek() == ";":
            self._pos += 1
            self.skip_sp()
            key = self.parse_key()
            if key in params:
                raise WebhookSignatureError(f"Duplicate parameter {key!r}")
            if self.peek() == "=":
                self._pos += 1
                params[key] = self.parse_bare_item()
            else:
                params[key] = True
        return params


def _parse_byte_sequence_dict(raw: str, *, max_members: int, header_name: str) -> dict[str, bytes]:
    parser = _SFParser(raw)
    parser.skip_ows()
    if parser.at_end():
        raise WebhookSignatureError(f"Empty {header_name} header")
    result: dict[str, bytes] = {}
    while True:
        if len(result) >= max_members:
            raise WebhookSignatureError(f"Too many members in {header_name} header")
        key = parser.parse_key()
        if key in result:
            raise WebhookSignatureError(f"Duplicate member {key!r} in {header_name} header")
        parser.expect("=")
        result[key] = parser.parse_byte_sequence()
        parser.skip_ows()
        if parser.at_end():
            break
        parser.expect(",")
        parser.skip_ows()
        if parser.at_end():
            raise WebhookSignatureError(f"Trailing comma in {header_name} header")
    return result


def _parse_signature_input_dict(
    raw: str, *, max_members: int = MAX_SIGNATURE_DICT_MEMBERS
) -> dict[str, _ParsedSignatureInput]:
    parser = _SFParser(raw)
    parser.skip_ows()
    if parser.at_end():
        raise WebhookSignatureError("Empty Signature-Input header")
    result: dict[str, _ParsedSignatureInput] = {}
    while True:
        if len(result) >= max_members:
            raise WebhookSignatureError("Too many members in Signature-Input header")
        label = parser.parse_key()
        if label in result:
            raise WebhookSignatureError(f"Duplicate member {label!r} in Signature-Input header")
        parser.expect("=")
        value_start = parser.pos
        parser.expect("(")
        components: list[tuple[str, bool]] = []
        parser.skip_sp()
        while parser.peek() != ")":
            if parser.at_end():
                raise WebhookSignatureError("Unterminated inner list in Signature-Input header")
            component_name = parser.parse_string()
            component_params = parser.parse_parameters()
            components.append((component_name, bool(component_params)))
            if parser.peek() == " ":
                parser.skip_sp()
            elif parser.peek() != ")":
                raise WebhookSignatureError("Expected space or ')' in Signature-Input inner list")
        parser.expect(")")
        params = parser.parse_parameters()
        value_end = parser.pos
        result[label] = _ParsedSignatureInput(
            label=label,
            raw_params=raw[value_start:value_end],
            components=tuple(components),
            params=params,
        )
        parser.skip_ows()
        if parser.at_end():
            break
        parser.expect(",")
        parser.skip_ows()
        if parser.at_end():
            raise WebhookSignatureError("Trailing comma in Signature-Input header")
    return result


class _ReplayCache:
    """Bounded per-process Webhook-Id replay cache keyed until signature `expires`."""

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
    """Verifies RFC 9421 + RFC 9530 ML-DSA-65 Hub system webhook signatures."""

    def __init__(
        self,
        hf_endpoint: str,
        expected_target_uri: str,
        *,
        jwks_path: str = JWKS_PATH,
        ttl_seconds: float = DEFAULT_JWKS_TTL_SECONDS,
        unknown_kid_refresh_throttle_seconds: float = DEFAULT_UNKNOWN_KID_REFRESH_THROTTLE_SECONDS,
        failure_backoff_seconds: float = DEFAULT_FAILURE_BACKOFF_SECONDS,
        max_stale_seconds: float = DEFAULT_MAX_STALE_SECONDS,
        replay_cache_max_size: int = DEFAULT_REPLAY_CACHE_MAX_SIZE,
        timeout_seconds: float = DEFAULT_JWKS_TIMEOUT_SECONDS,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        monotonic_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._expected_target_uri = normalize_target_uri(expected_target_uri)
        self._jwks_url = f"{hf_endpoint.rstrip('/')}{jwks_path}"
        self._ttl_seconds = ttl_seconds
        self._unknown_kid_refresh_throttle_seconds = unknown_kid_refresh_throttle_seconds
        self._failure_backoff_seconds = failure_backoff_seconds
        self._max_stale_seconds = max_stale_seconds
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._monotonic = monotonic_clock
        self._wall_clock = wall_clock

        self._keys: dict[str, MLDSA65PublicKey] = {}
        self._last_success_at: Optional[float] = None
        self._last_failure_at: Optional[float] = None
        self._last_unknown_kid_refresh_at: Optional[float] = None
        self._lock = asyncio.Lock()
        self._replay_cache = _ReplayCache(max_size=replay_cache_max_size)

    @property
    def expected_target_uri(self) -> str:
        return self._expected_target_uri

    @property
    def jwks_url(self) -> str:
        return self._jwks_url

    def _in_failure_backoff(self, now: float) -> bool:
        return self._last_failure_at is not None and (now - self._last_failure_at) < self._failure_backoff_seconds

    def _unknown_kid_refresh_throttled(self, now: float) -> bool:
        return (
            self._last_unknown_kid_refresh_at is not None
            and (now - self._last_unknown_kid_refresh_at) < self._unknown_kid_refresh_throttle_seconds
        )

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
        self._last_success_at = self._monotonic()
        self._last_failure_at = None
        return True

    async def _get_public_key(self, kid: str) -> Optional[MLDSA65PublicKey]:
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

        now = self._monotonic()
        if self._last_success_at is None or (now - self._last_success_at) > self._max_stale_seconds:
            raise WebhookSignatureUnavailableError("Cached webhook signing keys have exceeded maximum staleness")

        key = self._keys.get(kid)
        if key is not None:
            return key

        if not self._unknown_kid_refresh_throttled(now) and not self._in_failure_backoff(now):
            async with self._lock:
                key = self._keys.get(kid)
                if key is not None:
                    return key
                now = self._monotonic()
                if self._last_success_at is None or (now - self._last_success_at) > self._max_stale_seconds:
                    raise WebhookSignatureUnavailableError(
                        "Cached webhook signing keys have exceeded maximum staleness"
                    )
                if not self._unknown_kid_refresh_throttled(now) and not self._in_failure_backoff(now):
                    self._last_unknown_kid_refresh_at = now
                    await self._fetch_and_swap_keys()

        now = self._monotonic()
        if self._last_success_at is None or (now - self._last_success_at) > self._max_stale_seconds:
            raise WebhookSignatureUnavailableError("Cached webhook signing keys have exceeded maximum staleness")

        return self._keys.get(kid)

    @staticmethod
    def _validate_candidate(
        entry: _ParsedSignatureInput,
        sig_bytes: bytes,
        now: float,
    ) -> tuple[str, int]:
        if any(has_params for _, has_params in entry.components):
            raise WebhookSignatureError("Covered components must not carry parameters")
        component_names = tuple(name for name, _ in entry.components)
        if component_names != EXPECTED_COVERED_COMPONENTS:
            raise WebhookSignatureError(f"Unexpected covered components: {component_names!r}")

        alg = entry.params.get("alg")
        if not isinstance(alg, str) or alg != EXPECTED_ALG:
            raise WebhookSignatureError(f"Unsupported or missing signature alg: {alg!r}")

        tag = entry.params.get("tag")
        if not isinstance(tag, str) or tag != EXPECTED_TAG:
            raise WebhookSignatureError(f"Unsupported or missing signature tag: {tag!r}")

        keyid = entry.params.get("keyid")
        if not isinstance(keyid, str) or not keyid:
            raise WebhookSignatureError("Missing or invalid signature keyid")

        created = entry.params.get("created")
        expires = entry.params.get("expires")
        if type(created) is not int or type(expires) is not int:
            raise WebhookSignatureError("Signature created and expires must be integers")
        if created < 0 or expires < 0:
            raise WebhookSignatureError("Signature created and expires must be non-negative")
        lifetime = expires - created
        if lifetime < 0 or lifetime > MAX_SIGNATURE_LIFETIME_SECONDS:
            raise WebhookSignatureError("Signature validity window is invalid or exceeds maximum lifetime")
        if created > now + MAX_CREATED_CLOCK_SKEW_SECONDS:
            raise WebhookSignatureError("Signature created timestamp is too far in the future")
        if now > expires:
            raise WebhookSignatureError("Signature has expired")

        if len(sig_bytes) != ML_DSA_65_SIGNATURE_SIZE:
            raise WebhookSignatureError(
                f"Expected {ML_DSA_65_SIGNATURE_SIZE}-byte ML-DSA-65 signature, got {len(sig_bytes)}"
            )
        return keyid, expires

    async def verify(
        self,
        *,
        method: str,
        headers: Union[Headers, Mapping[str, str]],
        body: bytes,
    ) -> str:
        """Verify RFC 9421 + RFC 9530 ML-DSA-65 webhook request headers and raw body.

        Returns the verified `Webhook-Id`.
        """
        if method.upper() != EXPECTED_METHOD:
            raise WebhookSignatureError(f"Unsupported HTTP method for signed webhook: {method!r}")

        sig_input_values = _get_header_values(headers, "signature-input")
        sig_values = _get_header_values(headers, "signature")
        content_digest_values = _get_header_values(headers, "content-digest")
        webhook_id_values = _get_header_values(headers, "webhook-id")

        if not sig_input_values:
            raise WebhookSignatureError("Missing Signature-Input header")
        if not sig_values:
            raise WebhookSignatureError("Missing Signature header")
        if not content_digest_values:
            raise WebhookSignatureError("Missing Content-Digest header")
        if len(webhook_id_values) != 1:
            raise WebhookSignatureError("Webhook-Id header must be present exactly once")

        raw_webhook_id = webhook_id_values[0]
        if "\r" in raw_webhook_id or "\n" in raw_webhook_id:
            raise WebhookSignatureError("Webhook-Id header contains forbidden line break")
        webhook_id = raw_webhook_id.strip()
        if (
            not webhook_id
            or len(webhook_id) > MAX_WEBHOOK_ID_LENGTH
            or not all(0x20 <= ord(ch) <= 0x7E for ch in webhook_id)
        ):
            raise WebhookSignatureError("Invalid Webhook-Id header")

        raw_sig_input = _combine_header_values(sig_input_values, "Signature-Input")
        raw_sig = _combine_header_values(sig_values, "Signature")
        raw_content_digest = _combine_header_values(content_digest_values, "Content-Digest")

        sig_inputs = _parse_signature_input_dict(raw_sig_input)
        signatures = _parse_byte_sequence_dict(
            raw_sig, max_members=MAX_SIGNATURE_DICT_MEMBERS, header_name="Signature"
        )
        digests = _parse_byte_sequence_dict(
            raw_content_digest, max_members=MAX_DIGEST_DICT_MEMBERS, header_name="Content-Digest"
        )

        expected_sha256 = digests.get("sha-256")
        if expected_sha256 is None or len(expected_sha256) != SHA256_DIGEST_SIZE:
            raise WebhookSignatureError("Content-Digest header must include a valid 32-byte sha-256 digest")

        matching_labels = [label for label in sig_inputs if label in signatures]
        if not matching_labels:
            raise WebhookSignatureError("No matching signature label between Signature-Input and Signature")

        now = self._wall_clock()
        valid_candidates: list[tuple[_ParsedSignatureInput, bytes, str, int]] = []
        last_validation_error: Optional[WebhookSignatureError] = None
        for label in matching_labels:
            entry = sig_inputs[label]
            sig_bytes = signatures[label]
            try:
                keyid, expires = self._validate_candidate(entry, sig_bytes, now)
            except WebhookSignatureError as err:
                last_validation_error = err
                continue
            valid_candidates.append((entry, sig_bytes, keyid, expires))

        if not valid_candidates:
            if last_validation_error is not None:
                raise last_validation_error
            raise WebhookSignatureError("No valid signature candidate")

        if self._replay_cache.contains(webhook_id, now=now):
            raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")

        actual_sha256 = hashlib.sha256(body).digest()
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            raise WebhookSignatureError("Content-Digest does not match request body")

        last_crypto_error: Optional[WebhookSignatureError] = None
        last_unavailable_error: Optional[WebhookSignatureUnavailableError] = None
        for entry, sig_bytes, keyid, expires in valid_candidates:
            try:
                public_key = await self._get_public_key(keyid)
            except WebhookSignatureUnavailableError as err:
                last_unavailable_error = err
                continue
            if public_key is None:
                last_crypto_error = WebhookSignatureError(f"Unknown signing key id: {keyid!r}")
                continue

            signature_base = "\n".join(
                (
                    f'"@method": {EXPECTED_METHOD}',
                    f'"@target-uri": {self._expected_target_uri}',
                    f'"content-digest": {raw_content_digest}',
                    f'"webhook-id": {webhook_id}',
                    f'"@signature-params": {entry.raw_params}',
                )
            )
            try:
                signature_base_bytes = signature_base.encode("ascii")
            except UnicodeEncodeError as err:
                last_crypto_error = WebhookSignatureError("Signature base contains non-ASCII characters")
                logging.debug(f"Non-ASCII signature base: {err}")
                continue

            try:
                public_key.verify(sig_bytes, signature_base_bytes)
            except InvalidSignature:
                last_crypto_error = WebhookSignatureError("ML-DSA-65 signature verification failed")
                continue

            if not self._replay_cache.record(webhook_id, expires=float(expires), now=now):
                raise WebhookSignatureReplayError(f"Replayed webhook delivery: {webhook_id}")
            return webhook_id

        if last_unavailable_error is not None:
            raise last_unavailable_error
        if last_crypto_error is not None:
            raise last_crypto_error
        raise WebhookSignatureError("Webhook signature verification failed")
