# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import base64
import hashlib
from dataclasses import dataclass
from typing import Any, Optional

import httpx2 as httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from webhook.signature import V3H_CONTEXT, V3H_SIGNATURE_PREFIX, WebhookSignatureVerifier

DEFAULT_ENDPOINT_ID = "ep_test_webhook"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
FIXED_NOW = 1_700_000_050.0


@dataclass
class Clock:
    value: float

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@dataclass
class SigningKeyPair:
    private_key: MLDSA65PrivateKey
    pub_bytes: bytes
    pub_b64url: str
    kid: str

    @classmethod
    def generate(cls) -> "SigningKeyPair":
        private_key = MLDSA65PrivateKey.generate()
        pub_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
        pub_b64url = base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode("ascii")
        return cls(private_key, pub_bytes, pub_b64url, hashlib.sha256(pub_bytes).hexdigest()[:16])

    def to_jwk(self) -> dict[str, Any]:
        return {"kty": "AKP", "alg": "ML-DSA-65", "use": "sig", "kid": self.kid, "pub": self.pub_b64url}

    def sign_token(
        self,
        *,
        body: bytes = b"{}",
        endpoint_id: str = DEFAULT_ENDPOINT_ID,
        webhook_id: str = "msg_1",
        timestamp: int = int(FIXED_NOW),
        context: Optional[bytes] = V3H_CONTEXT,
    ) -> str:
        content = f"{endpoint_id}.{webhook_id}.{timestamp}.".encode("utf-8") + body
        sig = self.private_key.sign(content) if context is None else self.private_key.sign(content, context=context)
        return f"{V3H_SIGNATURE_PREFIX}{base64.b64encode(sig).decode('ascii')}"

    def sign_headers(
        self,
        *,
        body: bytes = b"{}",
        endpoint_id: str = DEFAULT_ENDPOINT_ID,
        webhook_id: str = "msg_1",
        timestamp: int = int(FIXED_NOW),
        context: Optional[bytes] = V3H_CONTEXT,
        prepend_tokens: tuple[str, ...] = (),
    ) -> dict[str, str]:
        token = self.sign_token(
            body=body, endpoint_id=endpoint_id, webhook_id=webhook_id, timestamp=timestamp, context=context
        )
        return {
            "Webhook-Id": webhook_id,
            "Webhook-Timestamp": str(timestamp),
            "Webhook-Signature": " ".join((*prepend_tokens, token)),
        }


def make_verifier(
    source: Any,
    *,
    status_code: int = 200,
    endpoint_id: str = DEFAULT_ENDPOINT_ID,
    monotonic_clock: Optional[Clock] = None,
    wall_clock: Optional[Clock] = None,
    replay_cache_max_size: int = 100_000,
) -> WebhookSignatureVerifier:
    def default_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": source}) if status_code == 200 else httpx.Response(status_code)

    return WebhookSignatureVerifier(
        hf_endpoint=DEFAULT_HF_ENDPOINT,
        endpoint_id=endpoint_id,
        transport=httpx.MockTransport(source if callable(source) else default_handler),
        monotonic_clock=monotonic_clock or Clock(1000.0),
        wall_clock=wall_clock or Clock(FIXED_NOW),
        replay_cache_max_size=replay_cache_max_size,
    )
