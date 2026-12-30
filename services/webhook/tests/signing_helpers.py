# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import base64
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from webhook.signature import V3H_CONTEXT, V3H_SIGNATURE_PREFIX


def _b64url_nopad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


@dataclass
class SigningKeyPair:
    private_key: MLDSA65PrivateKey
    pub_bytes: bytes
    pub_b64url: str
    kid: str

    @classmethod
    def generate(cls, kid: Optional[str] = None) -> "SigningKeyPair":
        private_key = MLDSA65PrivateKey.generate()
        pub_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        pub_b64url = _b64url_nopad(pub_bytes)
        if kid is None:
            # RFC 7638 / RFC 9964 canonical JWK thumbprint for AKP
            canonical = json.dumps(
                {"alg": "ML-DSA-65", "kty": "AKP", "pub": pub_b64url},
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            kid = _b64url_nopad(hashlib.sha256(canonical).digest())
        return cls(
            private_key=private_key,
            pub_bytes=pub_bytes,
            pub_b64url=pub_b64url,
            kid=kid,
        )

    def to_jwk(self) -> dict[str, Any]:
        return {
            "kty": "AKP",
            "alg": "ML-DSA-65",
            "use": "sig",
            "kid": self.kid,
            "pub": self.pub_b64url,
        }

    def sign_token(
        self,
        *,
        body: bytes,
        endpoint_id: str,
        webhook_id: str = "msg_delivery_1",
        timestamp: int = 1_700_000_050,
        context: Optional[bytes] = V3H_CONTEXT,
        prefix: str = V3H_SIGNATURE_PREFIX,
        sig_bytes_override: Optional[bytes] = None,
    ) -> str:
        content = f"{endpoint_id}.{webhook_id}.{timestamp}.".encode("utf-8") + body
        if sig_bytes_override is not None:
            sig_bytes = sig_bytes_override
        elif context is None:
            sig_bytes = self.private_key.sign(content)
        else:
            sig_bytes = self.private_key.sign(content, context=context)
        sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
        return f"{prefix}{sig_b64}"

    def sign_headers(
        self,
        *,
        body: bytes,
        endpoint_id: str,
        webhook_id: str = "msg_delivery_1",
        timestamp: int = 1_700_000_050,
        context: Optional[bytes] = V3H_CONTEXT,
        prefix: str = V3H_SIGNATURE_PREFIX,
        sig_bytes_override: Optional[bytes] = None,
        extra_tokens: tuple[str, ...] = (),
        prepend_tokens: tuple[str, ...] = (),
    ) -> dict[str, str]:
        token = self.sign_token(
            body=body,
            endpoint_id=endpoint_id,
            webhook_id=webhook_id,
            timestamp=timestamp,
            context=context,
            prefix=prefix,
            sig_bytes_override=sig_bytes_override,
        )
        all_tokens = (*prepend_tokens, token, *extra_tokens)
        return {
            "Webhook-Id": webhook_id,
            "Webhook-Timestamp": str(timestamp),
            "Webhook-Signature": " ".join(all_tokens),
        }
