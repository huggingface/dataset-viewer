# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import base64
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from webhook.signature import EXPECTED_ALG, EXPECTED_COVERED_COMPONENTS, EXPECTED_TAG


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

    def sign_headers(
        self,
        *,
        body: bytes,
        target_uri: str,
        webhook_id: str = "wh_delivery_1",
        created: int = 1_700_000_000,
        expires: int = 1_700_000_300,
        method: str = "POST",
        alg: str = EXPECTED_ALG,
        tag: Optional[str] = EXPECTED_TAG,
        keyid: Optional[str] = None,
        label: str = "sig1",
        covered_components: tuple[str, ...] = EXPECTED_COVERED_COMPONENTS,
        content_digest: Optional[str] = None,
        extra_params: str = "",
        sig_bytes_override: Optional[bytes] = None,
    ) -> dict[str, str]:
        if content_digest is None:
            digest_b64 = base64.b64encode(hashlib.sha256(body).digest()).decode("ascii")
            content_digest = f"sha-256=:{digest_b64}:"
        effective_kid = self.kid if keyid is None else keyid
        components_str = " ".join(f'"{c}"' for c in covered_components)
        param_parts = [
            f"created={created}",
            f"expires={expires}",
            f'keyid="{effective_kid}"',
            f'alg="{alg}"',
        ]
        if tag is not None:
            param_parts.append(f'tag="{tag}"')
        sig_params = f"({components_str});" + ";".join(param_parts) + extra_params
        signature_base = "\n".join(
            (
                f'"@method": {method}',
                f'"@target-uri": {target_uri}',
                f'"content-digest": {content_digest}',
                f'"webhook-id": {webhook_id}',
                f'"@signature-params": {sig_params}',
            )
        ).encode("ascii")
        sig_bytes = sig_bytes_override if sig_bytes_override is not None else self.private_key.sign(signature_base)
        sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
        return {
            "Content-Digest": content_digest,
            "Webhook-Id": webhook_id,
            "Signature-Input": f"{label}={sig_params}",
            "Signature": f"{label}=:{sig_b64}:",
        }
