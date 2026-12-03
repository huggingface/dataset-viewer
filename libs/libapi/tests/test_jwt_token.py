# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import datetime
from contextlib import nullcontext as does_not_raise
from typing import Any, Optional, Union
from unittest.mock import patch

import anyio
import jwt
import pytest
from ecdsa import Ed25519, SigningKey

from libapi.config import ApiConfig
from libapi.exceptions import (
    JWTExpiredSignature,
    JWTInvalidClaimIss,
    JWTInvalidClaimRead,
    JWTInvalidClaimSub,
    JWTInvalidKeyOrAlgorithm,
    JWTInvalidSignature,
    JWTKeysError,
    JWTMissingRequiredClaim,
)
from libapi.jwt_token import (
    create_algorithm,
    get_jwt_public_keys,
    parse_jwt_public_key_pem,
    parse_jwt_public_keys_json,
    refresh_jwt_public_keys_regularly,
    validate_jwt,
)

algorithm_name_eddsa = "EdDSA"
algorithm_name_rs256 = "RS256"
algorithm_name_hs256 = "HS256"
algorithm_name_unknown = "unknown"


@pytest.mark.parametrize(
    "algorithm_name,expectation",
    [
        (algorithm_name_eddsa, does_not_raise()),
        (algorithm_name_rs256, does_not_raise()),
        (algorithm_name_hs256, does_not_raise()),
        (algorithm_name_unknown, pytest.raises(RuntimeError)),
    ],
)
def test_create_algorithm(algorithm_name: str, expectation: Any) -> None:
    with expectation:
        create_algorithm(algorithm_name)


algorithm_eddsa = create_algorithm(algorithm_name_eddsa)
eddsa_public_key_json_payload = {"crv": "Ed25519", "x": "-RBhgyNluwaIL5KFJb6ZOL2H1nmyI8mW4Z2EHGDGCXM", "kty": "OKP"}
# ^ given by https://huggingface.co/api/keys/jwt (as of 2023/08/18)
eddsa_public_key_pem = """-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEA+RBhgyNluwaIL5KFJb6ZOL2H1nmyI8mW4Z2EHGDGCXM=
-----END PUBLIC KEY-----
"""
another_algorithm_public_key_json_payload = {
    "alg": "EC",
    "crv": "P-256",
    "x": "MKBCTNIcKUSDii11ySs3526iDZ8AiTo7Tu6KPAqv7D4",
    "y": "4Etl6SRW2YiLUrN5vfvVHuhp7x8PxltmWWlbbM4IFyM",
    "use": "enc",
    "kid": "1",
}


@pytest.mark.parametrize(
    "payload,expected_pems,expectation",
    [
        ([], None, pytest.raises(ValueError)),
        (eddsa_public_key_json_payload, None, pytest.raises(ValueError)),
        # a single incompatible key yields no keys (no error)
        ([another_algorithm_public_key_json_payload], [], does_not_raise()),
        # a single valid key
        ([eddsa_public_key_json_payload], [eddsa_public_key_pem], does_not_raise()),
        # the kid member is ignored
        ([{**eddsa_public_key_json_payload, "kid": "key-1"}], [eddsa_public_key_pem], does_not_raise()),
        # key rotation: a valid key followed by an incompatible key -> only the valid one is returned
        (
            [eddsa_public_key_json_payload, another_algorithm_public_key_json_payload],
            [eddsa_public_key_pem],
            does_not_raise(),
        ),
        # key rotation: an incompatible key followed by a valid key -> only the valid one is returned
        (
            [another_algorithm_public_key_json_payload, eddsa_public_key_json_payload],
            [eddsa_public_key_pem],
            does_not_raise(),
        ),
    ],
)
def test_parse_jwt_public_keys_json(payload: Any, expected_pems: list[str], expectation: Any) -> None:
    with expectation:
        pems = parse_jwt_public_keys_json(algorithm=algorithm_eddsa, payload=payload)
        assert pems == expected_pems


eddsa_public_key_pem_with_bad_linebreaks = (
    "-----BEGIN PUBLIC KEY-----\\nMCowBQYDK2VwAyEA+RBhgyNluwaIL5KFJb6ZOL2H1nmyI8mW4Z2EHGDGCXM=\\n-----END PUBLIC"
    " KEY-----"
)


@pytest.mark.parametrize(
    "payload,expected_pem,expectation",
    [
        (eddsa_public_key_pem_with_bad_linebreaks, None, pytest.raises(Exception)),
        (eddsa_public_key_pem, eddsa_public_key_pem, does_not_raise()),
    ],
)
def test_parse_jwt_public_key_pem(payload: Any, expected_pem: str, expectation: Any) -> None:
    with expectation:
        pem = parse_jwt_public_key_pem(algorithm=algorithm_eddsa, payload=payload)
        if expected_pem:
            assert pem == expected_pem


private_key_ok = SigningKey.generate(curve=Ed25519)
private_key_pem_ok = private_key_ok.to_pem(format="pkcs8")
public_key_pem_ok = private_key_ok.get_verifying_key().to_pem().decode("utf-8")

other_private_key = SigningKey.generate(curve=Ed25519)
other_private_key_pem = other_private_key.to_pem(format="pkcs8")
other_public_key_pem = other_private_key.get_verifying_key().to_pem().decode("utf-8")


@pytest.mark.parametrize(
    "keys_env_var,expected_keys",
    [
        ("", []),
        (public_key_pem_ok, [public_key_pem_ok]),
        (f"{public_key_pem_ok},{public_key_pem_ok}", [public_key_pem_ok, public_key_pem_ok]),
        (f"{public_key_pem_ok},{other_public_key_pem}", [public_key_pem_ok, other_public_key_pem]),
        (
            f"{public_key_pem_ok},{other_public_key_pem},{eddsa_public_key_pem}",
            [public_key_pem_ok, other_public_key_pem, eddsa_public_key_pem],
        ),
    ],
)
def test_get_jwt_public_keys_from_env(keys_env_var: str, expected_keys: list[str]) -> None:
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("API_HF_JWT_ADDITIONAL_PUBLIC_KEYS", keys_env_var)
    api_config = ApiConfig.from_env(hf_endpoint="")
    assert (
        get_jwt_public_keys(
            algorithm_name=algorithm_name_eddsa,
            additional_public_keys=api_config.hf_jwt_additional_public_keys,
        )
        == expected_keys
    )
    monkeypatch.undo()


@pytest.mark.parametrize(
    "remote_payload,keys_payload,expected_keys,expectation",
    [
        ([], [], None, pytest.raises(JWTKeysError)),
        ([another_algorithm_public_key_json_payload], [], None, pytest.raises(JWTKeysError)),
        (None, [eddsa_public_key_pem_with_bad_linebreaks], None, pytest.raises(JWTKeysError)),
        ([eddsa_public_key_json_payload], [], [eddsa_public_key_pem], does_not_raise()),
        (
            None,
            [public_key_pem_ok, other_public_key_pem, eddsa_public_key_pem],
            [public_key_pem_ok, other_public_key_pem, eddsa_public_key_pem],
            does_not_raise(),
        ),
        (
            [eddsa_public_key_json_payload],
            [public_key_pem_ok, other_public_key_pem, eddsa_public_key_pem],
            [eddsa_public_key_pem, public_key_pem_ok, other_public_key_pem, eddsa_public_key_pem],
            does_not_raise(),
        ),
        # key rotation: the Hub publishes two keys (new + old during transition). Both valid keys are loaded.
        (
            [eddsa_public_key_json_payload, {**eddsa_public_key_json_payload, "kid": "rotated-key"}],
            [],
            [eddsa_public_key_pem, eddsa_public_key_pem],
            does_not_raise(),
        ),
    ],
)
def test_get_jwt_public_keys(
    remote_payload: Any, keys_payload: list[str], expected_keys: list[str], expectation: Any
) -> None:
    def fake_fetch(
        url: str,
        hf_timeout_seconds: Optional[float] = None,
    ) -> Any:
        return remote_payload

    with patch("libapi.jwt_token.fetch_jwt_public_key_json", wraps=fake_fetch):
        with expectation:
            keys = get_jwt_public_keys(
                algorithm_name=algorithm_name_eddsa,
                public_key_url=None if remote_payload is None else "mock",
                additional_public_keys=keys_payload,
            )
            if expected_keys:
                assert keys == expected_keys


@pytest.mark.anyio
async def test_refresh_jwt_public_keys_regularly() -> None:
    keys = [public_key_pem_ok]
    results: list[Union[list[str], Exception]] = [[other_public_key_pem], RuntimeError("hub down")]

    with anyio.CancelScope() as scope:

        def fake_get_jwt_public_keys(**kwargs: Any) -> list[str]:
            if not results:
                anyio.from_thread.run_sync(scope.cancel)
                return keys
            result = results.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        with (
            patch("libapi.jwt_token.JWT_PUBLIC_KEYS_REFRESH_INTERVAL_SECONDS", 0),
            patch("libapi.jwt_token.get_jwt_public_keys", wraps=fake_get_jwt_public_keys),
        ):
            await refresh_jwt_public_keys_regularly(keys, algorithm_name=algorithm_name_eddsa)
    assert keys == [other_public_key_pem]


token_for_severo_glue = (
    "eyJhbGciOiJFZERTQSJ9.eyJyZWFkIjp0cnVlLCJwZXJtaXNzaW9ucyI6eyJyZXBvLmNvbnRlbnQucmVhZCI6dHJ1ZX0sIm9uQm"
    "VoYWxmT2YiOnsia2luZCI6InVzZXIiLCJfaWQiOiI2MGE3NmIxNzRlMjQzNjE3OTFmZTgyMmQiLCJ1c2VyIjoic2V2ZXJvIn0sI"
    "mlhdCI6MTcxMTEwNTc4Nywic3ViIjoiL2RhdGFzZXRzL3NldmVyby9nbHVlIiwiZXhwIjoxNzExMTA5Mzg3LCJpc3MiOiJodHRw"
    "czovL2h1Z2dpbmdmYWNlLmNvIn0.S30KD2nEmu7WhKjpd7qfyUS6-WOMeUpPQBsPgx5Nvw9aMr_8PYUxsmWi4tv1tkppg6iYcEs"
    "7NQ6HiFeXGmRDDQ"
)
dataset_severo_glue = "severo/glue"


def test_is_jwt_valid_with_ec() -> None:
    validate_jwt(
        dataset=dataset_severo_glue,
        token=token_for_severo_glue,
        public_keys=[eddsa_public_key_pem],
        algorithm=algorithm_name_eddsa,
        issuers=["https://huggingface.co"],
        verify_exp=False,
        # This is a test token generated on 2024/03/22, so we don't want to verify the exp.
    )


dataset_ok = "dataset"
wrong_dataset = "wrong_dataset"
exp_ok = datetime.datetime.now().timestamp() + 1000
wrong_exp_1 = datetime.datetime.now().timestamp() - 1000
wrong_exp_2 = 1
sub_ok_1 = f"datasets/{dataset_ok}"
sub_ok_2 = f"/datasets/{dataset_ok}"
sub_wrong_1 = dataset_ok
sub_wrong_2 = f"dataset/{dataset_ok}"
sub_wrong_3 = f"models/{dataset_ok}"
sub_wrong_4 = f"datasets/{wrong_dataset}"
sub_wrong_5 = f"/{dataset_ok}"
sub_wrong_6 = f"/dataset/{dataset_ok}"
sub_wrong_7 = f"/models/{dataset_ok}"
sub_wrong_8 = f"/datasets/{wrong_dataset}"
read_ok = True
read_wrong_1 = False
read_wrong_2 = "True"
payload_ok = {"sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}
algorithm_ok = algorithm_name_eddsa
algorithm_wrong = algorithm_name_rs256
iss_ok = "https://huggingface.co"
iss_other = "https://other.example.com"
issuers_ok = [iss_ok]


def encode_jwt(payload: dict[str, Any], with_iss: bool = True) -> str:
    if with_iss:
        payload = {"iss": iss_ok, **payload}
    return jwt.encode(payload, private_key_pem_ok, algorithm=algorithm_ok)


def assert_jwt(
    token: str,
    expectation: Any,
    public_keys: Optional[list[str]] = None,
    algorithm: str = algorithm_ok,
    issuers: Optional[list[str]] = None,
) -> None:
    if public_keys is None:
        public_keys = [public_key_pem_ok]
    if issuers is None:
        issuers = issuers_ok
    with expectation:
        validate_jwt(dataset=dataset_ok, token=token, public_keys=public_keys, algorithm=algorithm, issuers=issuers)


@pytest.mark.parametrize(
    "public_keys,expectation",
    [
        ([other_public_key_pem], pytest.raises(JWTInvalidSignature)),
        ([public_key_pem_ok], does_not_raise()),
        ([public_key_pem_ok, other_public_key_pem], does_not_raise()),
        ([other_public_key_pem, public_key_pem_ok], does_not_raise()),
    ],
)
def test_validate_jwt_public_keys(public_keys: list[str], expectation: Any) -> None:
    assert_jwt(encode_jwt(payload_ok), expectation, public_keys=public_keys)


def encode_jwt_with_kid(payload: dict[str, Any], kid: str) -> str:
    return jwt.encode({"iss": iss_ok, **payload}, private_key_pem_ok, algorithm=algorithm_ok, headers={"kid": kid})


@pytest.mark.parametrize(
    "public_keys,kid,expectation",
    [
        # token with a kid header, verified against keys without kid info -> still works (kid is ignored)
        ([public_key_pem_ok], "key-1", does_not_raise()),
        # token with a kid header, signed by the second key -> works (all keys are tried)
        ([other_public_key_pem, public_key_pem_ok], "key-1", does_not_raise()),
        # token with a kid header, no matching key -> fails
        ([other_public_key_pem], "key-1", pytest.raises(JWTInvalidSignature)),
    ],
)
def test_validate_jwt_with_kid_header(public_keys: list[str], kid: str, expectation: Any) -> None:
    assert_jwt(encode_jwt_with_kid(payload_ok, kid), expectation, public_keys=public_keys)


@pytest.mark.parametrize(
    "algorithm,expectation",
    [
        (algorithm_wrong, pytest.raises(JWTInvalidKeyOrAlgorithm)),
        (algorithm_ok, does_not_raise()),
    ],
)
def test_validate_jwt_algorithm(algorithm: str, expectation: Any) -> None:
    assert_jwt(encode_jwt(payload_ok), expectation, algorithm=algorithm)


@pytest.mark.parametrize(
    "payload,expectation",
    [
        ({}, pytest.raises(JWTMissingRequiredClaim)),
        ({"sub": sub_ok_1}, pytest.raises(JWTMissingRequiredClaim)),
        ({"permissions": {"repo.content.read": read_ok}}, pytest.raises(JWTMissingRequiredClaim)),
        ({"exp": exp_ok}, pytest.raises(JWTMissingRequiredClaim)),
        ({"permissions": {"repo.content.read": read_ok}, "exp": exp_ok}, pytest.raises(JWTMissingRequiredClaim)),
        ({"sub": sub_ok_1, "exp": exp_ok}, pytest.raises(JWTMissingRequiredClaim)),
        (
            {"sub": sub_ok_1, "NOT-permissions": {"repo.content.read": read_ok}, "exp": exp_ok},
            pytest.raises(JWTMissingRequiredClaim),
        ),
        (
            {"sub": sub_ok_1, "permissions": "NOT-PERMISSIONS-DICT", "exp": exp_ok},
            pytest.raises(JWTMissingRequiredClaim),
        ),
        ({"sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}}, pytest.raises(JWTMissingRequiredClaim)),
        ({"sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}, does_not_raise()),
    ],
)
def test_validate_jwt_content_format(payload: dict[str, str], expectation: Any) -> None:
    assert_jwt(encode_jwt(payload), expectation)


@pytest.mark.parametrize(
    "read,expectation",
    [
        (read_wrong_1, pytest.raises(JWTInvalidClaimRead)),
        (read_wrong_2, pytest.raises(JWTInvalidClaimRead)),
        (read_ok, does_not_raise()),
    ],
)
def test_validate_jwt_read(read: str, expectation: Any) -> None:
    assert_jwt(encode_jwt({"sub": sub_ok_1, "permissions": {"repo.content.read": read}, "exp": exp_ok}), expectation)


@pytest.mark.parametrize(
    "permissions,expectation",
    [
        ({}, pytest.raises(JWTInvalidClaimRead)),
        ({"NOT-repo.content.read": True}, pytest.raises(JWTInvalidClaimRead)),
        ({"repo.content.read": False}, pytest.raises(JWTInvalidClaimRead)),
        (
            {"repo.read": False, "repo.write": False, "repo.content.write": False, "repo.content.read": False},
            pytest.raises(JWTInvalidClaimRead),
        ),
        ({"repo.read": True}, does_not_raise()),
        ({"repo.write": True}, does_not_raise()),
        ({"repo.content.read": True}, does_not_raise()),
        ({"repo.content.write": True}, does_not_raise()),
        (
            {"repo.read": True, "repo.write": False, "repo.content.write": False, "repo.content.read": False},
            does_not_raise(),
        ),
        (
            {"repo.read": False, "repo.write": True, "repo.content.write": False, "repo.content.read": False},
            does_not_raise(),
        ),
        (
            {"repo.read": False, "repo.write": False, "repo.content.write": True, "repo.content.read": False},
            does_not_raise(),
        ),
        (
            {"repo.read": False, "repo.write": False, "repo.content.write": False, "repo.content.read": True},
            does_not_raise(),
        ),
        (
            {"repo.read": True, "repo.write": True, "repo.content.write": True, "repo.content.read": True},
            does_not_raise(),
        ),
        (
            {"repo.write": True, "repo.content.read": False},  # a False permission does not block the True ones
            does_not_raise(),
        ),
    ],
)
def test_validate_jwt_permissions(permissions: dict[str, bool], expectation: Any) -> None:
    assert_jwt(encode_jwt({"sub": sub_ok_1, "permissions": permissions, "exp": exp_ok}), expectation)


@pytest.mark.parametrize(
    "sub,expectation",
    [
        (sub_wrong_1, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_2, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_3, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_4, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_5, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_6, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_7, pytest.raises(JWTInvalidClaimSub)),
        (sub_wrong_8, pytest.raises(JWTInvalidClaimSub)),
        (sub_ok_1, does_not_raise()),
        (sub_ok_2, does_not_raise()),
    ],
)
def test_validate_jwt_subject(sub: str, expectation: Any) -> None:
    assert_jwt(encode_jwt({"sub": sub, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}), expectation)


@pytest.mark.parametrize(
    "expiration,expectation",
    [
        (wrong_exp_1, pytest.raises(JWTExpiredSignature)),
        (wrong_exp_2, pytest.raises(JWTExpiredSignature)),
        (exp_ok, does_not_raise()),
    ],
)
def test_validate_jwt_expiration(expiration: str, expectation: Any) -> None:
    assert_jwt(
        encode_jwt({"sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": expiration}),
        expectation,
    )


@pytest.mark.parametrize(
    "iss,issuers,expectation",
    [
        (iss_other, [iss_ok], pytest.raises(JWTInvalidClaimIss)),
        ("https://huggingface.co.example.com", [iss_ok], pytest.raises(JWTInvalidClaimIss)),
        ("", [iss_ok], pytest.raises(JWTInvalidClaimIss)),
        (iss_ok, [iss_ok], does_not_raise()),
        (iss_other, [iss_other], does_not_raise()),
        (iss_other, [iss_ok, iss_other], does_not_raise()),
        # no issuer configured: every JWT is rejected
        (iss_ok, [], pytest.raises(JWTInvalidClaimIss)),
    ],
)
def test_validate_jwt_issuer(iss: str, issuers: list[str], expectation: Any) -> None:
    assert_jwt(
        encode_jwt({"iss": iss, "sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}),
        expectation,
        issuers=issuers,
    )


def test_validate_jwt_missing_issuer() -> None:
    assert_jwt(
        encode_jwt({"sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}, with_iss=False),
        pytest.raises(JWTMissingRequiredClaim),
    )


def test_validate_jwt_issuer_with_several_keys() -> None:
    # the issuer is checked whatever the key that verifies the signature
    assert_jwt(
        encode_jwt({"iss": iss_other, "sub": sub_ok_1, "permissions": {"repo.content.read": read_ok}, "exp": exp_ok}),
        pytest.raises(JWTInvalidClaimIss),
        public_keys=[other_public_key_pem, public_key_pem_ok],
    )
