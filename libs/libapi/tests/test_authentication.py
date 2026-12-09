# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import datetime
import ssl
import time
from collections.abc import Iterator, Mapping
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from typing import Any, Optional

import anyio
import jwt
import pytest
import werkzeug.wrappers
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from pytest_httpserver import HTTPServer
from starlette.datastructures import Headers
from starlette.requests import Request
from werkzeug.wrappers import Request as WerkzeugRequest
from werkzeug.wrappers import Response as WerkzeugResponse

from libapi.authentication import auth_check, get_auth_kind
from libapi.exceptions import (
    AuthCheckHubRequestError,
    ExternalAuthenticatedError,
    ExternalUnauthenticatedError,
    JWTInvalidClaimIss,
    RenamedDatasetError,
)

private_key = """-----BEGIN RSA PRIVATE KEY-----
MIIBOQIBAAJAZTmplhS/Jd73ycVut7TglMObheQqXM7RZYlwazLU4wpfIVIwOh9I
sCZGSgLyFq42KWIikKLEs/yqx3pRGfq+rwIDAQABAkAMyF9WCICq86Eu5bO5lynV
H26AVfPTjHp87AI6R00C7p9n8hO/DhHaHpc3InOSsXsw9d2hmz37jwwBFiwMHMMh
AiEAtbttHlIO+yO29oXw4P6+yO11lMy1UpT1sPVTnR9TXbUCIQCOl7Zuyy2ZY9ZW
pDhW91x/14uXjnLXPypgY9bcfggJUwIhAJQG1LzrzjQWRUPMmgZKuhBkC3BmxhM8
LlwzmCXVjEw5AiA7JnAFEb9+q82T71d3q/DxD0bWvb6hz5ASoBfXK2jGBQIgbaQp
h4Tk6UJuj1xgKNs75Pk3pG2tj8AQiuBk3l62vRU=
-----END RSA PRIVATE KEY-----"""
public_key = """-----BEGIN PUBLIC KEY-----
MFswDQYJKoZIhvcNAQEBBQADSgAwRwJAZTmplhS/Jd73ycVut7TglMObheQqXM7R
ZYlwazLU4wpfIVIwOh9IsCZGSgLyFq42KWIikKLEs/yqx3pRGfq+rwIDAQAB
-----END PUBLIC KEY-----"""
exp_ok = datetime.datetime.now().timestamp() + 1000
read_ok = True
algorithm_rs256 = "RS256"

dataset_public = "dataset_public"
dataset_protected_with_access = "dataset_protected_with_access"
dataset_protected_without_access = "dataset_protected_without_access"
dataset_inexistent = "dataset_inexistent"
dataset_throttled = "dataset_throttled"
dataset_public_renamed = "dataset_public_renamed"

cookie_is_not_supported_anymore = "cookie is not supported anymore"
api_token_ok = "api token ok"
api_token_wrong = "api token wrong"


pytestmark = pytest.mark.anyio


def auth_callback(request: WerkzeugRequest) -> WerkzeugResponse:
    """Simulates the https://huggingface.co/api/datasets/%s/auth-check Hub API endpoint.

    It returns:
    - 200: if the user can access the dataset
    - 401: if the user is not authenticated
    - 403: if the user is authenticated but can't access the dataset
    - 404: if the user is authenticated but the dataset doesn't exist
    - 429: if the user is authenticated but the request is throttled

    Args:
        request (`WerkzeugRequest`): the request sent to the endpoint

    Returns:
        `WerkzeugResponse`: the response sent by the endpoint
    """
    dataset = request.path.split("/")[-2]
    if dataset == dataset_public:
        # a public dataset always has read access
        return WerkzeugResponse(status=200)
    if dataset == dataset_public_renamed:
        # the dataset has been renamed and /auth-check redirects to the new dataset
        return WerkzeugResponse(status=307)
    if request.headers.get("authorization") != f"Bearer {api_token_ok}":
        # the user is not authenticated
        return WerkzeugResponse(status=401)
    if dataset == dataset_protected_with_access:
        # the user is authenticated and has access to the dataset
        return WerkzeugResponse(status=200)
    if dataset == dataset_protected_without_access:
        # the user is authenticated but doesn't have access to the dataset
        return WerkzeugResponse(status=403)
    if dataset == dataset_inexistent:
        # the user is authenticated but the dataset doesn't exist
        return WerkzeugResponse(status=404)
    if dataset == dataset_throttled:
        # the user is authenticated but the request is throttled (too many requests)
        return WerkzeugResponse(status=429)
    raise RuntimeError(f"Unexpected dataset: {dataset}")


async def test_no_external_auth_check() -> None:
    assert await auth_check(dataset_public)


async def test_invalid_external_auth_check_url() -> None:
    with pytest.raises(ValueError):
        await auth_check(dataset_public, external_auth_url="https://doesnotexist/")


async def test_unreachable_external_auth_check_service() -> None:
    with pytest.raises(AuthCheckHubRequestError):
        await auth_check(dataset_public, external_auth_url="https://doesnotexist/%s")


@pytest.mark.parametrize(
    "status_code,expectation",
    [
        (200, does_not_raise()),
        (401, pytest.raises(ExternalUnauthenticatedError)),
        (403, pytest.raises(ExternalAuthenticatedError)),
        (404, pytest.raises(ExternalAuthenticatedError)),
        (429, pytest.raises(ValueError)),
    ],
)
async def test_external_auth_responses_without_request(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    status_code: int,
    expectation: Any,
) -> None:
    dataset = "dataset"
    external_auth_url = hf_endpoint + hf_auth_path
    httpserver.expect_request(hf_auth_path % dataset).respond_with_data(status=status_code)
    with expectation:
        await auth_check(dataset, external_auth_url=external_auth_url)


TIMEOUT_TIME = 0.2


def sleeping(_: werkzeug.wrappers.Request) -> werkzeug.wrappers.Response:
    time.sleep(TIMEOUT_TIME)
    return werkzeug.wrappers.Response(status=200)


@pytest.mark.parametrize(
    "hf_timeout_seconds,expectation",
    [
        (TIMEOUT_TIME * 2, does_not_raise()),
        (None, does_not_raise()),
        (TIMEOUT_TIME / 2, pytest.raises(AuthCheckHubRequestError)),
    ],
)
async def test_hf_timeout_seconds(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    hf_timeout_seconds: Optional[float],
    expectation: Any,
) -> None:
    dataset = "dataset"
    external_auth_url = hf_endpoint + hf_auth_path
    httpserver.expect_request(hf_auth_path % dataset).respond_with_handler(func=sleeping)
    with expectation:
        await auth_check(dataset, external_auth_url=external_auth_url, hf_timeout_seconds=hf_timeout_seconds)


def create_request(headers: Mapping[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "path": "/some-path",
            "headers": Headers(headers).raw,
            "http_version": "1.1",
            "method": "GET",
            "scheme": "https",
            "client": ("127.0.0.1", 8080),
            "server": ("some.server", 443),
        }
    )


def get_jwt(dataset: str) -> str:
    return jwt.encode(
        {
            "iss": "https://huggingface.co",
            "sub": f"/datasets/{dataset}",
            "permissions": {"repo.content.read": read_ok},
            "exp": exp_ok,
        },
        private_key,
        algorithm=algorithm_rs256,
    )


async def assert_auth_headers(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    dataset: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    external_auth_url = hf_endpoint + hf_auth_path
    httpserver.expect_request(hf_auth_path % dataset).respond_with_handler(auth_callback)
    with expectation:
        await auth_check(
            dataset,
            external_auth_url=external_auth_url,
            request=create_request(headers=headers),
            hf_jwt_public_keys=[public_key],
            hf_jwt_algorithm=algorithm_rs256,
            hf_jwt_issuers=["https://huggingface.co"],
        )


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, does_not_raise()),
        ({"Authorization": f"Bearer {api_token_wrong}"}, does_not_raise()),
        ({"Authorization": api_token_ok}, does_not_raise()),
        ({"Cookie": cookie_is_not_supported_anymore}, does_not_raise()),
        ({"Authorization": f"Bearer {api_token_ok}"}, does_not_raise()),
        ({"X-Api-Key": get_jwt(dataset_public)}, does_not_raise()),
        ({"Authorization": f"Bearer {get_jwt(dataset_public)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_public(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(httpserver, hf_endpoint, hf_auth_path, dataset_public, headers, expectation)


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_wrong}"}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": api_token_ok}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Cookie": cookie_is_not_supported_anymore}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_ok}"}, does_not_raise()),
        ({"X-Api-Key": get_jwt(dataset_protected_with_access)}, does_not_raise()),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_protected_with_access)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_protected_with_access(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(
        httpserver, hf_endpoint, hf_auth_path, dataset_protected_with_access, headers, expectation
    )


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_wrong}"}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": api_token_ok}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Cookie": cookie_is_not_supported_anymore}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_ok}"}, pytest.raises(ExternalAuthenticatedError)),
        ({"X-Api-Key": get_jwt(dataset_protected_without_access)}, does_not_raise()),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_protected_without_access)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_protected_without_access(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(
        httpserver, hf_endpoint, hf_auth_path, dataset_protected_without_access, headers, expectation
    )


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_wrong}"}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": api_token_ok}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Cookie": cookie_is_not_supported_anymore}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_ok}"}, pytest.raises(ExternalAuthenticatedError)),
        ({"X-Api-Key": get_jwt(dataset_inexistent)}, does_not_raise()),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_inexistent)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_inexistent(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(httpserver, hf_endpoint, hf_auth_path, dataset_inexistent, headers, expectation)


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_wrong}"}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": api_token_ok}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Cookie": cookie_is_not_supported_anymore}, pytest.raises(ExternalUnauthenticatedError)),
        ({"Authorization": f"Bearer {api_token_ok}"}, pytest.raises(ValueError)),
        ({"X-Api-Key": get_jwt(dataset_throttled)}, does_not_raise()),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_throttled)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_throttled(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(httpserver, hf_endpoint, hf_auth_path, dataset_throttled, headers, expectation)


@pytest.mark.parametrize(
    "headers,expectation",
    [
        ({}, pytest.raises(RenamedDatasetError)),
        ({"Authorization": f"Bearer {api_token_wrong}"}, pytest.raises(RenamedDatasetError)),
        ({"Authorization": api_token_ok}, pytest.raises(RenamedDatasetError)),
        ({"Cookie": cookie_is_not_supported_anymore}, pytest.raises(RenamedDatasetError)),
        ({"Authorization": f"Bearer {api_token_ok}"}, pytest.raises(RenamedDatasetError)),
        ({"X-Api-Key": get_jwt(dataset_public_renamed)}, does_not_raise()),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_public_renamed)}"}, does_not_raise()),
    ],
)
async def test_external_auth_service_dataset_public_renamed(
    httpserver: HTTPServer,
    hf_endpoint: str,
    hf_auth_path: str,
    headers: Mapping[str, str],
    expectation: Any,
) -> None:
    await assert_auth_headers(httpserver, hf_endpoint, hf_auth_path, dataset_public_renamed, headers, expectation)


@pytest.mark.parametrize(
    "headers,expected_auth_kind",
    [
        ({}, "none"),
        ({"Cookie": cookie_is_not_supported_anymore}, "none"),
        ({"Authorization": f"Bearer hf_{api_token_ok}"}, "hf_token"),
        ({"Authorization": f"Bearer api_{api_token_ok}"}, "hf_token"),
        ({"Authorization": f"Bearer api_org_{api_token_ok}"}, "hf_token"),
        ({"Authorization": f"Bearer jwt:{get_jwt(dataset_public)}"}, "jwt"),
        ({"X-Api-Key": get_jwt(dataset_public)}, "jwt"),
        ({"Authorization": f"Bearer {api_token_ok}"}, "other"),
        ({"Authorization": "Basic dXNlcjpwYXNz"}, "other"),
    ],
)
def test_get_auth_kind(headers: Mapping[str, str], expected_auth_kind: str) -> None:
    assert get_auth_kind(create_request(headers)) == expected_auth_kind


async def test_jwt_with_unknown_issuer() -> None:
    token = jwt.encode(
        {
            "iss": "https://other.example.com",
            "sub": f"/datasets/{dataset_protected_with_access}",
            "permissions": {"repo.content.read": read_ok},
            "exp": exp_ok,
        },
        private_key,
        algorithm=algorithm_rs256,
    )
    with pytest.raises(JWTInvalidClaimIss):
        await auth_check(
            dataset_protected_with_access,
            request=create_request(headers={"X-Api-Key": token}),
            hf_jwt_public_keys=[public_key],
            hf_jwt_algorithm=algorithm_rs256,
            hf_jwt_issuers=["https://huggingface.co"],
        )


@pytest.fixture
def https_server(tmp_path: Path) -> Iterator[tuple[HTTPServer, str]]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    certificate_path = tmp_path / "certificate.pem"
    key_path = tmp_path / "key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(certificate_path, key_path)
    server = HTTPServer(host="localhost", ssl_context=server_context)
    server.start()
    try:
        yield server, str(certificate_path)
    finally:
        server.clear()
        server.stop()


async def test_auth_check_does_not_wait_for_the_worker_threads(
    https_server: tuple[HTTPServer, str], hf_auth_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, certificate_path = https_server
    monkeypatch.setattr(
        "libapi.authentication.AUTH_CHECK_SSL_CONTEXT", ssl.create_default_context(cafile=certificate_path)
    )
    dataset = "dataset"
    server.expect_request(hf_auth_path % dataset).respond_with_data(status=200)
    limiter = anyio.to_thread.current_default_thread_limiter()
    borrowers = [object() for _ in range(int(limiter.total_tokens))]
    for borrower in borrowers:
        limiter.acquire_on_behalf_of_nowait(borrower)
    try:
        with anyio.fail_after(5):
            assert await auth_check(dataset, external_auth_url=server.url_for(hf_auth_path), hf_timeout_seconds=2)
    finally:
        for borrower in borrowers:
            limiter.release_on_behalf_of(borrower)
