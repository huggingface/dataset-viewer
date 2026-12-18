import pytest
from auth import AuthResult, authenticate_with_oauth, authenticate_with_token, is_authorized


@pytest.mark.parametrize(
    "user, organization, expected",
    [
        ({"orgs": [{"name": "org1"}, {"name": "org2"}]}, "org1", True),
        ({"orgs": [{"name": "org1"}]}, "org2", False),
        ({"orgs": []}, "org1", False),
        ({"name": "user"}, "org1", False),
        ({"orgs": [{"name": "org1"}]}, None, True),
    ],
)
def test_is_authorized(user: dict, organization: str | None, expected: bool) -> None:
    assert is_authorized(user=user, organization=organization) is expected


def whoami_org_member(token: str) -> dict:
    assert token == "hf_user_token"
    return {"name": "User Name", "orgs": [{"name": "org1"}]}


def whoami_other_org(_token: str) -> dict:
    return {"name": "User Name", "orgs": [{"name": "org2"}]}


def whoami_error(_token: str) -> dict:
    raise RuntimeError("401 Client Error")


def test_authenticate_with_token_no_token() -> None:
    assert authenticate_with_token(token=None, organization="org1", whoami=whoami_org_member) == AuthResult(
        authorized=False, api_token=None, user_name=None, error=None
    )


def test_authenticate_with_token_authorized() -> None:
    assert authenticate_with_token(token="hf_user_token", organization="org1", whoami=whoami_org_member) == AuthResult(
        authorized=True, api_token="hf_user_token", user_name="User Name", error=None
    )


def test_authenticate_with_token_no_organization() -> None:
    assert authenticate_with_token(token="hf_user_token", organization=None, whoami=whoami_other_org) == AuthResult(
        authorized=True, api_token="hf_user_token", user_name="User Name", error=None
    )


def test_authenticate_with_token_wrong_organization() -> None:
    result = authenticate_with_token(token="hf_user_token", organization="org1", whoami=whoami_other_org)
    assert result.authorized is False
    assert result.api_token is None
    assert result.user_name == "User Name"
    assert result.error == "❌ Unauthorized (user 'User Name' is not a member of 'org1')"


def test_authenticate_with_token_whoami_error() -> None:
    result = authenticate_with_token(token="hf_user_token", organization="org1", whoami=whoami_error)
    assert result.authorized is False
    assert result.api_token is None
    assert result.user_name is None
    assert result.error == "❌ Error (401 Client Error)"


def test_authenticate_with_oauth_not_signed_in() -> None:
    assert authenticate_with_oauth(user_name=None, hf_token="hf_space_token") == AuthResult(
        authorized=False, api_token=None, user_name=None, error=None
    )


def test_authenticate_with_oauth_signed_in() -> None:
    assert authenticate_with_oauth(user_name="User Name", hf_token="hf_space_token") == AuthResult(
        authorized=True, api_token="hf_space_token", user_name="User Name", error=None
    )


def test_authenticate_with_oauth_missing_hf_token() -> None:
    result = authenticate_with_oauth(user_name="User Name", hf_token=None)
    assert result.authorized is False
    assert result.api_token is None
    assert result.user_name == "User Name"
    assert result.error == "❌ HF_TOKEN is not configured in the Space secrets"
