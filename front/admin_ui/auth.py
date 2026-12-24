"""Authentication helpers for the admin UI.

The helpers are kept free of Gradio and Hugging Face Hub imports, so that they can be unit tested without the full
admin UI environment.
"""

from collections.abc import Callable
from typing import NamedTuple, Optional


class AuthResult(NamedTuple):
    """The result of the authentication of a user."""

    authorized: bool
    """Whether the user can use the admin UI."""
    api_token: Optional[str]
    """The token to use to call the admin API."""
    user_name: Optional[str]
    """The name of the user, if known."""
    error: Optional[str]
    """An error message to display, if any."""


def is_authorized(user: dict, organization: Optional[str]) -> bool:
    """Check if the user is a member of the organization.

    Args:
        user (`dict`): the response of the whoami endpoint for the user's token
        organization (`str`, *optional*): the organization the user must be a member of. If None, the user is always
          authorized.

    Returns:
        `bool`: whether the user is a member of the organization
    """
    if organization is None:
        return True
    return organization in {org["name"] for org in user.get("orgs", [])}


def authenticate_with_token(
    token: Optional[str],
    organization: Optional[str],
    whoami: Callable[[str], dict],
) -> AuthResult:
    """Authenticate a user from a token entered in the admin UI (local development).

    Args:
        token (`str`, *optional*): the token entered by the user
        organization (`str`, *optional*): the organization the user must be a member of
        whoami (`Callable[[str], dict]`): the function that returns the whoami response for a token

    Returns:
        `AuthResult`: the authentication result
    """
    if not token:
        return AuthResult(authorized=False, api_token=None, user_name=None, error=None)
    try:
        user = whoami(token)
    except Exception as err:
        return AuthResult(authorized=False, api_token=None, user_name=None, error=f"❌ Error ({err})")
    if not is_authorized(user, organization):
        return AuthResult(
            authorized=False,
            api_token=None,
            user_name=user.get("name"),
            error=f"❌ Unauthorized (user '{user.get('name')}' is not a member of '{organization}')",
        )
    return AuthResult(authorized=True, api_token=token, user_name=user.get("name"), error=None)


def authenticate_with_oauth(user_name: Optional[str], hf_token: Optional[str]) -> AuthResult:
    """Authenticate a user signed in with Hugging Face OAuth (on a Space).

    The organization restriction is enforced by the Space OAuth configuration (`hf_oauth_authorized_org` in the
    Space metadata). The OAuth token cannot be used to call the admin API: the admin API only accepts fine-grained
    tokens with write access to the organization, so the token stored in the Space secrets is used instead.

    Args:
        user_name (`str`, *optional*): the name of the signed-in user, None if not signed in
        hf_token (`str`, *optional*): the token stored in the Space secrets, used to call the admin API

    Returns:
        `AuthResult`: the authentication result
    """
    if user_name is None:
        return AuthResult(authorized=False, api_token=None, user_name=None, error=None)
    if hf_token is None:
        return AuthResult(
            authorized=False,
            api_token=None,
            user_name=user_name,
            error="❌ HF_TOKEN is not configured in the Space secrets",
        )
    return AuthResult(authorized=True, api_token=hf_token, user_name=user_name, error=None)
