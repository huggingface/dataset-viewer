# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import hmac
import json
import logging
from typing import Any, Literal, Optional, TypedDict

from jsonschema import ValidationError, validate
from libapi.utils import Endpoint, get_response
from libcommon.dtos import Priority
from libcommon.exceptions import CustomError
from libcommon.operations import delete_dataset, get_current_revision, smart_update_dataset, update_dataset
from libcommon.prometheus import StepProfiler
from libcommon.storage_client import StorageClient
from starlette.requests import Request
from starlette.responses import Response

from webhook.signature import (
    ParsedSignatureHeaders,
    WebhookSignatureError,
    WebhookSignatureUnavailableError,
    WebhookSignatureVerifier,
    has_signature_header,
)

MAX_WEBHOOK_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB


class _PayloadTooLargeError(Exception):
    pass


async def _read_body_with_limit(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError:
            declared_length = -1
        if declared_length > max_bytes:
            raise _PayloadTooLargeError()

    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > max_bytes:
            raise _PayloadTooLargeError()
        chunks.extend(chunk)
    return bytes(chunks)


schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "event": {"type": "string", "enum": ["add", "remove", "update", "move"]},
        "movedTo": {"type": "string"},
        "repo": {
            "type": "object",
            "properties": {
                "headSha": {"type": "string"},
                "name": {"type": "string"},
                "type": {"type": "string", "enum": ["dataset", "model", "space"]},
            },
            "required": ["type", "name"],
        },
        "scope": {
            "type": "string",
        },
    },
    "required": ["event", "repo", "scope"],
}


class _MoonWebhookV2PayloadRepo(TypedDict):
    type: Literal["model", "dataset", "space"]
    name: str
    private: bool


class MoonWebhookV2PayloadRepo(_MoonWebhookV2PayloadRepo, total=False):
    headSha: Optional[str]


class UpdatedRefDict(TypedDict):
    ref: str
    oldSha: Optional[str]
    newSha: Optional[str]


class MoonWebhookV2Payload(TypedDict):
    """
    Payload from a moon-landing webhook call, v2.
    """

    event: Literal["add", "remove", "update", "move"]
    movedTo: Optional[str]
    repo: MoonWebhookV2PayloadRepo
    scope: str
    updatedRefs: Optional[list[UpdatedRefDict]]
    updatedConfig: Optional[dict[str, str]]


def parse_payload(json: Any) -> MoonWebhookV2Payload:
    validate(instance=json, schema=schema)
    return json  # type: ignore
    # ^ validate() ensures the content is correct, but does not give the type


def process_payload(
    payload: MoonWebhookV2Payload,
    blocked_datasets: list[str],
    hf_endpoint: str,
    hf_token: Optional[str] = None,
    hf_timeout_seconds: Optional[float] = None,
    storage_clients: Optional[list[StorageClient]] = None,
    committer_hf_token: Optional[str] = None,
) -> None:
    if payload["repo"]["type"] != "dataset" or payload["scope"] not in ("repo", "repo.content", "repo.config"):
        # ^ it filters out the webhook calls for non-dataset repos and discussions in dataset repos
        return None
    dataset = payload["repo"]["name"]
    if dataset is None:
        return None
    event = payload["event"]
    if event == "remove":
        delete_dataset(dataset=dataset, storage_clients=storage_clients)
    elif event in ["add", "update", "move"]:
        updated_refs = payload.get("updatedRefs") or []
        revision = payload["repo"].get("headSha")
        # the workers write the refs/convert/* branches: deleting and recomputing the dataset on these webhooks
        # deletes the branch while a worker commits to it, and concurrent deletions fail on the Hub
        only_convert_refs = (
            event == "update"
            and bool(updated_refs)
            and all((updated_ref.get("ref") or "").startswith("refs/convert/") for updated_ref in updated_refs)
        )
        if only_convert_refs:
            if revision is None or get_current_revision(dataset) == revision:
                logging.info(f"Webhook for {dataset} only updates refs/convert/* branches - skipping update.")
                return None
            logging.info(f"Webhook for {dataset} only updates refs/convert/* branches, but main moved - updating.")
        if (
            event == "update"
            and get_current_revision(dataset) == revision
            and not (payload.get("updatedConfig") or {}).get("private", False)
        ):
            # ^ it filters out the webhook calls when the refs/convert/parquet branch is updated
            # ^ it also filters switching from private to public if the headSha is in the cache (i.e. if the user is PRO/Enterprise)
            logging.warning(
                f"Webhook revision for {dataset} is the same as the current revision in the db - skipping update."
            )
            return None
        old_revision: Optional[str] = None
        for updated_ref in updated_refs:
            ref = updated_ref.get("ref")
            ref_new_sha = updated_ref.get("newSha")
            ref_old_sha = updated_ref.get("oldSha")
            if ref == "refs/heads/main" and isinstance(ref_new_sha, str) and isinstance(ref_old_sha, str):
                if revision != ref_new_sha:
                    logging.warning(
                        f"Unexpected headSha {revision} is different from newSha {ref_new_sha}. Processing webhook payload anyway."
                    )
                revision = ref_new_sha
                old_revision = ref_old_sha
        new_dataset = (event == "move" and payload["movedTo"]) or dataset
        if event == "update" and revision and old_revision:
            try:
                smart_update_dataset(
                    dataset=new_dataset,
                    revision=revision,
                    old_revision=old_revision,
                    blocked_datasets=blocked_datasets,
                    hf_endpoint=hf_endpoint,
                    hf_token=hf_token,
                    hf_timeout_seconds=hf_timeout_seconds,
                    storage_clients=storage_clients,
                    committer_hf_token=committer_hf_token,
                )
                return None
            except Exception as err:
                logging.error(f"smart_update_dataset failed with {type(err).__name__}: {err}")
        if not only_convert_refs:
            # delete the old contents (cache + jobs + assets) to avoid mixed content. Keep the refs/convert/* branches:
            # the conversion replaces their files, and deleting them breaks the commit of a job that still runs.
            delete_dataset(dataset=dataset, storage_clients=storage_clients)
        update_dataset(
            dataset=new_dataset,
            priority=Priority.NORMAL,
            blocked_datasets=blocked_datasets,
            hf_endpoint=hf_endpoint,
            hf_token=hf_token,
            hf_timeout_seconds=hf_timeout_seconds,
            storage_clients=storage_clients,
            committer_hf_token=committer_hf_token,
        )
    return None


def create_webhook_endpoint(
    blocked_datasets: list[str],
    hf_endpoint: str,
    hf_token: Optional[str] = None,
    hf_timeout_seconds: Optional[float] = None,
    hf_webhook_secret: Optional[str] = None,
    storage_clients: Optional[list[StorageClient]] = None,
    committer_hf_token: Optional[str] = None,
    signature_verifier: Optional[WebhookSignatureVerifier] = None,
    max_body_bytes: int = MAX_WEBHOOK_BODY_BYTES,
) -> Endpoint:
    async def webhook_endpoint(request: Request) -> Response:
        with StepProfiler(method="webhook_endpoint", step="all"):
            parsed_signature: Optional[ParsedSignatureHeaders] = None
            with StepProfiler(method="webhook_endpoint", step="authenticate headers"):
                if signature_verifier is not None and has_signature_header(request.headers):
                    # When WEBHOOK_ENDPOINT_ID is configured, requests carrying Webhook-Signature
                    # must pass v3h verification and never downgrade to X-Webhook-Secret.
                    try:
                        parsed_signature = signature_verifier.parse_headers(request.headers)
                    except WebhookSignatureError as e:
                        logging.info(f"/webhook: invalid webhook signature headers: {e}")
                        return get_response({"status": "error", "error": "The sender is not trusted."}, 401)
                elif hf_webhook_secret:
                    secret = request.headers.get("x-webhook-secret")
                    if secret is None or not hmac.compare_digest(
                        secret.encode("utf-8"), hf_webhook_secret.encode("utf-8")
                    ):
                        logging.info("/webhook: the sender is not trusted.")
                        return get_response(
                            {"status": "error", "error": "The sender is not trusted. Retry with a valid secret."}, 400
                        )
                else:
                    logging.info("/webhook: the sender is not trusted (no webhook authentication configured).")
                    return get_response({"status": "error", "error": "The sender is not trusted."}, 400)

            with StepProfiler(method="webhook_endpoint", step="read body"):
                try:
                    body = await _read_body_with_limit(request, max_bytes=max_body_bytes)
                except _PayloadTooLargeError:
                    logging.info(f"/webhook: request body exceeds {max_body_bytes} bytes.")
                    return get_response({"status": "error", "error": "Request body too large"}, 413)

            if signature_verifier is not None and parsed_signature is not None:
                with StepProfiler(method="webhook_endpoint", step="verify signature"):
                    try:
                        await signature_verifier.verify_body(parsed_signature, body, record_replay=False)
                    except WebhookSignatureUnavailableError as e:
                        logging.warning(f"/webhook: webhook signature verification unavailable: {e}")
                        return get_response(
                            {
                                "status": "error",
                                "error": "Webhook signature verification is temporarily unavailable.",
                            },
                            503,
                        )
                    except WebhookSignatureError as e:
                        logging.info(f"/webhook: invalid webhook signature: {e}")
                        return get_response({"status": "error", "error": "The sender is not trusted."}, 401)

            with StepProfiler(method="webhook_endpoint", step="get JSON"):
                try:
                    json_body = json.loads(body)
                except Exception:
                    content = {"status": "error", "error": "the body could not be parsed as a JSON"}
                    logging.info("/webhook: the body could not be parsed as a JSON.")
                    return get_response(content, 400)
            logging.info(f"/webhook: {json_body}")
            with StepProfiler(method="webhook_endpoint", step="parse payload and headers"):
                try:
                    payload = parse_payload(json_body)
                except ValidationError as e:
                    content = {"status": "error", "error": "the JSON payload is invalid"}
                    logging.info(f"/webhook: the JSON body is invalid. JSON: {json_body}. Error: {e}")
                    return get_response(content, 400)
                except Exception as e:
                    logging.exception("Unexpected error", exc_info=e)
                    content = {"status": "error", "error": "unexpected error"}
                    logging.warning(f"/webhook: unexpected error while parsing the JSON body is invalid. Error: {e}")
                    return get_response(content, 500)

            with StepProfiler(method="webhook_endpoint", step="process payload"):
                try:
                    process_payload(
                        payload=payload,
                        blocked_datasets=blocked_datasets,
                        hf_endpoint=hf_endpoint,
                        hf_token=hf_token,
                        hf_timeout_seconds=hf_timeout_seconds,
                        storage_clients=storage_clients,
                        committer_hf_token=committer_hf_token,
                    )
                except CustomError as e:
                    content = {"status": "error", "error": "the dataset is not supported"}
                    dataset = payload["repo"]["name"]
                    logging.debug(f"/webhook: the dataset {dataset} is not supported. JSON: {json_body}. Error: {e}")
                    return get_response(content, 400)
                if signature_verifier is not None and parsed_signature is not None:
                    signature_verifier.record_delivery(parsed_signature)
                content = {"status": "ok"}
                return get_response(content, 200)

    return webhook_endpoint
