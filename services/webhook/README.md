# Dataset viewer API - webhook endpoint

## Configuration

The service can be configured using environment variables. They are grouped by scope.

### API service

See [../../libs/libapi/README.md](../../libs/libapi/README.md) for more information about the API configuration.

### Common

See [../../libs/libcommon/README.md](../../libs/libcommon/README.md) for more information about the common configuration.

### Webhook

- `WEBHOOK_ENDPOINT_ID`: the configured Hub webhook `_id` bound into the signed content (`{endpoint_id}.{msg_id}.{timestamp}.{raw_body}`) when verifying Hub system webhook signatures using the experimental Standard Webhooks `v3h` (ML-DSA-65) extension (`standard-webhooks/standard-webhooks#415`). Public keys are fetched from `{COMMON_HF_ENDPOINT}/api/keys/webhooks` (pre-warmed non-fatally on startup and refreshed on TTL / key miss). Required to accept `/webhook` requests; when unset (default), all `/webhook` requests are rejected with `401`. Replay protection uses a bounded per-process `Webhook-Id` cache (best-effort per worker). Defaults to empty.

### Committer

- `COMMITTER_HF_TOKEN`: the HuggingFace token to commit the parquet/duckdb files to the Hub. The token must be an app token associated with a user that has the right to create/delete ref branches like `refs/converrt/parquet` and `refs/convert/duckdb`.

## Endpoints

See https://huggingface.co/docs/dataset-viewer

- /healthcheck: Ensure the app is running
- /metrics: Return a list of metrics in the Prometheus format
- /webhook: Add, update or remove a dataset
