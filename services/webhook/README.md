# Dataset viewer API - webhook endpoint

## Configuration

The service can be configured using environment variables. They are grouped by scope.

### API service

See [../../libs/libapi/README.md](../../libs/libapi/README.md) for more information about the API configuration.

### Common

See [../../libs/libcommon/README.md](../../libs/libcommon/README.md) for more information about the common configuration.

### Webhook

- `WEBHOOK_ENDPOINT_ID`: the configured Hub webhook `_id` bound into the signed content (`{endpoint_id}.{msg_id}.{timestamp}.{raw_body}`) when verifying Standard Webhooks `v3h` (ML-DSA-65) Hub system webhook signatures (public keys are fetched lazily from `{COMMON_HF_ENDPOINT}/api/keys/webhooks`). During rollout, unsigned requests fall back to `API_HF_WEBHOOK_SECRET` when configured; requests carrying a `Webhook-Signature` header always require valid `v3h` verification and never fall back to `X-Webhook-Secret`. Defaults to empty.

### Committer

- `COMMITTER_HF_TOKEN`: the HuggingFace token to commit the parquet/duckdb files to the Hub. The token must be an app token associated with a user that has the right to create/delete ref branches like `refs/converrt/parquet` and `refs/convert/duckdb`.

## Endpoints

See https://huggingface.co/docs/dataset-viewer

- /healthcheck: Ensure the app is running
- /metrics: Return a list of metrics in the Prometheus format
- /webhook: Add, update or remove a dataset
