---
title: Dataset viewer admin UI
emoji: 📊
colorFrom: gray
colorTo: purple
sdk: gradio
sdk_version: 4.19.2
python_version: 3.14.5
app_file: app.py
pinned: false
hf_oauth: true
# only members of this organization can sign in
hf_oauth_authorized_org: datasets-maintainers
---

## Datasets-server Admin UI

Deployed at (internal) https://huggingface.co/spaces/datasets-maintainers/dataset-viewer-admin-ui

### Authentication

- On the Space: users sign in with their Hugging Face account ("Sign-in with HF", see
  https://huggingface.co/docs/hub/spaces-oauth). Sign-in is restricted to the members of the organization set in
  `hf_oauth_authorized_org` in the metadata above.
- The admin API only accepts fine-grained tokens with write access to the organization, not the OAuth tokens, so the
  `HF_TOKEN` secret must still be set in the Space. It is used server-side to call the admin API, and is never sent to
  the browser.
- Locally: OAuth is not available, the token is entered in the UI instead (or set with `HF_TOKEN`).

### Setup:

```
poetry install
```

### Run:

To connect to the PROD endpoint:

```
poetry run python app.py
```

To connect to your local DEV endpoint:

```
DEV=1 HF_TOKEN=hf_... poetry run python app.py
```
or to enable auto reloading:
```
DEV=1 HF_TOKEN=hf_... poetry run gradio app.py
```
