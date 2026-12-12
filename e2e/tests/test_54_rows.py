# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 The HuggingFace Authors.

from .constants import CI_HUB_ENDPOINT
from .utils import get_default_config_split, poll, poll_until_ready_and_assert


def test_rows_endpoint(normal_user_public_dataset: str) -> None:
    # TODO: add dataset with various splits, or various configs
    dataset = normal_user_public_dataset
    config, split = get_default_config_split()
    offset = 1
    length = 10
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}",
        check_x_revision=True,
        dataset=dataset,
    )
    content = rows_response.json()
    assert "rows" in content, rows_response
    assert "features" in content, rows_response
    rows = content["rows"]
    features = content["features"]
    assert isinstance(rows, list), rows
    assert isinstance(features, list), features
    assert len(rows) == 3, rows
    # the split has four rows: the slice asked at offset=1 with length=10 stops at the last row, and it's complete
    assert content["num_rows_total"] == 4, content
    assert content["next_offset"] == 4, content
    assert content["slice_truncated"] is False, content
    assert rows[0] == {
        "row_idx": 1,
        "row": {
            "col_1": "Vader turns round and round in circles as his ship spins into space.",
            "col_2": 1,
            "col_3": 1.0,
            "col_4": "B",
            "col_5": False,
        },
        "truncated_cells": [],
    }, rows[0]
    assert features == [
        {"feature_idx": 0, "name": "col_1", "type": {"dtype": "string", "_type": "Value"}},
        {"feature_idx": 1, "name": "col_2", "type": {"dtype": "int64", "_type": "Value"}},
        {"feature_idx": 2, "name": "col_3", "type": {"dtype": "float64", "_type": "Value"}},
        {"feature_idx": 3, "name": "col_4", "type": {"dtype": "string", "_type": "Value"}},
        {"feature_idx": 4, "name": "col_5", "type": {"dtype": "bool", "_type": "Value"}},
    ], features


def test_rows_images_endpoint(normal_user_images_public_dataset: str) -> None:
    dataset = normal_user_images_public_dataset
    config, split = get_default_config_split()
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/rows?dataset={dataset}&config={config}&split={split}",
        dataset=dataset,
        should_retry_x_error_codes=["ResponseNotFound"],
        # ^ I had 404 errors without it. It should return something else at one point.
    )
    content = rows_response.json()
    # ensure the URL is the HF one (no need to use s3)
    url = content["rows"][0]["row"]["image"]["src"]
    assert isinstance(url, str)
    assert url.startswith(CI_HUB_ENDPOINT)
    # ensure the URL is valid
    response = poll(url, url="")
    assert response.status_code == 200, response


def test_rows_images_from_parquet_endpoint(normal_user_images_public_parquet_dataset: str) -> None:
    dataset = normal_user_images_public_parquet_dataset
    config, split = get_default_config_split()
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/rows?dataset={dataset}&config={config}&split={split}",
        dataset=dataset,
        should_retry_x_error_codes=["ResponseNotFound"],
        # ^ I had 404 errors without it. It should return something else at one point.
    )
    content = rows_response.json()
    # ensure the URL is signed
    url = content["rows"][0]["row"]["image"]["src"]
    assert "image.jpg?Expires=" in url, url
    assert "&Signature=" in url, url
    assert "&Key-Pair-Id=" in url, url
    # ensure the URL is valid
    response = poll(url, url="")
    assert response.status_code == 200, response


def test_rows_audios_endpoint(normal_user_audios_public_dataset: str) -> None:
    dataset = normal_user_audios_public_dataset
    config, split = get_default_config_split()
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/rows?dataset={dataset}&config={config}&split={split}",
        dataset=dataset,
        should_retry_x_error_codes=["ResponseNotFound"],
        # ^ I had 404 errors without it. It should return something else at one point.
    )
    content = rows_response.json()
    # ensure the URL is the HF one (no need to use s3)
    url = content["rows"][0]["row"]["audio"][0]["src"]
    assert isinstance(url, str)
    assert url.startswith(CI_HUB_ENDPOINT)
    # ensure the URL is valid
    response = poll(url, url="")
    assert response.status_code == 200, response


def test_rows_pdfs_endpoint(normal_user_pdfs_public_dataset: str) -> None:
    dataset = normal_user_pdfs_public_dataset
    config, split = get_default_config_split()
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/rows?dataset={dataset}&config={config}&split={split}",
        dataset=dataset,
        should_retry_x_error_codes=["ResponseNotFound"],
        # ^ I had 404 errors without it. It should return something else at one point.
    )
    content = rows_response.json()

    # ensure the PDF URL is signed
    url = content["rows"][0]["row"]["pdf"]["src"]
    assert "document.pdf?Expires=" in url, url
    assert "&Signature=" in url, url
    assert "&Key-Pair-Id=" in url, url
    # ensure the PDF URL is valid
    response = poll(url, url="")
    assert response.status_code == 200, response

    # ensure the PDF's thumbnail URL is signed
    thumbnail_url = content["rows"][0]["row"]["pdf"]["thumbnail"]["src"]
    assert "document.pdf.png?Expires=" in thumbnail_url, thumbnail_url
    assert "&Signature=" in thumbnail_url, thumbnail_url
    assert "&Key-Pair-Id=" in thumbnail_url, thumbnail_url
    # ensure the PDF's thumbnail URL is valid
    response = poll(thumbnail_url, url="")
    assert response.status_code == 200, response
