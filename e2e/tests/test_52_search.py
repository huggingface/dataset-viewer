# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 The HuggingFace Authors.

from .constants import CI_HUB_ENDPOINT
from .utils import get_default_config_split, poll, poll_until_ready_and_assert


def test_search_endpoint(normal_user_public_dataset: str) -> None:
    # TODO: add dataset with various splits, or various configs
    dataset = normal_user_public_dataset
    config, split = get_default_config_split()
    # ensure the /search endpoint works as well
    offset = 0
    length = 3
    query = "Lord Vader"
    search_response = poll_until_ready_and_assert(
        relative_url=(
            f"/search?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}&query={query}"
        ),
        check_x_revision=True,
        dataset=dataset,
    )
    content = search_response.json()
    assert sorted(content) == sorted(
        ["rows", "features", "num_rows_total", "num_rows_per_page", "partial", "next_offset", "slice_truncated"]
    )
    rows = content["rows"]
    features = content["features"]
    num_rows_total = content["num_rows_total"]
    num_rows_per_page = content["num_rows_per_page"]
    partial = content["partial"]
    assert isinstance(rows, list), rows
    assert isinstance(features, list), features
    assert num_rows_total == 3
    assert num_rows_per_page == 100
    assert partial is False
    # the three matching rows are all returned: the slice is complete, and the next one would be empty
    assert content["next_offset"] == offset + length == 3
    assert content["slice_truncated"] is False
    assert rows[0] == {
        "row_idx": 2,
        "row": {
            "col_1": "We count thirty Rebel ships, Lord Vader.",
            "col_2": 2,
            "col_3": 2.0,
            "col_4": "A",
            "col_5": True,
        },
        "truncated_cells": [],
    }, rows[0]
    assert rows[1] == {
        "row_idx": 3,
        "row": {
            "col_1": "The wingman spots the pirateship coming at him and warns the Dark Lord",
            "col_2": 3,
            "col_3": 3.0,
            "col_4": "B",
            "col_5": None,
        },
        "truncated_cells": [],
    }, rows[1]
    assert features == [
        {"feature_idx": 0, "name": "col_1", "type": {"dtype": "string", "_type": "Value"}},
        {"feature_idx": 1, "name": "col_2", "type": {"dtype": "int64", "_type": "Value"}},
        {"feature_idx": 2, "name": "col_3", "type": {"dtype": "float64", "_type": "Value"}},
        {"feature_idx": 3, "name": "col_4", "type": {"dtype": "string", "_type": "Value"}},
        {"feature_idx": 4, "name": "col_5", "type": {"dtype": "bool", "_type": "Value"}},
    ], features


def test_search_images_endpoint(normal_user_images_public_dataset: str) -> None:
    dataset = normal_user_images_public_dataset
    config, split = get_default_config_split()
    query = "yellow"
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/search?dataset={dataset}&config={config}&split={split}&query={query}",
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


def test_search_images_from_parquet_endpoint(normal_user_images_public_parquet_dataset: str) -> None:
    dataset = normal_user_images_public_parquet_dataset
    config, split = get_default_config_split()
    query = "yellow"
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/search?dataset={dataset}&config={config}&split={split}&query={query}",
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


def test_search_audios_endpoint(normal_user_audios_public_dataset: str) -> None:
    dataset = normal_user_audios_public_dataset
    config, split = get_default_config_split()
    query = "small"
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/search?dataset={dataset}&config={config}&split={split}&query={query}",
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


def test_search_pdfs_endpoint(normal_user_pdfs_public_dataset: str) -> None:
    dataset = normal_user_pdfs_public_dataset
    config, split = get_default_config_split()
    query = "embedded"
    rows_response = poll_until_ready_and_assert(
        relative_url=f"/search?dataset={dataset}&config={config}&split={split}&query={query}",
        dataset=dataset,
        should_retry_x_error_codes=["ResponseNotFound"],
        # ^ I had 404 errors without it. It should return something else at one point.
    )
    content = rows_response.json()

    # ensure the URL is signed
    url = content["rows"][0]["row"]["pdf"]["src"]
    assert "document.pdf?Expires=" in url, url
    assert "&Signature=" in url, url
    assert "&Key-Pair-Id=" in url, url
    # ensure the URL is valid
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
