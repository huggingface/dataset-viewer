# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from s3fs import S3FileSystem  # type: ignore

from libcommon.config import S3Config
from libcommon.storage_client import StorageClient, StorageClientInitializeError

from .constants import ASSETS_BASE_URL

STORAGE_ROOT = "bucket/assets"


def test_validate_local_root_exists(tmp_path: Path) -> None:
    (tmp_path / "file").touch()
    StorageClient(protocol="file", storage_root=str(tmp_path), base_url=ASSETS_BASE_URL)
    assert (tmp_path / "file").is_file()


def test_validate_local_root_missing(tmp_path: Path) -> None:
    storage_root = tmp_path / "parent" / "root"
    StorageClient(protocol="file", storage_root=str(storage_root), base_url=ASSETS_BASE_URL)
    assert storage_root.is_dir()


def test_validate_local_error(tmp_path: Path) -> None:
    (tmp_path / "file").touch()
    with pytest.raises(StorageClientInitializeError):
        StorageClient(protocol="file", storage_root=str(tmp_path / "file" / "root"), base_url=ASSETS_BASE_URL)


class FakeS3:
    """Replaces S3FileSystem._call_s3, with a bucket that holds the given keys."""

    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((method, kwargs))
        if method == "head_bucket":
            return {}
        if method == "head_object":
            if kwargs["Key"] in self.keys:
                return {"ContentLength": 0}
            raise FileNotFoundError(kwargs["Key"])
        if method == "list_objects_v2":
            contents = [{"Key": key, "Size": 0} for key in self.keys if key.startswith(kwargs["Prefix"])]
            contents = contents[: kwargs.get("MaxKeys", len(contents))]
            return {"KeyCount": len(contents), "Contents": contents}
        raise AssertionError(f"unexpected S3 call: {method}")

    def assert_no_full_listing(self) -> None:
        assert all(kwargs.get("MaxKeys") == 1 for method, kwargs in self.calls if method == "list_objects_v2")


def create_s3_client(call_s3: Any) -> StorageClient:
    S3FileSystem.clear_instance_cache()
    with patch.object(S3FileSystem, "_call_s3", new=call_s3):
        return StorageClient(
            protocol="s3",
            storage_root=STORAGE_ROOT,
            base_url=ASSETS_BASE_URL,
            s3_config=S3Config(
                access_key_id="fake_access_key_id",
                secret_access_key="fake_secret_access_key",
                region_name="us-east-1",
            ),
        )


def test_validate_s3_root_exists() -> None:
    fake_s3 = FakeS3(keys=[f"assets/dataset-{i}/file" for i in range(10)])
    storage_client = create_s3_client(fake_s3)
    fake_s3.assert_no_full_listing()
    assert STORAGE_ROOT not in storage_client._fs.dircache


def test_validate_s3_root_missing() -> None:
    fake_s3 = FakeS3(keys=["other/file"])
    create_s3_client(fake_s3)
    fake_s3.assert_no_full_listing()
    # a prefix in an existing bucket needs no S3 object
    assert "create_bucket" not in [method for method, _ in fake_s3.calls]


def test_validate_s3_error() -> None:
    with pytest.raises(StorageClientInitializeError):
        create_s3_client(AsyncMock(side_effect=PermissionError("Access Denied")))
