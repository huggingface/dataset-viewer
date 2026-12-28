# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import os
import time
from pathlib import Path
from unittest.mock import patch

from filelock import FileLock

from search import index_cache
from search.index_cache import MIN_IDLE_SECONDS, clean_index_cache

# a multiple of the block size: the cleaning counts the space the files take on the disk
SIZE = 40_960


def write(path: Path, size: int, idle_seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(os.urandom(size))
    last_used = time.time() - idle_seconds
    os.utime(path, (last_used, last_used))
    return path


def test_clean_index_cache_removes_the_least_recently_used_files(tmp_path: Path) -> None:
    downloads = tmp_path / "downloads"
    old = write(downloads / "old-1/default/train/index.duckdb", SIZE, idle_seconds=3 * MIN_IDLE_SECONDS)
    old_requested = write(
        downloads / "old-1/default/train/index.duckdb.requested", 0, idle_seconds=3 * MIN_IDLE_SECONDS
    )
    parquet = write(tmp_path / "cache/datasets--old/blobs/sha", SIZE, idle_seconds=2 * MIN_IDLE_SECONDS)
    idle = write(downloads / "idle-2/default/train/partial-index.duckdb", SIZE, idle_seconds=1.5 * MIN_IDLE_SECONDS)
    # a request touched it just now, before opening it
    recent = write(downloads / "recent-3/default/train/index.duckdb", SIZE, idle_seconds=0)
    # a build that started long ago holds the lock of its index, and writes in its temporary file and spill directory
    building = downloads / "building-4/default/train/index.duckdb"
    building_tmp = write(Path(f"{building}.tmp"), SIZE, idle_seconds=4 * MIN_IDLE_SECONDS)
    building_spill = write(
        Path(f"{building}.tmp.spill/duckdb_temp_storage-0.tmp"), SIZE, idle_seconds=4 * MIN_IDLE_SECONDS
    )

    with FileLock(f"{building}.lock"):
        clean_index_cache(tmp_path, max_bytes=4 * SIZE)
        assert Path(f"{building}.lock").exists()

    assert building_tmp.exists() and building_spill.exists() and recent.exists()
    # the oldest files went first, until the cache fit in the budget
    assert not old.exists() and not old_requested.exists() and not parquet.exists()
    assert idle.exists()

    clean_index_cache(tmp_path, max_bytes=0)

    # the build is over: its files go too, but not the ones used in the last MIN_IDLE_SECONDS
    assert not idle.exists() and not building_tmp.exists() and not building_spill.exists()
    assert recent.exists()


def test_clean_index_cache_removes_the_expired_files_and_keeps_its_lock(tmp_path: Path) -> None:
    expired = write(tmp_path / "downloads/old-1/default/train/index.duckdb", SIZE, idle_seconds=2 * 3_600)
    kept = write(tmp_path / "downloads/new-2/default/train/index.duckdb", SIZE, idle_seconds=60)
    lock = write(tmp_path / "clean.lock", 0, idle_seconds=2 * 3_600)
    lock_held_after_the_expired_files_cleaning = []

    def clean_by_size(*_: object) -> None:
        lock_held_after_the_expired_files_cleaning.append(lock.exists())

    with patch.object(index_cache, "_clean_index_cache", clean_by_size):
        clean_index_cache(tmp_path, max_bytes=10 * SIZE, expired_time_interval_seconds=3_600)

    assert not expired.exists() and kept.exists()
    # another uvicorn worker would take a new lock file, and clean at the same time
    assert lock_held_after_the_expired_files_cleaning == [True]
