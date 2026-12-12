# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import logging
import os
import re
import shutil
import time
from contextlib import AbstractContextManager, nullcontext
from stat import S_ISREG
from typing import Optional

import anyio
from filelock import FileLock, Timeout
from libcommon.duckdb_utils import DUCKDB_DEFAULT_INDEX_FILENAME, DUCKDB_DEFAULT_PARTIAL_INDEX_FILENAME
from libcommon.storage import StrPath, clean_dir

CLEAN_INDEX_CACHE_INTERVAL_SECONDS = 60
# the expired files are found by walking the whole directory
CLEAN_EXPIRED_FILES_INTERVAL_SECONDS = 600
# A request opens the index right after it touches it, and a build reads the parquet files it downloaded before it
# started (the longest builds took ~8 min): the files used this recently are kept.
MIN_IDLE_SECONDS = 600
# the files of an index (its temporary file, its spill directory...) start with its path
INDEX_PATH = re.compile(
    rf"^(.*?/(?:{re.escape(DUCKDB_DEFAULT_INDEX_FILENAME)}|{re.escape(DUCKDB_DEFAULT_PARTIAL_INDEX_FILENAME)}))(?=[./]|$)"
)
# the walk and the deletions must not take the threads of the requests
_cleaning_limiter = anyio.CapacityLimiter(1)


def _last_used(stat: os.stat_result) -> float:
    return max(stat.st_atime, stat.st_mtime)


def _remove_if_idle(path: str, idle_since: float) -> bool:
    match = INDEX_PATH.match(path)
    # holding the lock of the index while removing: no build or copy of the index starts in between
    lock: AbstractContextManager[object] = FileLock(f"{match[1]}.lock", timeout=0) if match else nullcontext()
    try:
        with lock:
            # a request may have used the file since the directory was listed
            if _last_used(os.stat(path)) > idle_since:
                return False
            os.remove(path)
    except Timeout:
        return False  # the index is being built, or copied from the shared index cache
    except FileNotFoundError:
        return False  # the other uvicorn worker, or a build, removed it
    return True


def clean_index_cache(
    directory: StrPath, max_bytes: Optional[int], expired_time_interval_seconds: Optional[int] = None
) -> None:
    """Delete the files not used for expired_time_interval_seconds, then the least recently used files until the
    directory takes at most max_bytes on the disk.

    The size cleaning keeps the files used in the last MIN_IDLE_SECONDS, and the files of an index whose lock is held.
    """
    lock_path = os.path.join(directory, "clean.lock")
    try:
        # every uvicorn worker of the pod runs the cleaning: one at a time, or they remove the same files twice
        with FileLock(lock_path, timeout=0):
            # filelock never reads its file: without a new time, the expired files cleaning would remove it
            os.utime(lock_path)
            if expired_time_interval_seconds is not None:
                clean_dir(directory, expired_time_interval_seconds)
            if max_bytes is not None:
                _clean_index_cache(directory, max_bytes)
    except Timeout:
        pass


def _clean_index_cache(directory: StrPath, max_bytes: int) -> None:
    # the files of the directory take at most the space used on its disk: no need to list them
    if shutil.disk_usage(directory).used <= max_bytes:
        return
    files: list[tuple[float, int, str]] = []
    for root, _, names in os.walk(directory):
        for name in names:
            # removing a lock file would let a second build of the index start
            if name.endswith(".lock"):
                continue
            path = os.path.join(root, name)
            try:
                stat = os.lstat(path)
            except FileNotFoundError:
                continue
            if S_ISREG(stat.st_mode):
                files.append((_last_used(stat), stat.st_blocks * 512, path))
    total_bytes = sum(size for _, size, _ in files)
    if total_bytes <= max_bytes:
        return
    removed_files = 0
    idle_since = time.time() - MIN_IDLE_SECONDS
    for last_used, size, path in sorted(files):
        if total_bytes <= max_bytes or last_used > idle_since:
            break
        if _remove_if_idle(path, idle_since):
            removed_files += 1
            total_bytes -= size
    logging.info(
        f"removed {removed_files} files from the index cache {directory}: it takes {total_bytes} bytes of {max_bytes}"
    )


async def clean_index_cache_regularly(
    directory: StrPath, max_bytes: Optional[int], expired_time_interval_seconds: int
) -> None:
    expired_files_cleaned_at = -float("inf")
    while True:
        clean_expired_files = time.monotonic() - expired_files_cleaned_at >= CLEAN_EXPIRED_FILES_INTERVAL_SECONDS
        if clean_expired_files:
            expired_files_cleaned_at = time.monotonic()
        try:
            await anyio.to_thread.run_sync(
                clean_index_cache,
                directory,
                max_bytes,
                expired_time_interval_seconds if clean_expired_files else None,
                limiter=_cleaning_limiter,
            )
        except Exception:
            logging.exception(f"failed to clean the index cache {directory}")
        await anyio.sleep(CLEAN_INDEX_CACHE_INTERVAL_SECONDS)
