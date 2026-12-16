# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Send local USD paths to one renderer per process, serialized by MESH_RENDER_LOCK."""

import atexit
import json
import logging
import os
import posixpath
import socket
import subprocess  # nosec B404
import sys
import threading
import time
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional
from urllib.parse import quote

from huggingface_hub import HfFileSystem
from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

USD_FILE_TYPES = {"usd", "usda", "usdc", "usdz"}
USD_MAX_LAYERS = 64
USD_RENDER_TIMEOUT = 30
USD_MAX_RENDERS = 100
# An 800 x 600 RGBA PNG fits in 2 MiB even without compression.
USD_MAX_RESPONSE_BYTES = 2 * 1024**2

logger = logging.getLogger(__name__)


class UsdRenderError(ValueError):
    """A single USD cell could not be rendered."""


class _Renderer:
    def __init__(self) -> None:
        # Start a fresh interpreter: forking a threaded API process can deadlock native libraries.
        # The renderer has no use for the Hub token or the storage credentials of its parent.
        parent, child = socket.socketpair()
        with parent, child:
            self.process = subprocess.Popen(  # nosec B603
                [sys.executable, "-I", "-m", "libcommon.viewer_utils.usd", str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                env={
                    "PATH": os.defpath,
                    "ARROW_DEFAULT_MEMORY_POOL": "system",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "PXR_WORK_THREAD_LIMIT": "2",
                    "LP_NUM_THREADS": "4",
                    "MALLOC_ARENA_MAX": "2",
                    "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", "egl"),
                },
            )
            self.connection = Connection(parent.detach())
        self.renders = 0
        self.discovery_time = 0.0

    def close(self) -> None:
        self.connection.close()
        self.process.kill()
        self.process.wait()

    def request(self, path: str, local_dir: Optional[str]) -> bytes:
        # Share one deadline across layer discovery and rendering, excluding time spent downloading files.
        remaining = USD_RENDER_TIMEOUT - self.discovery_time
        if remaining <= 0:
            raise UsdRenderError("USD layer discovery timed out.")
        start = time.monotonic()
        timer = threading.Timer(remaining, self.process.kill)
        timer.start()
        try:
            self.connection.send_bytes(json.dumps([path, local_dir]).encode())
            return self.connection.recv_bytes(USD_MAX_RESPONSE_BYTES)
        except (EOFError, OSError) as err:
            raise UsdRenderError("USD renderer stopped or timed out.") from err
        finally:
            timer.cancel()
            timer.join()
            if local_dir is None:
                self.discovery_time += time.monotonic() - start
            else:
                self.discovery_time = 0.0


_renderer: Optional[_Renderer] = None


@atexit.register
def _close_renderer() -> None:
    global _renderer
    if _renderer is not None:
        _renderer.close()
        _renderer = None


def _request(path: str, local_dir: Optional[str] = None) -> bytes:
    global _renderer
    if _renderer is not None and _renderer.process.poll() is not None:
        _close_renderer()
    if _renderer is None:
        _renderer = _Renderer()
    try:
        response = _renderer.request(path, local_dir)
        if local_dir is not None:
            if not response.startswith(b"\x89PNG\r\n\x1a\n"):
                raise UsdRenderError("Invalid USD thumbnail.")
            _renderer.renders += 1
            if _renderer.renders >= USD_MAX_RENDERS:
                _close_renderer()
        return response
    except UsdRenderError:
        _close_renderer()
        raise


def render_usd_bytes(data: bytes, file_type: str) -> bytes:
    with TemporaryDirectory() as local_dir:
        path = Path(local_dir) / f"mesh.{file_type}"
        path.write_bytes(data)
        return _request(str(path), local_dir)


def render_usd_file(fs: HfFileSystem, path: str, max_total_size: int) -> bytes:
    resolved = fs.resolve_path(path)
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        raise UsdRenderError("Invalid USD repository path.")
    prefix = f"hf://datasets/{resolved.repo_id}@{quote(resolved.revision, safe='')}/"
    with TemporaryDirectory() as local_dir:
        try:
            root = download_usd_layers(fs, prefix, resolved.path_in_repo, local_dir, max_total_size)
        except Exception:
            # Drop the layers held open for this cell if the download was interrupted.
            _close_renderer()
            raise
        return _request(root, local_dir)


def download_usd_layers(
    fs: HfFileSystem, repo_prefix: str, root_path: str, local_dir: str, max_total_size: int
) -> str:
    """Stage the root and its composition dependencies at the same paths and revision in one dataset."""
    pending, downloaded, total_size = [root_path], set[str](), 0
    while pending:
        repo_path = pending.pop()
        if repo_path in downloaded:
            continue
        if (
            posixpath.normpath(repo_path) != repo_path
            or repo_path.startswith(("/", "../"))
            or repo_path in (".", "..")
        ):
            raise UsdRenderError(f"invalid path: {repo_path}")
        if len(downloaded) >= USD_MAX_LAYERS:
            raise UsdRenderError(f"The USD file composes more than {USD_MAX_LAYERS} files.")
        downloaded.add(repo_path)
        try:
            total_size += fs.size(repo_prefix + repo_path)
        except FileNotFoundError:
            logger.info("Skipping missing USD layer %s", repo_path)
            continue
        if total_size > max_total_size:
            raise UsdRenderError(f"The USD layers exceed {max_total_size} bytes.")
        local_path = os.path.join(local_dir, repo_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        fs.get_file(repo_prefix + repo_path, local_path)
        if repo_path.lower().endswith(".usdz"):
            continue
        # Even dependency discovery opens the layer with OpenUSD. Only the parent can fetch files.
        try:
            dependencies = json.loads(_request(local_path))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
            raise UsdRenderError("Invalid USD dependency list.") from err
        if not isinstance(dependencies, list) or len(dependencies) > USD_MAX_LAYERS:
            raise UsdRenderError("Invalid USD dependency list.")
        for asset_path in dependencies:
            if not isinstance(asset_path, str) or not asset_path or "://" in asset_path or asset_path.startswith("/"):
                continue
            dependency = posixpath.normpath(posixpath.join(posixpath.dirname(repo_path), asset_path))
            if dependency.startswith("../") or dependency.rsplit(".", 1)[-1].lower() not in USD_FILE_TYPES:
                continue
            pending.append(dependency)
    return os.path.join(local_dir, root_path)
