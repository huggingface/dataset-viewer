# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Send local USD paths to one renderer per process, serialized by MESH_RENDER_LOCK."""

import atexit
import json
import logging
import os
import posixpath
import signal
import socket
import subprocess  # nosec B404
import sys
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from huggingface_hub import HfFileSystem
from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

from libcommon.viewer_utils.asset import MeshRenderError

USD_FILE_TYPES = {"usd", "usda", "usdc", "usdz"}
USD_MAX_LAYERS = 64
USD_RENDER_TIMEOUT = 30
USD_MAX_RENDERS = 100
# An 800 x 600 RGBA PNG fits in 2 MiB even without compression.
USD_MAX_RESPONSE_BYTES = 2 * 1024**2
# The first byte of the responses of the renderer. An error is followed by its message.
RESPONSE_OK, RESPONSE_ERROR = b"0", b"1"


class _Renderer:
    def __init__(self) -> None:
        # Start a fresh interpreter: forking a threaded API process can deadlock native libraries.
        # The renderer has no use for the Hub token or the storage credentials of its parent.
        parent, child = socket.socketpair()
        with parent, child:
            self.process = subprocess.Popen(  # nosec B603
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "libcommon.viewer_utils.usd",
                    str(child.fileno()),
                    str(USD_RENDER_TIMEOUT),
                ],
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

    def request(self, path: Path, local_dir: str | None = None) -> bytes:
        try:
            self.connection.send_bytes(json.dumps([str(path), local_dir]).encode())
            response = self.connection.recv_bytes(USD_MAX_RESPONSE_BYTES)
        except (EOFError, OSError) as err:
            exit_code = self.process.wait()
            reason = "timed out" if exit_code == -signal.SIGALRM else f"stopped with exit code {exit_code}"
            raise MeshRenderError(f"The USD renderer {reason}.") from err
        if not response.startswith(RESPONSE_OK):
            raise MeshRenderError(response[1:].decode(errors="replace"))
        return response[1:]


_renderer: _Renderer | None = None


@atexit.register
def _close_renderer() -> None:
    global _renderer
    if _renderer is not None:
        _renderer.connection.close()
        _renderer.process.kill()
        _renderer.process.wait()
        _renderer = None


def render_usd(path: str, source: bytes | HfFileSystem, max_total_size: int) -> bytes:
    """Render a single cell. Only layer discovery and rendering count towards its time budget."""
    global _renderer
    if _renderer is None or _renderer.process.poll() is not None:
        _close_renderer()
        _renderer = _Renderer()
    try:
        with TemporaryDirectory() as local_dir:
            if isinstance(source, bytes):
                root = Path(local_dir, Path(path).name)
                root.write_bytes(source)
            else:
                root = _download_layers(_renderer, source, path, local_dir, max_total_size)
            png = _renderer.request(root, local_dir)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise MeshRenderError("Invalid USD thumbnail.")
    except BaseException:
        # The child may still hold layers from an interrupted download.
        _close_renderer()
        raise
    _renderer.renders += 1
    if _renderer.renders >= USD_MAX_RENDERS:
        _close_renderer()
    return png


def _download_layers(renderer: _Renderer, fs: HfFileSystem, path: str, local_dir: str, max_total_size: int) -> Path:
    """Stage the root and its dependencies at the same paths and revision in one dataset."""
    resolved = fs.resolve_path(path)
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        raise MeshRenderError("Invalid USD repository path.")
    prefix = f"hf://datasets/{resolved.repo_id}@{quote(resolved.revision, safe='')}/"
    root = resolved.path_in_repo
    if root != posixpath.normpath(root) or root.startswith(("/", "../")) or root in (".", ".."):
        raise MeshRenderError(f"invalid path: {root}")
    pending, downloaded, total_size = [root], set[str](), 0
    while pending:
        repo_path = pending.pop()
        if repo_path in downloaded:
            continue
        if len(downloaded) >= USD_MAX_LAYERS:
            raise MeshRenderError(f"The USD file composes more than {USD_MAX_LAYERS} files.")
        downloaded.add(repo_path)
        try:
            total_size += fs.size(prefix + repo_path)
        except FileNotFoundError:
            logging.info("Skipping missing USD layer %s", repo_path)
            continue
        if total_size > max_total_size:
            raise MeshRenderError(f"The USD layers exceed {max_total_size} bytes.")
        local_path = Path(local_dir, repo_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(prefix + repo_path, str(local_path))
        if local_path.suffix.lower() == ".usdz":
            continue
        try:
            dependencies = json.loads(renderer.request(local_path))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
            raise MeshRenderError("Invalid USD dependency list.") from err
        if not isinstance(dependencies, list) or len(dependencies) > USD_MAX_LAYERS:
            raise MeshRenderError("Invalid USD dependency list.")
        for asset in dependencies:
            if not isinstance(asset, str) or not asset or "://" in asset or asset.startswith("/"):
                continue
            dependency = posixpath.normpath(posixpath.join(posixpath.dirname(repo_path), asset))
            if not dependency.startswith("../") and Path(dependency).suffix.lower()[1:] in USD_FILE_TYPES:
                pending.append(dependency)
    return Path(local_dir, root)
