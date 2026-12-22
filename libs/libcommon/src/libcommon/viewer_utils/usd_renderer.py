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
USD_TEXTURE_FILE_TYPES = {"png", "jpg", "jpeg"}
# the maximum number of layers of a cell, and of textures
USD_MAX_FILES = 64
# The larger textures are not downloaded: their materials get a neutral color.
USD_MAX_TEXTURES_SIZE = 64 * 1024**2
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

    def request(self, command: str, path: Path, local_dir: str) -> bytes:
        try:
            self.connection.send_bytes(json.dumps([command, str(path), local_dir]).encode())
            response = self.connection.recv_bytes(USD_MAX_RESPONSE_BYTES)
        except (EOFError, OSError) as err:
            exit_code = self.process.wait()
            reason = "timed out" if exit_code == -signal.SIGALRM else f"stopped with exit code {exit_code}"
            raise MeshRenderError(f"The USD renderer {reason}.") from err
        if not response.startswith(RESPONSE_OK):
            raise MeshRenderError(response[1:].decode(errors="replace"))
        return response[1:]

    def request_paths(self, command: str, path: Path, local_dir: str) -> list[str]:
        try:
            paths = json.loads(self.request(command, path, local_dir))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
            raise MeshRenderError("Invalid list of USD files.") from err
        if not isinstance(paths, list) or len(paths) > USD_MAX_FILES or not all(isinstance(p, str) for p in paths):
            raise MeshRenderError("Invalid list of USD files.")
        return paths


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
                _renderer.request("scene", root, local_dir)
            else:
                repository, root_path = _resolve_path(source, path)
                root = Path(local_dir, root_path)
                _download_layers(_renderer, source, repository, root_path, local_dir, max_total_size)
                textures = _renderer.request_paths("scene", root, local_dir)
                _download_textures(source, repository, textures, local_dir)
            png = _renderer.request("render", root, local_dir)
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


def _resolve_path(fs: HfFileSystem, path: str) -> tuple[str, str]:
    """Split a path in the prefix of its dataset, at its revision, and the path in the dataset."""
    resolved = fs.resolve_path(path)
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        raise MeshRenderError("Invalid USD repository path.")
    root = resolved.path_in_repo
    if root != posixpath.normpath(root) or root.startswith(("/", "../")) or root in (".", ".."):
        raise MeshRenderError(f"invalid path: {root}")
    return f"hf://datasets/{resolved.repo_id}@{quote(resolved.revision, safe='')}/", root


def _download(fs: HfFileSystem, repository: str, path: str, local_dir: str) -> Path:
    """Download a file at the same path as in its dataset, so that the relative paths of the layers are valid."""
    local_path = Path(local_dir, path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    fs.get_file(repository + path, str(local_path))
    return local_path


def _download_layers(
    renderer: _Renderer, fs: HfFileSystem, repository: str, root: str, local_dir: str, max_total_size: int
) -> None:
    """Download the root layer and the layers it composes."""
    pending, downloaded, total_size = [root], set[str](), 0
    while pending:
        path = pending.pop()
        if path in downloaded:
            continue
        if len(downloaded) >= USD_MAX_FILES:
            raise MeshRenderError(f"The USD file composes more than {USD_MAX_FILES} files.")
        downloaded.add(path)
        try:
            total_size += fs.size(repository + path)
        except FileNotFoundError:
            logging.info("Skipping missing USD layer %s", path)
            continue
        if total_size > max_total_size:
            raise MeshRenderError(f"The USD layers exceed {max_total_size} bytes.")
        local_path = _download(fs, repository, path, local_dir)
        if local_path.suffix.lower() == ".usdz":
            continue
        for asset in renderer.request_paths("layer", local_path, local_dir):
            if not asset or "://" in asset or asset.startswith("/"):
                continue
            dependency = posixpath.normpath(posixpath.join(posixpath.dirname(path), asset))
            if not dependency.startswith("../") and Path(dependency).suffix.lower()[1:] in USD_FILE_TYPES:
                pending.append(dependency)


def _download_textures(fs: HfFileSystem, repository: str, paths: list[str], local_dir: str) -> None:
    """Download the textures that fit in the budget. The renderer does without the other ones."""
    total_size = 0
    for path in paths:
        if path != posixpath.normpath(path) or path.startswith(("/", "../")):
            continue
        if Path(path).suffix.lower()[1:] not in USD_TEXTURE_FILE_TYPES:
            continue
        try:
            size = fs.size(repository + path)
        except FileNotFoundError:
            logging.info("Skipping missing USD texture %s", path)
            continue
        if total_size + size > USD_MAX_TEXTURES_SIZE:
            logging.info("Skipping USD texture %s: the textures exceed %s bytes", path, USD_MAX_TEXTURES_SIZE)
            continue
        total_size += size
        _download(fs, repository, path, local_dir)
