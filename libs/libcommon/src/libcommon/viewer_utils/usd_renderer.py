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
from collections.abc import Iterable
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from huggingface_hub import HfFileSystem
from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

from libcommon.utils import thread_map
from libcommon.viewer_utils.asset import MeshRenderError

USD_FILE_TYPES = {"usd", "usda", "usdc", "usdz"}
USD_TEXTURE_FILE_TYPES = {"png", "jpg", "jpeg"}
# the maximum number of layers of a cell, and of textures
USD_MAX_FILES = 64
# The larger textures are not downloaded: their materials get a neutral color.
USD_MAX_TEXTURES_SIZE = 64 * 1024**2
USD_MAX_PARALLEL_DOWNLOADS = 8
USD_RENDER_TIMEOUT = 30
USD_MAX_RENDERS = 100
# An 800 x 600 RGBA PNG fits in 2 MiB even without compression.
USD_MAX_RESPONSE_BYTES = 2 * 1024**2
# The first byte of the responses of the renderer. An error is followed by its message.
RESPONSE_OK, RESPONSE_ERROR = b"0", b"1"


class _RendererCrashError(MeshRenderError):
    """The renderer had not enough memory, or stopped for another reason than the time budget."""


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
            if exit_code == -signal.SIGALRM:
                raise MeshRenderError("The USD renderer timed out.") from err
            raise _RendererCrashError(f"The USD renderer stopped with exit code {exit_code}.") from err
        if not response.startswith(RESPONSE_OK):
            reason = response[1:].decode(errors="replace")
            raise (_RendererCrashError if reason.startswith(("MemoryError", "GLError")) else MeshRenderError)(reason)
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
    is_reused = _renderer is not None and _renderer.renders > 0
    try:
        return _render_cell(path, source, max_total_size)
    except _RendererCrashError:
        # The memory that the previous cells left in the renderer can be what this one needs.
        if not is_reused:
            raise
        logging.info("Rendering %s again, in a new process", path, exc_info=True)
        return _render_cell(path, source, max_total_size)


def _render_cell(path: str, source: bytes | HfFileSystem, max_total_size: int) -> bytes:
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


def _get_sizes(fs: HfFileSystem, repository: str, paths: list[str]) -> dict[str, int]:
    """Get the sizes of the files which exist."""

    def get_size(path: str) -> int | None:
        try:
            return int(fs.size(repository + path))
        except FileNotFoundError:
            logging.info("Skipping missing USD file %s", path)
            return None

    sizes = thread_map(get_size, paths, max_workers=USD_MAX_PARALLEL_DOWNLOADS)
    return {path: size for path, size in zip(paths, sizes) if size is not None}


def _download(fs: HfFileSystem, repository: str, paths: Iterable[str], local_dir: str) -> None:
    """Download files at the same paths as in their dataset, so that the relative paths of the layers are valid."""

    def download(path: str) -> None:
        local_path = Path(local_dir, path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(repository + path, str(local_path))

    thread_map(download, paths, max_workers=USD_MAX_PARALLEL_DOWNLOADS)


def _download_layers(
    renderer: _Renderer, fs: HfFileSystem, repository: str, root: str, local_dir: str, max_total_size: int
) -> None:
    """Download the root layer, then the layers it composes, then the ones they compose, and so on."""
    level, found, total_size = [root], {root}, 0
    while level:
        if len(found) > USD_MAX_FILES:
            raise MeshRenderError(f"The USD file composes more than {USD_MAX_FILES} files.")
        sizes = _get_sizes(fs, repository, level)
        total_size += sum(sizes.values())
        if total_size > max_total_size:
            raise MeshRenderError(f"The USD layers exceed {max_total_size} bytes.")
        _download(fs, repository, sizes, local_dir)
        level = []
        for path in sizes:
            if path.lower().endswith(".usdz"):
                continue
            for asset in renderer.request_paths("layer", Path(local_dir, path), local_dir):
                if not asset or "://" in asset or asset.startswith("/"):
                    continue
                dependency = posixpath.normpath(posixpath.join(posixpath.dirname(path), asset))
                if dependency.startswith("../") or Path(dependency).suffix.lower()[1:] not in USD_FILE_TYPES:
                    continue
                if dependency not in found:
                    found.add(dependency)
                    level.append(dependency)


def _download_textures(fs: HfFileSystem, repository: str, paths: list[str], local_dir: str) -> None:
    """Download the textures that fit in the budget. The renderer does without the other ones."""
    valid_paths = [
        path
        for path in paths
        if path == posixpath.normpath(path)
        and not path.startswith(("/", "../"))
        and Path(path).suffix.lower()[1:] in USD_TEXTURE_FILE_TYPES
    ]
    selected, total_size = [], 0
    for path, size in _get_sizes(fs, repository, valid_paths).items():
        if total_size + size > USD_MAX_TEXTURES_SIZE:
            logging.info("Skipping USD texture %s: the textures exceed %s bytes", path, USD_MAX_TEXTURES_SIZE)
            continue
        total_size += size
        selected.append(path)
    _download(fs, repository, selected, local_dir)
