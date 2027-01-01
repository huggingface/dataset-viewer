# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import ctypes
import ctypes.util
import gc
import logging
import os
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from functools import cache
from io import BufferedReader, BytesIO
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, TypedDict, Union

import fitz
import numpy as np
from datasets import Audio

from libcommon.utils import is_streaming_manifest

if TYPE_CHECKING:
    import trimesh
    from pdfplumber.pdf import PDF
    from PIL import Image

    from libcommon.storage_client import StorageClient


SUPPORTED_AUDIO_EXTENSION_TO_MEDIA_TYPE = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
}
# Codecs allowed when converting user-uploaded audio to WAV. User-controlled bytes
# reach the system FFmpeg decoders during that conversion, so the long tail of
# exotic decoders must stay unreachable (e.g. CVE-2026-125182 in the Cook decoder).
# PCM variants (pcm_*) are also allowed.
SUPPORTED_AUDIO_CONVERSION_CODECS = {"aac", "flac", "mp3", "opus", "vorbis"}
SUPPORTED_AUDIO_EXTENSIONS = SUPPORTED_AUDIO_EXTENSION_TO_MEDIA_TYPE.keys()
DATASET_GIT_REVISION_PLACEHOLDER = "{dataset_git_revision}"
# A 3D file of a few tens of MB takes more than 1GB to load and render, and a page of rows renders its cells in
# parallel: one render at a time per process keeps a page of large meshes within the memory of the pod.
MESH_RENDER_LOCK = threading.Lock()
# glibc keeps freed memory in its arenas until asked to return it to the OS; malloc_trim is glibc-only.
_MALLOC_TRIM = getattr(ctypes.CDLL(ctypes.util.find_library("c")), "malloc_trim", None)
# the size of the rendered 3D thumbnails, in pixels
MESH_THUMBNAIL_WIDTH = 800
MESH_THUMBNAIL_HEIGHT = 600
# has pyrender's format_texture_source already been replaced by the robust version? (see
# _patch_pyrender_texture_formatting)
PYRENDER_TEXTURES_ARE_PATCHED = False

logger = logging.getLogger(__name__)


class MeshRenderError(ValueError):
    """The thumbnail of a mesh cell could not be rendered: the cell gets a placeholder instead."""


class ImageSource(TypedDict):
    src: str
    height: int
    width: int


class AudioSource(TypedDict):
    src: str
    type: str


class VideoSource(TypedDict):
    src: str


class PDFSource(TypedDict):
    src: str
    size_bytes: int
    thumbnail: ImageSource


class MeshSource(TypedDict):
    src: str
    size_bytes: int
    thumbnail: ImageSource


def create_image_file(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    filename: str,
    image: Image.Image,
    format: str,
    storage_client: "StorageClient",
) -> ImageSource:
    # We use a placeholder revision in the JSON stored in the database,
    # while the path of the file stored on the disk/s3 contains the revision.
    # The placeholder will be replaced later by the
    # dataset_git_revision of cache responses when the data will be accessed.
    # This is useful to allow moving files to a newer revision without having
    # to modify the cached rows content.
    object_path = storage_client.generate_object_path(
        dataset=dataset,
        revision=DATASET_GIT_REVISION_PLACEHOLDER,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=filename,
    )
    path = replace_dataset_git_revision_placeholder(object_path, revision=revision)
    if storage_client.overwrite or not storage_client.exists(path):
        buffer = BytesIO()
        image.save(fp=buffer, format=format)
        storage_client.write_file(path, buffer.getvalue())
    return ImageSource(
        src=storage_client.get_url(object_path, revision=revision), height=image.height, width=image.width
    )


def create_audio_file(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    audio_file_bytes: bytes,
    audio_file_extension: Optional[str],
    filename: str,
    storage_client: "StorageClient",
) -> list[AudioSource]:
    # We use a placeholder revision that will be replaced later by the
    # dataset_git_revision of cache responses when the data will be accessed.
    # This is useful to allow moving files to a newer revision without having
    # to modify the cached rows content.
    object_path = storage_client.generate_object_path(
        dataset=dataset,
        revision=DATASET_GIT_REVISION_PLACEHOLDER,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=filename,
    )
    suffix = f".{filename.split('.')[-1]}"
    if suffix not in SUPPORTED_AUDIO_EXTENSION_TO_MEDIA_TYPE:
        raise ValueError(
            f"Audio format {suffix} is not supported. Supported formats are"
            f" {','.join(SUPPORTED_AUDIO_EXTENSION_TO_MEDIA_TYPE)}."
        )
    media_type = SUPPORTED_AUDIO_EXTENSION_TO_MEDIA_TYPE[suffix]

    path = replace_dataset_git_revision_placeholder(object_path, revision=revision)
    if storage_client.overwrite or not storage_client.exists(path):
        if audio_file_extension == suffix:
            storage_client.write_file(path, audio_file_bytes)
        else:  # we need to convert
            if is_streaming_manifest(audio_file_bytes):
                raise ValueError("Streaming manifests (DASH, HLS) are not supported for conversion to WAV.")
            # might spawn a process to convert the audio file using ffmpeg
            from torchcodec.decoders import AudioDecoder  # type: ignore[attr-defined]
            from torchcodec.encoders import AudioEncoder  # type: ignore[attr-defined]

            with NamedTemporaryFile("wb", suffix=audio_file_extension, delete_on_close=False) as tmpfile:
                tmpfile.write(audio_file_bytes)
                tmpfile.close()
                codec = AudioDecoder(tmpfile.name).metadata.codec
                if codec is None or (codec not in SUPPORTED_AUDIO_CONVERSION_CODECS and not codec.startswith("pcm_")):
                    raise ValueError(
                        f"Audio codec {codec} is not supported for conversion to WAV. Supported codecs are"
                        f" {', '.join(sorted(SUPPORTED_AUDIO_CONVERSION_CODECS))} and PCM."
                    )
                audio = Audio().decode_example({"path": tmpfile.name, "bytes": None})
                samples = audio.get_all_samples()
                buffer = BytesIO()
                num_channels = samples.data.shape[0]
                AudioEncoder(samples.data.cpu(), sample_rate=samples.sample_rate).to_file_like(
                    buffer, format="wav", num_channels=num_channels
                )
                storage_client.write_file(path, buffer.getvalue())
    return [AudioSource(src=storage_client.get_url(object_path, revision=revision), type=media_type)]


def create_pdf_file(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    filename: str,
    pdf: "PDF",
    storage_client: "StorageClient",
) -> PDFSource:
    thumbnail_object_path = storage_client.generate_object_path(
        dataset=dataset,
        revision=DATASET_GIT_REVISION_PLACEHOLDER,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=f"{filename}.png",
    )
    thumbnail_storage_path = replace_dataset_git_revision_placeholder(thumbnail_object_path, revision=revision)
    thumbnail_buffer = BytesIO()
    pdf.stream.seek(0)
    with fitz.open(stream=pdf.stream.read(), filetype="pdf") as doc:
        thumbnail = doc.load_page(0).get_pixmap().pil_image()
        thumbnail.save(thumbnail_buffer, format="PNG")
    thumbnail_buffer.seek(0)

    if storage_client.overwrite or not storage_client.exists(thumbnail_storage_path):
        storage_client.write_file(thumbnail_storage_path, thumbnail_buffer.getvalue())

    pdf_object_path = storage_client.generate_object_path(
        dataset=dataset,
        revision=DATASET_GIT_REVISION_PLACEHOLDER,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=filename,
    )
    pdf_storage_path = replace_dataset_git_revision_placeholder(pdf_object_path, revision=revision)

    def is_valid_pdf(pdf_stream: Union[BufferedReader, BytesIO]) -> bool:
        current_position = pdf_stream.tell()
        try:
            pdf_stream.seek(0)
            return b"%PDF" in pdf_stream.read(1000)
        finally:
            pdf_stream.seek(current_position)

    pdf_data = pdf.stream
    if not is_valid_pdf(pdf_data):
        raise ValueError("The provided data is not a valid PDF.")

    if storage_client.overwrite or not storage_client.exists(pdf_storage_path):
        pdf_data.seek(0)
        storage_client.write_file(pdf_storage_path, pdf_data.read())

    # Get the size of the PDF file, probably not needed
    pdf_data.seek(0, 2)
    size_bytes = pdf_data.tell()
    pdf_data.seek(0)

    return PDFSource(
        src=storage_client.get_url(pdf_object_path, revision=revision),
        size_bytes=size_bytes,
        thumbnail=ImageSource(
            src=storage_client.get_url(thumbnail_object_path, revision=revision),
            height=thumbnail.height,
            width=thumbnail.width,
        ),
    )


def replace_dataset_git_revision_placeholder(url_or_object_path: str, revision: str) -> str:
    # Set the right revision in the URL e.g.
    # Before: https://datasets-server.huggingface.co/assets/vidore/syntheticDocQA_artificial_intelligence_test/--/{dataset_git_revision}/--/default/test/0/image/image.jpg
    # After:  https://datasets-server.huggingface.co/assets/vidore/syntheticDocQA_artificial_intelligence_test/--/c844916c2920d2d01e8a15f8dc1caf6f017a293c/--/default/test/0/image/image.jpg
    return url_or_object_path.replace(DATASET_GIT_REVISION_PLACEHOLDER, revision)


def create_video_file(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    filename: str,
    encoded_video: dict[str, Any],
    storage_client: "StorageClient",
) -> VideoSource:
    # We use a placeholder revision in the JSON stored in the database,
    # while the path of the file stored on the disk/s3 contains the revision.
    # The placeholder will be replaced later by the
    # dataset_git_revision of cache responses when the data will be accessed.
    # This is useful to allow moving files to a newer revision without having
    # to modify the cached rows content.
    if "bytes" in encoded_video and isinstance(encoded_video["bytes"], bytes):
        # (rare and not very important) we attempt to upload video data from webdataset/parquet files but don't process them
        object_path = storage_client.generate_object_path(
            dataset=dataset,
            revision=DATASET_GIT_REVISION_PLACEHOLDER,
            config=config,
            split=split,
            row_idx=row_idx,
            column=column,
            filename=filename,
        )
        path = replace_dataset_git_revision_placeholder(object_path, revision=revision)
        if storage_client.overwrite or not storage_client.exists(path):
            storage_client.write_file(path, encoded_video["bytes"])
    elif (
        encoded_video.get("bytes") is None
        and "path" in encoded_video
        and isinstance(encoded_video["path"], str)
        and encoded_video["path"].startswith(f"hf://datasets/{dataset}@")
    ):
        # in general video files are stored in the dataset repository, we can just get the URL
        # (`datasets` doesn't embed the video bytes in Parquet when the file is already on HF)
        object_path = encoded_video["path"].replace(revision, DATASET_GIT_REVISION_PLACEHOLDER)
    else:
        raise ValueError("The video cell doesn't contain a valid path or bytes")
    src = storage_client.get_url(object_path, revision=revision)
    return VideoSource(src=src)


def _robust_format_texture_source(
    texture: Optional[Union["Image.Image", np.ndarray]], target_channels: str = "RGB"
) -> Optional[np.ndarray]:
    """Format a texture as a np array of uint8, where pyrender's version of this function fails.

    It replaces pyrender's format_texture_source (a copy of it, with the same signature and the same
    returned value) for the textures that trimesh extracts from a 3D file, in two cases:
    1. the boolean textures: pyrender does not know the boolean dtype, and raises a TypeError for them
       (it only tests floating and integer dtypes). A boolean mask is rendered black and white.
    2. the 2-channels textures: pyrender refuses to convert them to RGBA. We fill the missing channel
       with the average of the two others, and the alpha channel with 255 (fully opaque).
    """
    import numpy as np
    from PIL import Image as PILImage

    # Pass through None
    if texture is None:
        return None

    # Convert PIL images into numpy arrays
    if isinstance(texture, PILImage.Image):
        if texture.mode == "P" and target_channels in ("RGB", "RGBA"):
            texture = np.array(texture.convert(target_channels))
        else:
            texture = np.array(texture)

    # Format numpy arrays
    if isinstance(texture, np.ndarray):
        if np.issubdtype(texture.dtype, np.floating):
            texture = np.array(texture * 255.0, dtype=np.uint8)
        elif np.issubdtype(texture.dtype, np.bool_):
            # a boolean mask is a black and white image: 0 and 255, not 0 and 1
            texture = texture.astype(np.uint8) * 255
        elif np.issubdtype(texture.dtype, np.integer):
            texture = texture.astype(np.uint8)
        else:
            raise TypeError("Invalid type {} for texture".format(texture.dtype))

        # Format array by picking out correct texture channels or padding
        if texture.ndim == 2:
            texture = texture[:, :, np.newaxis]
        if target_channels == "R":
            texture = texture[:, :, 0]
            texture = texture.squeeze()
        elif target_channels == "RG":
            if texture.shape[2] == 1:
                texture = np.repeat(texture, 2, axis=2)
            else:
                texture = texture[:, :, (0, 1)]
        elif target_channels == "GB":
            if texture.shape[2] == 1:
                texture = np.repeat(texture, 2, axis=2)
            elif texture.shape[2] > 2:
                texture = texture[:, :, (1, 2)]
        elif target_channels == "RGB":
            if texture.shape[2] == 1:
                texture = np.repeat(texture, 3, axis=2)
            elif texture.shape[2] == 2:
                raise ValueError("Cannot reformat 2-channel texture into RGB")
            else:
                texture = texture[:, :, (0, 1, 2)]
        elif target_channels == "RGBA":
            if texture.shape[2] == 1:
                texture = np.repeat(texture, 4, axis=2)
                texture[:, :, 3] = 255
            elif texture.shape[2] == 2:
                tx = np.empty((texture.shape[0], texture.shape[1], 4), dtype=np.uint8)
                tx[:, :, :2] = texture
                tx[:, :, 2] = texture.mean(axis=2).astype(np.uint8)
                tx[:, :, 3] = 255
                texture = tx
            elif texture.shape[2] == 3:
                tx = np.empty((texture.shape[0], texture.shape[1], 4), dtype=np.uint8)
                tx[:, :, :3] = texture
                tx[:, :, 3] = 255
                texture = tx
        else:
            raise ValueError("Invalid texture channel specification: {}".format(target_channels))
    else:
        raise TypeError("Invalid type {} for texture".format(type(texture)))

    return texture


# The camera of the SimReady thumbnails (NVIDIA's simready-thumbnail): an orthographic three-quarter view
MESH_CAMERA_ELEVATION_DEG = 45.0
MESH_CAMERA_AZIMUTH_DEG = 45.0
# Their key, fill and rim lights, as directions in the camera space (x right, y up, z toward the camera)
MESH_THUMBNAIL_LIGHTS = [((-1.0, 1.0, 1.0), 3.0), ((1.0, 0.0, 1.0), 1.5), ((0.0, 1.0, -1.0), 2.0)]


def _pose_looking_along(direction: np.ndarray, position: np.ndarray) -> np.ndarray:
    """A 4x4 OpenGL pose at the given position, looking along -direction (cameras and lights look along -Z)."""
    z_axis = direction / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.99 else np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = np.cross(z_axis, x_axis)
    pose[:3, 2] = z_axis
    pose[:3, 3] = position
    return pose


def _compute_scene_camera_pose(scene: "trimesh.Scene") -> tuple[np.ndarray, float, float, float]:
    """
    Computes the 4x4 OpenGL pose of an orthographic camera looking at the center of the scene bounds from the
    SimReady three-quarter view, the half size of a view that contains the whole scene, and the clipping planes.
    """
    if scene.is_empty:
        return np.eye(4), 1.0, 0.05, 100.0

    center = scene.bounds.mean(axis=0)
    radius = float(np.linalg.norm(scene.extents) / 2.0)
    elevation, azimuth = np.radians(MESH_CAMERA_ELEVATION_DEG), np.radians(MESH_CAMERA_AZIMUTH_DEG)
    view_direction = np.array(
        [np.cos(elevation) * np.cos(azimuth), np.sin(elevation), np.cos(elevation) * np.sin(azimuth)]
    )
    distance = radius * 4.0
    camera_pose = _pose_looking_along(view_direction, center + view_direction * distance)
    return camera_pose, radius, distance - radius * 1.1, distance + radius * 1.1


# The thumbnail is rendered larger, then cropped to the object: it fills the frame whatever its shape
MESH_THUMBNAIL_SUPERSAMPLING = 2
MESH_THUMBNAIL_MARGIN = 0.05
# Stands in for the dome of the SimReady setup: without it, metallic surfaces have nothing to reflect, and are black
MESH_THUMBNAIL_AMBIENT_LIGHT = 0.3


class MeshLighting(NamedTuple):
    # directions in the camera space, and intensities
    lights: list[tuple[tuple[float, float, float], float]] = MESH_THUMBNAIL_LIGHTS
    ambient: float = MESH_THUMBNAIL_AMBIENT_LIGHT
    # how much the creases are darkened, from 0 to 1 (see _shade_creases)
    creases: float = 0.0


DEFAULT_MESH_LIGHTING = MeshLighting()


def _fit_to_frame(image: "Image.Image", width: int, height: int) -> "Image.Image":
    """Crop the image to its non-transparent pixels, and center them in a transparent frame of the given size."""
    from PIL import Image as PILImage

    bbox = image.getchannel("A").getbbox()
    if bbox is None:
        return image.resize((width, height), PILImage.Resampling.LANCZOS)
    cropped = image.crop(bbox)
    scale = min(
        width * (1 - 2 * MESH_THUMBNAIL_MARGIN) / cropped.width,
        height * (1 - 2 * MESH_THUMBNAIL_MARGIN) / cropped.height,
    )
    resized = cropped.resize(
        (max(1, round(cropped.width * scale)), max(1, round(cropped.height * scale))), PILImage.Resampling.LANCZOS
    )
    frame = PILImage.new("RGBA", (width, height), (0, 0, 0, 0))
    frame.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return frame


def _shade_creases(color: np.ndarray, depth: np.ndarray, pixel_size: float, strength: float) -> np.ndarray:
    """Darken the pixels which are deeper than their surroundings, where less of the ambient light arrives.

    Args:
        color (`np.ndarray`): the RGBA image, of shape (height, width, 4).
        depth (`np.ndarray`): the distance of its pixels to the camera, infinite for the background.
        pixel_size (`float`): the size of a pixel, in the unit of the depth.
        strength (`float`): from 0 (nothing is darkened) to 1 (the deepest creases are black).
    """
    from scipy.ndimage import gaussian_filter

    # half of the resolution is enough for soft shades, and four times faster
    depth, pixel_size = depth[::2, ::2], pixel_size * 2
    drawn = np.isfinite(depth)
    rows, columns = np.nonzero(drawn)
    if len(rows) == 0:
        return color
    object_size = max(np.ptp(rows), np.ptp(columns))
    depth = np.where(drawn, depth, depth[drawn].max() + 1e3 * object_size * pixel_size)

    occlusion = np.zeros(depth.shape)
    radiuses = [max(1.0, object_size * ratio) for ratio in (0.008, 0.02, 0.045)]
    angles = np.arange(6) * np.pi / 6
    for radius in radiuses:
        margin = int(radius) + 2
        padded = np.pad(depth, margin, mode="edge")
        for angle in angles:
            dy, dx = round(radius * np.sin(angle)), round(radius * np.cos(angle))
            distance = np.hypot(dy, dx) * pixel_size
            slopes = np.zeros(depth.shape)
            # on a flat surface the slopes to two opposite pixels cancel out, in a crease both are positive
            for sign in (1, -1):
                y, x = margin + sign * dy, margin + sign * dx
                slope = (depth - padded[y : y + depth.shape[0], x : x + depth.shape[1]]) / distance
                # a pixel much closer to the camera is another part of the object, in front of this one
                slopes += np.where(slope > 4, 0, np.clip(slope, -1.5, 1.5)) / 2
            occlusion += np.clip(slopes - 0.05, 0, 1)
    occlusion /= len(radiuses) * len(angles)

    # blur without the background, which would lighten the edges of the object
    weights = np.maximum(gaussian_filter(drawn.astype(float), 1.2), 0.3)
    occlusion = gaussian_filter(np.where(drawn, occlusion, 0), 1.2) / weights
    light = 1 - strength * np.clip(1.6 * occlusion, 0, 1)
    light = light.repeat(2, axis=0).repeat(2, axis=1)[: color.shape[0], : color.shape[1], None]
    return np.concatenate([color[:, :, :3] * light, color[:, :, 3:]], axis=2).astype(np.uint8)


def _patch_pyrender_texture_formatting() -> None:
    """Replace pyrender's format_texture_source by the version which accepts more textures.

    The name is looked up in the module where it's used, so every call site is replaced. It's done
    once for the whole process, instead of patching and unpatching around every render: the rows of
    a /rows request are rendered in parallel (see libapi.rows_utils.transform_rows), so a patch
    reverted by a thread would give the original function back to the other threads, in the middle
    of their render.
    """
    global PYRENDER_TEXTURES_ARE_PATCHED
    if PYRENDER_TEXTURES_ARE_PATCHED:
        return
    # importing a submodule also binds the top-level "pyrender" module
    import pyrender.material
    import pyrender.texture

    pyrender.material.format_texture_source = _robust_format_texture_source
    pyrender.texture.format_texture_source = _robust_format_texture_source
    PYRENDER_TEXTURES_ARE_PATCHED = True


def _create_pyrender_platform(width: int, height: int) -> Any:
    """Create the offscreen OpenGL platform of pyrender, for EGL (the default) or OSMesa.

    It's what pyrender's OffscreenRenderer does, without the renderer it creates along with it: the
    lifecycle of the OpenGL context is managed here instead (see _delete_pyrender_platform).
    """
    platform = os.environ.get("PYOPENGL_PLATFORM") or "egl"
    if platform == "osmesa":
        from pyrender.platforms.osmesa import OSMesaPlatform

        return OSMesaPlatform(width, height)
    if platform != "egl":
        raise ValueError(f"Unsupported PYOPENGL_PLATFORM: {platform}")
    from pyrender.platforms import egl

    device_id = int(os.environ.get("EGL_DEVICE_ID", "0"))
    return egl.EGLPlatform(width, height, device=egl.get_device_by_index(device_id))


def _delete_pyrender_platform(platform: Any) -> None:
    """Delete the OpenGL context created by _create_pyrender_platform, and only it.

    pyrender's own EGLPlatform.delete_context() also calls eglTerminate() on the display. That
    display is the default display of the whole process, shared by every renderer: terminating it
    invalidates the contexts of the other threads, and the next EGL call of a thumbnail rendered in
    parallel fails with EGL_NOT_INITIALIZED (the rows of a /rows request are rendered in parallel,
    see libapi.rows_utils.transform_rows). Only the context is deleted here, and the platform is
    marked as deleted, so that pyrender doesn't terminate the display either when it's
    garbage-collected (Platform.__del__ calls delete_context()). The display stays initialized until
    the process exits, which is fine: it costs nothing, and nothing else needs it terminated.
    """
    display = getattr(platform, "_egl_display", None)
    if display is None:
        # not the EGL platform (only OSMesa is left): its context is not shared with the other
        # renderers, so pyrender can delete it as usual
        platform.delete_context()
        return
    from OpenGL.EGL import EGL_NO_CONTEXT, EGL_NO_SURFACE, eglDestroyContext, eglMakeCurrent

    try:
        context = getattr(platform, "_egl_context", None)
        if context is not None:
            # detach the context from the thread before destroying it
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            eglDestroyContext(display, context)
    except Exception:
        # a context we cannot delete is leaked until the process exits: it's not worth failing the
        # render, which succeeded
        logger.warning("Could not delete the OpenGL context used to render a 3D thumbnail.", exc_info=True)
    finally:
        # whatever happened, pyrender must not try to delete the context, nor to terminate the
        # display, when the platform is garbage-collected
        platform._egl_context = None
        platform._egl_display = None


# The points of a point cloud, in pixels of the supersampled render: one pixel ones are barely visible
MESH_THUMBNAIL_POINT_SIZE = 8
# The color of the points of a point cloud without colors
MESH_THUMBNAIL_POINT_COLOR = (0.35, 0.35, 0.35)
# Point clouds and Gaussian splat files can have millions of points: a random subset is enough for a thumbnail.
# It's the limit of a whole file: a small 3D file can reuse the same points in many geometries.
MESH_THUMBNAIL_MAX_POINTS = 300_000
# The splats are drawn on the CPU, at a fraction of the size of the thumbnail: it's about twice faster
MESH_THUMBNAIL_SPLAT_DOWNSCALE = 2
# The largest radius of a splat, in pixels of the downscaled image: a few huge ones would hide the scene
MESH_THUMBNAIL_MAX_SPLAT_RADIUS = 12
# The most pixels the splats can cover in total, counting every overlap: it bounds the memory of a thumbnail
MESH_THUMBNAIL_MAX_SPLAT_COVERAGE = 4_000_000
# How many candidate pixels are computed at once while drawing the splats
MESH_THUMBNAIL_SPLAT_CHUNK_SIZE = 2_000_000
SPLAT_FIELDS = {
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
}


def _ply_element(point_cloud: "trimesh.PointCloud", name: str) -> Optional[dict[str, np.ndarray]]:
    """Return the properties of an element of the ply file the point cloud was loaded from, or None.

    trimesh keeps the raw elements as a structured array for a binary ply file, and as a dict of
    arrays for an ascii one.
    """
    element = point_cloud.metadata.get("_ply_raw", {}).get(name, {}).get("data")
    if element is None:
        return None
    names = element.keys() if isinstance(element, dict) else element.dtype.names
    return {key: np.asarray(element[key]).ravel() for key in names}


# The 0th order spherical harmonics constant: a Gaussian splat's base color is 0.5 + SH_C0 * f_dc
SH_C0 = 0.28209479177387814


def _point_cloud_colors(point_cloud: "trimesh.PointCloud") -> np.ndarray:
    """Return the colors of the points: their own, the ones of Gaussian splats, or a default gray.

    Gaussian splats (3DGS ply files) store the color of each splat as a spherical harmonics
    coefficient (f_dc_0, f_dc_1 and f_dc_2), which trimesh doesn't read as a vertex color. The splat
    files with sizes and opacities are rendered by _render_splats instead.
    """
    if len(point_cloud.colors):
        return np.asarray(point_cloud.colors)
    vertices = _ply_element(point_cloud, "vertex") or {}
    if {"f_dc_0", "f_dc_1", "f_dc_2"} <= set(vertices):
        return np.clip(0.5 + SH_C0 * np.stack([vertices[f"f_dc_{i}"] for i in range(3)], axis=-1), 0.0, 1.0)
    return np.tile(MESH_THUMBNAIL_POINT_COLOR, (len(point_cloud.vertices), 1))


def _point_cloud_to_pyrender(point_cloud: "trimesh.PointCloud", max_points: int) -> Any:
    """Return the points of a point cloud to render, without more of them than a thumbnail needs."""
    import pyrender

    positions, colors = np.asarray(point_cloud.vertices), _point_cloud_colors(point_cloud)
    if len(positions) > max_points:
        subset = np.random.default_rng(0).choice(len(positions), max_points, replace=False)
        positions, colors = positions[subset], colors[subset]
    return pyrender.Mesh.from_points(positions, colors=colors)


def _ply_capture_camera(point_cloud: "trimesh.PointCloud") -> Optional[tuple[np.ndarray, np.ndarray, int, int]]:
    """Return the camera a Gaussian splat file was captured from, if it has one, or None.

    Some files, like the ones of Apple's SHARP (a splat scene predicted from a single photo), store it
    after the splats: the world-to-camera matrix ("extrinsic", row-major), the 3x3 matrix of the lens
    ("intrinsic") and the size of the photo ("image_size"). It's an OpenCV camera: x right, y down,
    looking along +z. It's the only view such a scene looks right from.
    """
    elements = [_ply_element(point_cloud, name) for name in ("extrinsic", "intrinsic", "image_size")]
    if any(element is None for element in elements):
        return None
    extrinsic, intrinsic, image_size = (np.concatenate(list(element.values())) for element in elements if element)
    if extrinsic.size != 16 or intrinsic.size != 9 or image_size.size != 2:
        return None
    extrinsic, intrinsic = extrinsic.reshape(4, 4).astype(float), intrinsic.reshape(3, 3).astype(float)
    # the size of the frame and the coverage of the splats are computed from these values: negative ones would
    # make a frame of billions of pixels from a small file
    is_valid = (
        np.isfinite(extrinsic).all()
        and np.isfinite(intrinsic).all()
        and intrinsic[0, 0] > 0
        and intrinsic[1, 1] > 0
        and ((image_size >= 1) & (image_size < 2**31)).all()
    )
    return (extrinsic, intrinsic, *image_size.astype(int)) if is_valid else None


def _rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Return the rotation matrices of (w, x, y, z) quaternions, the order of the rot_* fields of a splat file."""
    w, x, y, z = (quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)).T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)


def _draw_splats(
    camera_positions: np.ndarray,
    camera_axes: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    lens: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Return the RGBA pixels of splats given by their positions and the 3 axes of their ellipsoids, seen by a camera.

    Every splat is the ellipse its gaussian projects to, up to two standard deviations. The ellipses
    of a pixel are blended from the nearest one to the farthest one.
    """
    order = np.argsort(-camera_positions[:, 2])
    camera_positions, camera_axes = camera_positions[order], camera_axes[order]
    colors, opacities = colors[order], opacities[order]
    x, y, depths = camera_positions.T
    focal_x, focal_y = lens[0, 0], lens[1, 1]
    centers_x, centers_y = focal_x * x / depths + lens[0, 2], focal_y * y / depths + lens[1, 2]

    # the projection of the axes on the image, with the jacobian of the perspective projection
    axes_x = focal_x / depths[:, None] * (camera_axes[:, 0] - (x / depths)[:, None] * camera_axes[:, 2])
    axes_y = focal_y / depths[:, None] * (camera_axes[:, 1] - (y / depths)[:, None] * camera_axes[:, 2])
    # the 2D covariances, with a minimum so that the thinnest splats still cover a pixel
    cov_xx, cov_yy, cov_xy = (
        (axes_x**2).sum(axis=1) + 0.25,
        (axes_y**2).sum(axis=1) + 0.25,
        (axes_x * axes_y).sum(axis=1),
    )
    largest = (cov_xx + cov_yy + np.hypot(cov_xx - cov_yy, 2 * cov_xy)) / 2
    shrink = np.minimum(1.0, (MESH_THUMBNAIL_MAX_SPLAT_RADIUS / 2) ** 2 / largest)
    areas = 4 * np.pi * np.sqrt(np.maximum(cov_xx * cov_yy - cov_xy**2, 1e-9)) * shrink
    # finite values can overflow here, and the coverage limit below would not apply to a sum that isn't finite
    drawable = np.isfinite(areas) & (shrink > 0) & np.isfinite(centers_x) & np.isfinite(centers_y)
    if not drawable.any():
        raise ValueError("The 3D scene doesn't contain any splat that can be drawn.")
    centers_x, centers_y, cov_xx, cov_yy, cov_xy = (
        values[drawable] for values in (centers_x, centers_y, cov_xx, cov_yy, cov_xy)
    )
    largest, shrink, areas, colors, opacities = (
        values[drawable] for values in (largest, shrink, areas, colors, opacities)
    )
    shrink = shrink * min(1.0, MESH_THUMBNAIL_MAX_SPLAT_COVERAGE / areas.sum())
    cov_xx, cov_yy, cov_xy, largest = cov_xx * shrink, cov_yy * shrink, cov_xy * shrink, largest * shrink
    determinants = np.maximum(cov_xx * cov_yy - cov_xy**2, 1e-9)
    inverse_xx, inverse_yy, inverse_xy = cov_yy / determinants, cov_xx / determinants, -cov_xy / determinants
    radii = np.ceil(2 * np.sqrt(largest)).astype(int)

    all_pixels, all_alphas, all_splats = [], [], []
    for radius in np.unique(radii):
        offsets_y, offsets_x = np.mgrid[-radius : radius + 1, -radius : radius + 1].reshape(2, -1)
        same_radius = np.flatnonzero(radii == radius)
        chunk_count = len(same_radius) * offsets_x.size // MESH_THUMBNAIL_SPLAT_CHUNK_SIZE + 1
        for chunk in np.array_split(same_radius, chunk_count):
            columns = np.round(centers_x[chunk]).astype(int)[:, None] + offsets_x
            rows = np.round(centers_y[chunk]).astype(int)[:, None] + offsets_y
            dx, dy = columns - centers_x[chunk, None], rows - centers_y[chunk, None]
            distances2 = (
                inverse_xx[chunk, None] * dx * dx
                + 2 * inverse_xy[chunk, None] * dx * dy
                + inverse_yy[chunk, None] * dy * dy
            )
            covered = (distances2 <= 4) & (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
            splats = chunk[np.nonzero(covered)[0]]
            all_pixels.append((rows[covered] * width + columns[covered]).astype(np.int32))
            all_alphas.append(np.minimum(opacities[splats] * np.exp(-0.5 * distances2[covered]), 0.99))
            all_splats.append(splats.astype(np.int32))
    pixels, alphas, splats = np.concatenate(all_pixels), np.concatenate(all_alphas), np.concatenate(all_splats)
    del all_pixels, all_alphas, all_splats

    # the splats are sorted from the farthest to the nearest: the highest index comes first in a pixel
    nearest_first = np.lexsort((-splats, pixels))
    pixels, alphas, splats = pixels[nearest_first], alphas[nearest_first], splats[nearest_first]
    # the light of a splat that reaches the camera is its alpha times the transparency of the splats in front of it
    log_transparency = np.concatenate([[0.0], np.cumsum(np.log1p(-alphas))])
    starts = np.concatenate([[0], np.flatnonzero(pixels[1:] != pixels[:-1]) + 1])
    counts = np.diff(np.concatenate([starts, [len(pixels)]]))
    contributions = alphas * np.exp(log_transparency[:-1] - np.repeat(log_transparency[starts], counts))
    pixel_count = width * height
    coverage = np.bincount(pixels, contributions, minlength=pixel_count)
    rgb = (
        np.stack(
            [
                np.bincount(pixels, contributions * colors[splats, channel], minlength=pixel_count)
                for channel in range(3)
            ],
            axis=1,
        )
        / np.maximum(coverage, 1e-12)[:, None]
    )
    return np.concatenate([rgb, coverage[:, None]], axis=1).reshape(height, width, 4)


@np.errstate(over="ignore", invalid="ignore")
def _render_splats(point_cloud: "trimesh.PointCloud", width: int, height: int) -> "Image.Image":
    """Render a Gaussian splat file: every splat is a soft ellipse of its color, shape and opacity.

    pyrender can only draw them as points. It's an approximation of a real splat renderer, on the
    CPU and with the base color only, enough for a thumbnail. The splats are seen from the camera
    they were captured from if the file has one, or else from a three-quarter view of the bulk of
    the splats.
    """
    from PIL import Image as PILImage

    splats = _ply_element(point_cloud, "vertex") or {}
    positions = np.asarray(point_cloud.vertices, dtype=float)
    colors = np.clip(0.5 + SH_C0 * np.stack([splats[f"f_dc_{i}"] for i in range(3)], axis=-1), 0.0, 1.0)
    opacities = 1.0 / (1.0 + np.exp(-splats["opacity"].astype(float)))
    scales = np.exp(np.stack([splats[f"scale_{i}"] for i in range(3)], axis=-1).astype(float))
    rotations = np.stack([splats[f"rot_{i}"] for i in range(4)], axis=-1).astype(float)
    if len(positions) > MESH_THUMBNAIL_MAX_POINTS:
        subset = np.random.default_rng(0).choice(len(positions), MESH_THUMBNAIL_MAX_POINTS, replace=False)
        positions, colors, opacities = positions[subset], colors[subset], opacities[subset]
        scales, rotations = scales[subset], rotations[subset]
    # the values of a file can be anything: one that isn't finite would spread to the whole image and its limits
    is_valid = np.isfinite(np.column_stack([positions, colors, opacities, scales, rotations])).all(axis=1) & (
        np.abs(rotations).sum(axis=1) > 0
    )
    if not is_valid.any():
        raise ValueError("The 3D scene doesn't contain any valid splat.")
    positions, colors, opacities = positions[is_valid], colors[is_valid], opacities[is_valid]
    scales, rotations = scales[is_valid], rotations[is_valid]

    capture_camera = _ply_capture_camera(point_cloud)
    if capture_camera:
        world_to_camera, lens, image_width, image_height = capture_camera
        scale = min(width / image_width, height / image_height)
        lens = lens * [[scale], [scale], [1.0]]
        frame_width, frame_height = round(image_width * scale), round(image_height * scale)
    else:
        # the background of a captured scene surrounds it, and would hide it: only the splats around the
        # bulk of them are drawn, which also leaves out the stray ones that would shrink it to a speck
        low, high = np.percentile(positions, [10, 90], axis=0)
        margin = (high - low) * 0.1
        bulk = ((positions >= low - margin) & (positions <= high + margin)).all(axis=1)
        positions, colors, opacities = positions[bulk], colors[bulk], opacities[bulk]
        scales, rotations = scales[bulk], rotations[bulk]
        center, radius = (low + high) / 2, float(np.linalg.norm(high - low) / 2)
        elevation, azimuth = np.radians(30.0), np.radians(MESH_CAMERA_AZIMUTH_DEG)
        # splats are trained in the OpenCV convention, with y down: the camera is above them at -y
        direction = np.array(
            [np.cos(elevation) * np.cos(azimuth), -np.sin(elevation), np.cos(elevation) * np.sin(azimuth)]
        )
        forward = -direction
        right = np.cross(forward, [0.0, -1.0, 0.0])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(forward, right), forward])
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = -rotation @ (center + direction * radius * 2.2)
        focal = height / (2 * np.tan(np.radians(25.0)))
        lens = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
        frame_width, frame_height = width, height

    camera_positions = positions @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    in_front = camera_positions[:, 2] > 1e-6
    if not in_front.any():
        raise ValueError("The 3D scene doesn't contain any splat in front of the camera.")
    camera_axes = world_to_camera[:3, :3] @ _rotation_matrices(rotations[in_front]) * scales[in_front][:, None, :]
    pixels_rgba = _draw_splats(
        camera_positions[in_front], camera_axes, colors[in_front], opacities[in_front], lens, frame_width, frame_height
    )
    image = PILImage.fromarray(np.round(np.clip(pixels_rgba, 0, 1) * 255).astype(np.uint8), mode="RGBA")
    if capture_camera:
        # the photo fills the frame: it's not cropped to the scene, only centered
        frame = PILImage.new("RGBA", (width, height), (0, 0, 0, 0))
        frame.paste(image, ((width - frame_width) // 2, (height - frame_height) // 2))
        return frame
    return _fit_to_frame(image, width, height)


# The largest side of a texture in a thumbnail: the 3D files can have 8192x8192 textures, which cost about 1 GiB
# to render, and look the same as 1024x1024 ones in a 800x600 image
MESH_THUMBNAIL_MAX_TEXTURE_SIZE = 1024
# The textures of the trimesh materials that pyrender renders (see pyrender.Mesh.from_trimesh)
MESH_TEXTURE_FIELDS = (
    "baseColorTexture",
    "metallicRoughnessTexture",
    "normalTexture",
    "emissiveTexture",
    "occlusionTexture",
    "image",
)


def _shrink_textures(mesh: "trimesh.Trimesh") -> None:
    """Shrink, in place, the textures larger than MESH_THUMBNAIL_MAX_TEXTURE_SIZE, keeping their aspect ratio."""
    from PIL import Image as PILImage

    material = getattr(mesh.visual, "material", None)
    for field in MESH_TEXTURE_FIELDS:
        texture = getattr(material, field, None)
        if isinstance(texture, PILImage.Image):
            # it does nothing to a texture already small enough, like one shared by several geometries. Without
            # reducing_gap=None, Pillow's faster reduction step fails on the 16-bit images.
            texture.thumbnail((MESH_THUMBNAIL_MAX_TEXTURE_SIZE, MESH_THUMBNAIL_MAX_TEXTURE_SIZE), reducing_gap=None)


def _apply_normal_scale(material: Any, scale: float) -> None:
    """Bake glTF's normal scale into pyrender's RGB copy, since materials can share the original image."""
    if scale == 1 or material.normalTexture is None:
        return
    if scale == 0:
        material.normalTexture = None
        return

    # pyrender normalizes the decoded vector. Scale X and Y around the encoded zero, dividing
    # all three axes equally for strengths above one to avoid clipping.
    factors = np.array([scale, scale, 1.0]) / max(1, abs(scale))
    table = np.rint((np.arange(256)[:, None] - 127.5) * factors + 127.5).astype(np.uint8)
    rgb = material.normalTexture.source
    rgb[:] = table[rgb, np.arange(3)]


def _apply_occlusion_strength(material: Any, strength: float) -> None:
    """Blend pyrender's red-channel copy toward white (no occlusion) as defined by glTF."""
    if strength == 1 or material.occlusionTexture is None:
        return
    table = np.rint(255 + strength * (np.arange(256) - 255)).astype(np.uint8)
    red = material.occlusionTexture.source
    red[...] = table[red]


def _render_trimesh_scene_to_png(
    trimesh_scene: "trimesh.Scene",
    output_buffer: BytesIO,
    width: int = MESH_THUMBNAIL_WIDTH,
    height: int = MESH_THUMBNAIL_HEIGHT,
    lighting: MeshLighting = DEFAULT_MESH_LIGHTING,
) -> None:
    """
    Converts a trimesh Scene to pyrender, applies the camera heuristic,
    and saves the output to a transparent PNG image.

    It needs a headless OpenGL context: pyrender uses EGL or OSMesa, depending on the
    PYOPENGL_PLATFORM environment variable ("egl" or "osmesa"). Only EGL gives an alpha channel, so
    the background is transparent with it, and opaque black with OSMesa.
    """
    # pyrender needs an offscreen OpenGL context, and falls back to pyglet (which needs a display, so
    # it fails on a server) unless the platform is set: default to EGL, the only one that gives an
    # alpha channel, unless the deployment already chose another one (e.g "osmesa"). It must be set
    # before pyrender is imported, as PyOpenGL reads it when it's imported.
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    import numpy as np
    import pyrender
    import trimesh
    from PIL import Image as PILImage

    geometries_to_render = list(trimesh_scene.geometry.values())
    if (
        len(geometries_to_render) == 1
        and isinstance(geometries_to_render[0], trimesh.PointCloud)
        and SPLAT_FIELDS <= set(_ply_element(geometries_to_render[0], "vertex") or {})
    ):
        splats_image = _render_splats(
            geometries_to_render[0], width // MESH_THUMBNAIL_SPLAT_DOWNSCALE, height // MESH_THUMBNAIL_SPLAT_DOWNSCALE
        )
        splats_image.resize((width, height), PILImage.Resampling.LANCZOS).save(output_buffer, "PNG")
        return

    # pyrender formats the textures with its own format_texture_source, which refuses some of the
    # textures trimesh extracts from a 3D file (see _robust_format_texture_source)
    _patch_pyrender_texture_formatting()

    # 1. Convert trimesh.Scene to pyrender.Scene
    instances = Counter(trimesh_scene.graph[node][1] for node in trimesh_scene.graph.nodes_geometry)
    total_points = sum(
        len(geom.vertices) * instances[name]
        for name, geom in trimesh_scene.geometry.items()
        if isinstance(geom, trimesh.PointCloud)
    )
    points_ratio = min(1.0, MESH_THUMBNAIL_MAX_POINTS / max(total_points, 1))
    geometries: dict[Hashable, Any] = {}
    color_textures: dict[int, Any] = {}
    for name, geom in trimesh_scene.geometry.items():
        try:
            if isinstance(geom, trimesh.PointCloud):
                geometries[name] = _point_cloud_to_pyrender(geom, max(1, int(len(geom.vertices) * points_ratio)))
            elif isinstance(geom, trimesh.Trimesh):  # pyrender doesn't draw the paths (lines and curves)
                _shrink_textures(geom)
                visual = geom.visual
                if isinstance(visual, trimesh.visual.TextureVisuals) and (visual.uv is None or len(visual.uv) == 0):
                    # the shader reads the textures at the texture coordinates: it doesn't compile without them
                    geom.visual = trimesh.visual.ColorVisuals(geom, vertex_colors=visual.material.main_color)
                mesh = pyrender.Mesh.from_trimesh(geom)
                if isinstance(visual, trimesh.visual.TextureVisuals):
                    # Read from the original material because trimesh drops custom attributes on copy.
                    material = mesh.primitives[0].material
                    _apply_normal_scale(material, getattr(visual.material, "normal_scale", 1))
                    _apply_occlusion_strength(material, getattr(visual.material, "occlusion_strength", 1))
                    if material.baseColorTexture is not None:
                        # Load an image once: hundreds of geometries can share it, at 5 MB per copy.
                        image = getattr(visual.material, "baseColorTexture", None) or visual.material.image
                        material.baseColorTexture = color_textures.setdefault(id(image), material.baseColorTexture)
                geometries[name] = mesh
        except MemoryError:
            # without its largest geometry, the thumbnail would show another object than the one of the file
            raise
        except Exception:
            # a geometry we cannot render must not prevent us from rendering the rest of the scene
            logger.warning(f"Skipping the geometry {name} while rendering a 3D thumbnail.", exc_info=True)
    if not geometries:
        raise ValueError("The 3D scene doesn't contain any renderable geometry.")

    # create the pyrender scene object
    pyrender_scene = pyrender.Scene(ambient_light=[lighting.ambient] * 3)

    # add every node with a renderable geometry to the pyrender scene
    for node in trimesh_scene.graph.nodes_geometry:
        pose, geom_name = trimesh_scene.graph[node]
        if geom_name in geometries:
            pyrender_scene.add(geometries[geom_name], pose=pose)

    # 2. Set background color to fully transparent [R, G, B, Alpha]
    pyrender_scene.bg_color = np.array([0.0, 0.0, 0.0, 0.0])  # 0.0 alpha means transparent

    # 3. Configure the orthographic camera
    aspect_ratio = float(width) / float(height)

    # Compute heuristic camera pose
    camera_pose, half_size, znear, zfar = _compute_scene_camera_pose(trimesh_scene)

    camera = pyrender.OrthographicCamera(xmag=half_size * aspect_ratio, ymag=half_size, znear=znear, zfar=zfar)
    pyrender_scene.add(camera, pose=camera_pose)

    # 4. Add the key, fill and rim lights
    for direction, intensity in lighting.lights:
        world_direction = camera_pose[:3, :3] @ np.array(direction)
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=intensity)
        pyrender_scene.add(light, pose=_pose_looking_along(world_direction, camera_pose[:3, 3]))

    # 5. Initialize the offscreen renderer: an OpenGL context, and the pyrender renderer which uses
    # it. They are not managed by pyrender's OffscreenRenderer, as deleting it would terminate the
    # EGL display shared by the whole process (see _delete_pyrender_platform).
    viewport_width = width * MESH_THUMBNAIL_SUPERSAMPLING
    viewport_height = height * MESH_THUMBNAIL_SUPERSAMPLING
    platform = _create_pyrender_platform(viewport_width, viewport_height)
    try:
        platform.init_context()
        platform.make_current()
        renderer = pyrender.Renderer(
            viewport_width=viewport_width, viewport_height=viewport_height, point_size=MESH_THUMBNAIL_POINT_SIZE
        )
        try:
            # Render the scene. The RGBA flag asks for the alpha channel: without it, pyrender always
            # returns an RGB image, and the background cannot be transparent.
            flags = pyrender.RenderFlags.RGBA
            if platform.supports_framebuffers():
                # EGL renders to an offscreen framebuffer, and returns the color and depth buffers
                color_image, depth = renderer.render(pyrender_scene, flags=flags | pyrender.RenderFlags.OFFSCREEN)
                if lighting.creases:
                    # pyrender returns the depth of a perspective camera: get the one of our orthographic camera
                    with np.errstate(divide="ignore"):
                        depth = np.where(depth > 0, (zfar - znear * zfar / depth) / (zfar - znear), np.inf)
                    depth = depth * (zfar - znear)
                    color_image = _shade_creases(color_image, depth, 2 * half_size / viewport_height, lighting.creases)
            else:
                # OSMesa renders to the buffer attached to its context, which is read afterwards
                renderer.render(pyrender_scene, flags=flags)
                color_image = renderer.read_color_buf()

            # Save the image using Pillow as RGBA. Some platforms (e.g OSMesa) return an RGB image even
            # with the RGBA flag: in that case the background is opaque, and only the colors are kept.
            if color_image.shape[2] == 3:
                img = PILImage.fromarray(color_image).convert("RGBA")
                img = img.resize((width, height), PILImage.Resampling.LANCZOS)
            else:
                img = _fit_to_frame(PILImage.fromarray(color_image, mode="RGBA"), width, height)

            img.save(output_buffer, "PNG")

        finally:
            # the failures of the cleanup must not fail a render which succeeded: the thumbnail is
            # already in the buffer, and a leaked OpenGL resource is freed with the context anyway
            try:
                renderer.delete()
            except Exception:
                logger.warning("Could not delete the OpenGL resources used to render a 3D thumbnail.", exc_info=True)
    finally:
        _delete_pyrender_platform(platform)


def render_mesh(
    load_mesh: Callable[[], "trimesh.Scene"],
    lighting: MeshLighting = DEFAULT_MESH_LIGHTING,
) -> bytes:
    """Load a 3D scene and render it to a PNG image, then return the memory of the render to the OS."""
    thumbnail_buffer = BytesIO()
    try:
        _render_trimesh_scene_to_png(load_mesh(), thumbnail_buffer, lighting=lighting)
    except BaseException as err:
        # the traceback holds the frames of the failed render, with the scene: else it outlives the trim
        traceback.clear_frames(err.__traceback__)
        raise
    finally:
        # The meshes of a render stay in reference cycles (PyOpenGL keeps the traceback of the EGL library
        # it fails to load, with the render frame), and the garbage collector seldom runs during renders.
        # Freed, their memory stays in glibc's arenas: about 600 MiB per mesh, 6.7 GiB after a /rows
        # request of 100 meshes, until the worker is killed for memory.
        gc.collect()
        if _MALLOC_TRIM is not None:
            _MALLOC_TRIM(0)
    return thumbnail_buffer.getvalue()


@cache
def _placeholder_thumbnail() -> bytes:
    """Draw the outline of a cube, in a gray that is visible in the light and dark modes."""
    from PIL import Image as PILImage
    from PIL import ImageDraw

    image = PILImage.new("RGBA", (MESH_THUMBNAIL_WIDTH, MESH_THUMBNAIL_HEIGHT))
    draw = ImageDraw.Draw(image)
    x, y, w, h = MESH_THUMBNAIL_WIDTH // 2, MESH_THUMBNAIL_HEIGHT // 2, 156, 90
    outline = [(x, y - 2 * h), (x + w, y - h), (x + w, y + h), (x, y + 2 * h), (x - w, y + h), (x - w, y - h)]
    draw.line([*outline, *outline[:2]], fill=(128, 128, 128, 255), width=20, joint="curve")
    for corner in (outline[1], outline[3], outline[5]):
        draw.line([(x, y), corner], fill=(128, 128, 128, 255), width=20)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


@contextmanager
def _mesh_render_turn(deadline: Optional[float]) -> Iterator[None]:
    """Wait for the turn to render a mesh (see MESH_RENDER_LOCK), until the deadline."""
    # -1 waits without a limit
    timeout = -1 if deadline is None else max(deadline - time.monotonic(), 0)
    if timeout == 0 or not MESH_RENDER_LOCK.acquire(timeout=timeout):
        raise MeshRenderError("no time left to render it in this request")
    try:
        yield
    finally:
        MESH_RENDER_LOCK.release()


def create_mesh_thumbnail(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    filename: str,
    render_thumbnail: Callable[[], bytes],
    storage_client: "StorageClient",
    mesh_render_deadline: Optional[float] = None,
) -> ImageSource:
    """Render a 3D scene to a PNG image, and store it on the assets storage.

    The image is not resized to a thumbnail size: it's rendered at the requested size, so that the
    edges stay sharp. The scene is loaded only if the thumbnail is not stored yet.

    If the renderer raises a MeshRenderError, or if the render cannot start before the deadline (a value of
    time.monotonic()), the image is a placeholder: the cell still has the URL of its 3D file. Its name is
    different, so the next request tries to render the thumbnail again.
    """

    def get_object_path(thumbnail_filename: str) -> str:
        return storage_client.generate_object_path(
            dataset=dataset,
            revision=DATASET_GIT_REVISION_PLACEHOLDER,
            config=config,
            split=split,
            row_idx=row_idx,
            column=column,
            filename=thumbnail_filename,
        )

    thumbnail_object_path = get_object_path(f"{filename}.png")
    thumbnail_storage_path = replace_dataset_git_revision_placeholder(thumbnail_object_path, revision=revision)
    if storage_client.overwrite or not storage_client.exists(thumbnail_storage_path):
        try:
            with _mesh_render_turn(mesh_render_deadline):
                thumbnail = render_thumbnail()
        except MeshRenderError as err:
            logger.warning(f"No thumbnail for the mesh of {dataset}, {config}, {split}, row {row_idx}: {err}")
            thumbnail = _placeholder_thumbnail()
            thumbnail_object_path = get_object_path(f"{filename}.placeholder.png")
            thumbnail_storage_path = replace_dataset_git_revision_placeholder(thumbnail_object_path, revision=revision)
        storage_client.write_file(thumbnail_storage_path, thumbnail)

    return ImageSource(
        src=storage_client.get_url(thumbnail_object_path, revision=revision),
        height=MESH_THUMBNAIL_HEIGHT,
        width=MESH_THUMBNAIL_WIDTH,
    )


def create_mesh_file(
    dataset: str,
    revision: str,
    config: str,
    split: str,
    row_idx: int,
    column: str,
    filename: str,
    mesh_bytes: bytes,
    render_thumbnail: Callable[[], bytes],
    storage_client: "StorageClient",
    mesh_render_deadline: Optional[float] = None,
) -> MeshSource:
    """Store a mesh cell on the assets storage: the mesh file, and a rendered thumbnail of it.

    The mesh file is stored as well, and not only the thumbnail: the viewers fetch the 3D file to
    display it, to download it, or to rotate it. A cell whose mesh is already available at its own
    URL does not go through this function: only its thumbnail is created (see create_mesh_thumbnail).
    """
    mesh_object_path = storage_client.generate_object_path(
        dataset=dataset,
        revision=DATASET_GIT_REVISION_PLACEHOLDER,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=filename,
    )
    mesh_storage_path = replace_dataset_git_revision_placeholder(mesh_object_path, revision=revision)
    if storage_client.overwrite or not storage_client.exists(mesh_storage_path):
        storage_client.write_file(mesh_storage_path, mesh_bytes)
    thumbnail = create_mesh_thumbnail(
        dataset=dataset,
        revision=revision,
        config=config,
        split=split,
        row_idx=row_idx,
        column=column,
        filename=filename,
        render_thumbnail=render_thumbnail,
        storage_client=storage_client,
        mesh_render_deadline=mesh_render_deadline,
    )

    return MeshSource(
        src=storage_client.get_url(mesh_object_path, revision=revision),
        size_bytes=len(mesh_bytes),
        thumbnail=thumbnail,
    )
