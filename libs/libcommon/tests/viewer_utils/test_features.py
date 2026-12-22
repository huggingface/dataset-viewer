# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import json
import os
import re
import time
import zipfile
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from threading import Barrier
from typing import Any, Optional
from unittest.mock import Mock, patch
from urllib import parse

import boto3
import numpy as np
import pytest
import trimesh
from aiobotocore.response import StreamingBody
from datasets import Image as ImageFeature
from datasets import Mesh, Value
from datasets.table import embed_table_storage
from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath
from moto import mock_aws
from PIL import Image
from pxr import Sdf, UsdUtils
from urllib3._collections import HTTPHeaderDict

from libcommon.config import S3Config
from libcommon.storage_client import StorageClient
from libcommon.url_preparator import URLPreparator
from libcommon.viewer_utils import usd_renderer
from libcommon.viewer_utils.asset import (
    MESH_RENDER_LOCK,
    MESH_THUMBNAIL_HEIGHT,
    MESH_THUMBNAIL_WIDTH,
    MeshRenderError,
    _render_trimesh_scene_to_png,
    create_mesh_thumbnail,
    render_mesh,
)
from libcommon.viewer_utils.features import (
    MESH_FILE_TYPE_ERROR,
    _infer_mesh_file_type,
    _load_sog,
    get_cell_value,
    infer_audio_file_extension,
    to_features_list,
)
from libcommon.viewer_utils.usd import _add_textures, _missing_textures, load_usd_scene

from ..constants import (
    ASSETS_BASE_URL,
    CI_HUB_ENDPOINT,
    DATASETS_NAMES,
    DEFAULT_COLUMN_NAME,
    DEFAULT_CONFIG,
    DEFAULT_REVISION,
    DEFAULT_ROW_IDX,
    DEFAULT_SPLIT,
)
from ..mesh_rendering import ensure_mesh_rendering
from ..types import DatasetFixture


def assert_output_has_valid_files(value: Any, storage_client: StorageClient) -> None:
    if isinstance(value, list):
        for item in value:
            assert_output_has_valid_files(item, storage_client=storage_client)
    elif isinstance(value, dict):
        if "src" in value and isinstance(value["src"], str) and value["src"].startswith(storage_client.base_url):
            path = Path(
                storage_client.get_full_path(
                    value["src"][len(storage_client.base_url) + 1 :],  # noqa: E203
                )
            )
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0


@pytest.mark.parametrize("dataset_name", DATASETS_NAMES)
def test_get_cell_value_value(
    storage_client_with_url_preparator: StorageClient,
    datasets_fixtures: Mapping[str, DatasetFixture],
    dataset_name: str,
) -> None:
    dataset_fixture = datasets_fixtures[dataset_name]
    dataset = dataset_fixture.dataset
    feature = dataset.features[DEFAULT_COLUMN_NAME]
    dataset = dataset.with_format("arrow").map(embed_table_storage)
    cell = dataset[DEFAULT_ROW_IDX].to_pydict()[DEFAULT_COLUMN_NAME][DEFAULT_ROW_IDX]

    expected_cell = dataset_fixture.expected_cell
    value = get_cell_value(
        dataset=dataset_name,
        revision=DEFAULT_REVISION,
        config=DEFAULT_CONFIG,
        split=DEFAULT_SPLIT,
        row_idx=DEFAULT_ROW_IDX,
        cell=cell,
        featureName=DEFAULT_COLUMN_NAME,
        fieldType=feature,
        storage_client=storage_client_with_url_preparator,
        hf_endpoint=CI_HUB_ENDPOINT,
        hf_token=None,
    )
    assert value == expected_cell
    assert_output_has_valid_files(expected_cell, storage_client=storage_client_with_url_preparator)


to_features_list


@pytest.mark.parametrize("dataset_name", DATASETS_NAMES)
def test_to_features_list(
    datasets_fixtures: Mapping[str, DatasetFixture],
    dataset_name: str,
) -> None:
    datasets_fixture = datasets_fixtures[dataset_name]
    dataset = datasets_fixture.dataset
    value = to_features_list(dataset.features)
    assert len(value) == 1
    first_feature = value[0]
    assert first_feature["feature_idx"] == 0
    assert first_feature["name"] == DEFAULT_COLUMN_NAME
    assert first_feature["type"] == datasets_fixture.expected_feature_type


# specific test created for https://github.com/huggingface/dataset-viewer/issues/2045
# which is reproduced only when using s3 for fsspec
# skipped bc of `AttributeError: 'coroutine' object has no attribute 'items'` during s3fs `_error_wrapper`
@pytest.mark.skip
def test_ogg_audio_with_s3(
    datasets_fixtures: Mapping[str, DatasetFixture],
) -> None:
    dataset_name = "audio_ogg"
    dataset_fixture = datasets_fixtures[dataset_name]
    dataset = dataset_fixture.dataset
    dataset = dataset.with_format("arrow").map(embed_table_storage)
    feature = dataset.features[DEFAULT_COLUMN_NAME]
    bucket_name = "bucket"
    with mock_aws():
        conn = boto3.resource("s3", region_name="us-east-1")
        conn.create_bucket(Bucket=bucket_name)

        # patch _validate to avoid calling self._fs.ls because of known issue in aiotbotocore
        # at https://github.com/aio-libs/aiobotocore/blob/master/aiobotocore/endpoint.py#L47
        with patch("libcommon.storage_client.StorageClient._validate", return_value=None):
            storage_client = StorageClient(
                protocol="s3",
                storage_root=f"{bucket_name}/not-important",
                base_url=ASSETS_BASE_URL,
                overwrite=True,
                s3_config=S3Config(
                    access_key_id="fake_access_key_id",
                    secret_access_key="fake_secret_access_key",
                    region_name="us-east-1",
                ),
                url_preparator=URLPreparator(
                    url_signer=None, hf_endpoint=CI_HUB_ENDPOINT, assets_base_url=ASSETS_BASE_URL
                ),
            )

        # patch aiobotocore.endpoint.convert_to_response_dict  because of known issue in aiotbotocore
        # at https://github.com/aio-libs/aiobotocore/blob/master/aiobotocore/endpoint.py#L47
        # see https://github.com/getmoto/moto/issues/6836 and https://github.com/aio-libs/aiobotocore/issues/755
        # copied from https://github.com/aio-libs/aiobotocore/blob/master/aiobotocore/endpoint.py#L23
        async def convert_to_response_dict(http_response, operation_model):  # type: ignore
            response_dict = {
                "headers": HTTPHeaderDict({}),
                "status_code": http_response.status_code,
                "context": {
                    "operation_name": operation_model.name,
                },
            }
            if response_dict["status_code"] >= 300:
                response_dict["body"] = await http_response.content
            elif operation_model.has_event_stream_output:
                response_dict["body"] = http_response.raw
            elif operation_model.has_streaming_output:
                length = response_dict["headers"].get("content-length")
                response_dict["body"] = StreamingBody(http_response.raw, length)
            else:
                response_dict["body"] = http_response.content
            return response_dict

        with patch("aiobotocore.endpoint.convert_to_response_dict", side_effect=convert_to_response_dict):
            value = get_cell_value(
                dataset=dataset_name,
                revision=DEFAULT_REVISION,
                config=DEFAULT_CONFIG,
                split=DEFAULT_SPLIT,
                row_idx=DEFAULT_ROW_IDX,
                cell=dataset[DEFAULT_ROW_IDX][DEFAULT_COLUMN_NAME].to_pylist()[0],
                featureName=DEFAULT_COLUMN_NAME,
                fieldType=feature,
                storage_client=storage_client,
                hf_endpoint=CI_HUB_ENDPOINT,
                hf_token=None,
            )
            assert value == dataset_fixture.expected_cell


@pytest.mark.parametrize(
    "audio_file_name,expected_audio_file_extension",
    [("test_audio_44100.wav", ".wav"), ("test_audio_16000.mp3", ".mp3")],
)
def test_infer_audio_file_extension(
    audio_file_name: str, expected_audio_file_extension: str, shared_datadir: Path
) -> None:
    audio_file_bytes = (shared_datadir / audio_file_name).read_bytes()
    audio_file_extension = infer_audio_file_extension(audio_file_bytes)
    assert audio_file_extension == expected_audio_file_extension


def test_get_cell_value_skips_the_struct_fields_missing_from_the_features(
    storage_client_with_url_preparator: StorageClient,
) -> None:
    value = get_cell_value(
        dataset="struct-with-more-fields",
        revision=DEFAULT_REVISION,
        config=DEFAULT_CONFIG,
        split=DEFAULT_SPLIT,
        row_idx=DEFAULT_ROW_IDX,
        cell={"label": "cat", "ground_truth_path": "a/b.png"},
        featureName=DEFAULT_COLUMN_NAME,
        fieldType={"label": Value("string")},
        storage_client=storage_client_with_url_preparator,
        hf_endpoint=CI_HUB_ENDPOINT,
        hf_token=None,
    )
    assert value == {"label": "cat"}


def test_get_image_cell_value_with_int32_image(storage_client_with_url_preparator: StorageClient) -> None:
    """A mode I (int32) image, as a TIFF of a dataset gives it, is stored as a 16-bit PNG."""
    buffer = BytesIO()
    Image.fromarray(np.array([[0, 70_000], [-5, 300]], dtype=np.int32)).save(buffer, format="TIFF")
    dataset = "image-int32"
    value = get_cell_value(
        dataset=dataset,
        revision=DEFAULT_REVISION,
        config=DEFAULT_CONFIG,
        split=DEFAULT_SPLIT,
        row_idx=DEFAULT_ROW_IDX,
        cell={"path": None, "bytes": buffer.getvalue()},
        featureName=DEFAULT_COLUMN_NAME,
        fieldType=ImageFeature(),
        storage_client=storage_client_with_url_preparator,
        hf_endpoint=CI_HUB_ENDPOINT,
        hf_token=None,
    )
    asset_path = (
        f"{dataset}/--/{DEFAULT_REVISION}/--/{DEFAULT_CONFIG}/{DEFAULT_SPLIT}/{DEFAULT_ROW_IDX}/{DEFAULT_COLUMN_NAME}"
    )
    assert value == {"src": f"{ASSETS_BASE_URL}/{asset_path}/image.png", "height": 2, "width": 2}
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(f"{asset_path}/image.png"), "rb"
    ) as file:
        png = Image.open(file)
        assert png.format == "PNG"
        assert list(png.getdata()) == [0, 65535, 0, 300]


# --- 3D meshes ---

# a scene with four geometries and textured materials, used to render the thumbnails of the tests below
PATH_TO_MESH_GLB = Path(__file__).resolve().parent.parent / "fixtures" / "data" / "test_mesh.glb"
MESH_DATASET = "datasets-owner/datasets-name"


def mesh_asset_path(row_idx: int) -> str:
    """Where the assets of a row of the Mesh column of MESH_DATASET are stored."""
    return (
        f"{parse.quote(MESH_DATASET)}/--/{DEFAULT_REVISION}/--/{DEFAULT_CONFIG}/{DEFAULT_SPLIT}"
        f"/{row_idx}/{DEFAULT_COLUMN_NAME}"
    )


class FakeHfFile(BytesIO):
    """A file of the Hub, as `HfFileSystem` opens it: it knows its size, as the real one does."""

    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.size = len(payload)


def get_mesh_cell_value(
    cell: Any,
    storage_client: StorageClient,
    row_idx: int = DEFAULT_ROW_IDX,
    hf_token: Optional[str] = None,
    mesh_render_deadline: Optional[float] = None,
) -> Any:
    """Prepare a cell of a Mesh column, like the first-rows endpoint does."""
    return get_cell_value(
        dataset=MESH_DATASET,
        revision=DEFAULT_REVISION,
        config=DEFAULT_CONFIG,
        split=DEFAULT_SPLIT,
        row_idx=row_idx,
        cell=cell,
        featureName=DEFAULT_COLUMN_NAME,
        fieldType=Mesh(),
        storage_client=storage_client,
        hf_endpoint=CI_HUB_ENDPOINT,
        hf_token=hf_token,
        mesh_render_deadline=mesh_render_deadline,
    )


@pytest.mark.parametrize(
    "path,expected_file_type",
    [
        ("mesh.glb", "glb"),
        ("MESH.GLB", "glb"),
        ("dir/mesh.ply", "ply"),
        ("mesh.stl", "stl"),
        ("mesh.obj", "obj"),
        ("dir/asset.USDC", "usdc"),
        ("splats.sog", "sog"),
        # the path of a file inside an archive, or of a file of the Hub, is chained with "::"
        ("mesh.glb::archive.zip", "glb"),
        # the query string of an URL is not part of the extension
        ("https://host/mesh.ply?X-Amz-Signature=abcdef", "ply"),
        # the unsupported types, and the missing ones
        (None, None),
        ("mesh", None),
        ("mesh.txt", None),
        ("mesh.fbbx", None),
    ],
    ids=[
        "glb",
        "GLB",
        "ply",
        "stl",
        "obj",
        "usd",
        "sog",
        "file of an archive",
        "url with query",
        "no path",
        "no extension",
        "txt",
        "unsupported extension",
    ],
)
def test_infer_mesh_file_type(path: Optional[str], expected_file_type: Optional[str]) -> None:
    assert _infer_mesh_file_type(path) == expected_file_type


def test_get_mesh_cell_value_with_bytes(storage_client_with_url_preparator: StorageClient) -> None:
    """The mesh bytes of a cell are stored, with a rendered thumbnail of the 3D scene."""
    ensure_mesh_rendering()
    asset_path = mesh_asset_path(1)
    mesh_bytes = trimesh.load(PATH_TO_MESH_GLB).export(file_type="glb")  # type: ignore
    assert isinstance(mesh_bytes, bytes)
    value = get_mesh_cell_value({"path": "mesh.glb", "bytes": mesh_bytes}, storage_client_with_url_preparator, 1)
    assert value == {
        "src": f"{ASSETS_BASE_URL}/{asset_path}/mesh.glb",
        "size_bytes": len(mesh_bytes),
        "thumbnail": {
            "src": f"{ASSETS_BASE_URL}/{asset_path}/mesh.glb.png",
            "height": MESH_THUMBNAIL_HEIGHT,
            "width": MESH_THUMBNAIL_WIDTH,
        },
    }
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    # the mesh file is stored as-is: it's the one the viewers fetch to draw the 3D scene
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(f"{asset_path}/mesh.glb"), "rb"
    ) as file:
        assert file.read() == mesh_bytes


def render_glb_thumbnail(glb: bytes, storage_client: StorageClient) -> np.ndarray:
    get_mesh_cell_value({"path": "mesh.glb", "bytes": glb}, storage_client)
    path = storage_client.get_full_path(f"{mesh_asset_path(DEFAULT_ROW_IDX)}/mesh.glb.png")
    return np.array(Image.open(path))


def test_mesh_thumbnail_respects_occlusion_texture_settings(
    storage_client_with_url_preparator: StorageClient,
) -> None:
    ensure_mesh_rendering()

    def render(tex_coord: Optional[int], strength: Optional[float] = None, red: int = 55) -> np.ndarray:
        box = trimesh.creation.box()
        material = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
            occlusionTexture=Image.new("RGB", (2, 2), (red, 0, 0)),
        )
        box.visual = trimesh.visual.TextureVisuals(uv=box.vertices[:, :2] + 0.5, material=material)  # type: ignore[no-untyped-call]

        def set_occlusion(tree: dict[str, Any]) -> None:
            spec = tree["materials"][0]
            if tex_coord is None:
                del spec["occlusionTexture"]
            else:
                attributes = tree["meshes"][0]["primitives"][0]["attributes"]
                attributes["TEXCOORD_1"] = attributes["TEXCOORD_0"]
                spec["occlusionTexture"]["texCoord"] = tex_coord
                if strength is not None:
                    spec["occlusionTexture"]["strength"] = strength

        glb = trimesh.exchange.gltf.export_glb(box.scene(), tree_postprocessor=set_occlusion)  # type: ignore[no-untyped-call]
        return render_glb_thumbnail(glb, storage_client_with_url_preparator)

    unshaded = render(None)
    np.testing.assert_array_equal(render(1), unshaded)
    np.testing.assert_array_equal(render(0, strength=0), unshaded)
    # At 84% strength the occlusion value is 255 + 0.84 * (55 - 255) = 87.
    np.testing.assert_array_equal(render(0, strength=0.84), render(0, red=87))
    assert not np.array_equal(render(0), unshaded)


def test_mesh_thumbnail_respects_normal_texture_scale(storage_client_with_url_preparator: StorageClient) -> None:
    """A scaled GLB normal map should render like the same slope baked into its red and green channels."""
    ensure_mesh_rendering()

    def render(color: tuple[int, int, int], scale: float) -> np.ndarray:
        plane = trimesh.Trimesh(
            vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            faces=[[0, 1, 2], [0, 2, 3]],
        )
        plane.visual = trimesh.visual.TextureVisuals(  # type: ignore[no-untyped-call]
            uv=plane.vertices[:, :2],
            material=trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
                normalTexture=Image.new("RGB", (2, 2), color), doubleSided=True
            ),
        )

        def set_scale(tree: dict[str, Any]) -> None:
            tree["materials"][0]["normalTexture"]["scale"] = scale

        glb = trimesh.exchange.gltf.export_glb(plane.scene(), tree_postprocessor=set_scale)  # type: ignore[no-untyped-call]
        return render_glb_thumbnail(glb, storage_client_with_url_preparator)

    scaled = render((227, 28, 206), 0.2)
    np.testing.assert_array_equal(scaled, render((147, 108, 206), 1.0))
    assert not np.array_equal(scaled, render((227, 28, 206), 1.0))
    np.testing.assert_array_equal(render((255, 128, 128), 0), render((128, 128, 255), 0))


@pytest.mark.parametrize("path", [None, "mesh", "mesh.txt", "mesh.obj.bak"])
def test_get_mesh_cell_value_without_known_file_type(
    path: Optional[str], storage_client_with_url_preparator: StorageClient
) -> None:
    """The file type of the mesh bytes is read from the extension of the path: it's required."""
    with pytest.raises(ValueError, match=re.escape(MESH_FILE_TYPE_ERROR)):
        get_mesh_cell_value({"path": path, "bytes": b"not a mesh"}, storage_client_with_url_preparator)


def test_get_mesh_cell_value_with_bytes_only(storage_client_with_url_preparator: StorageClient) -> None:
    """Same reason: the bytes alone cannot tell which file type they contain."""
    with pytest.raises(ValueError, match=re.escape(MESH_FILE_TYPE_ERROR)):
        get_mesh_cell_value(b"not a mesh", storage_client_with_url_preparator)


def test_get_mesh_cell_value_with_local_path(storage_client_with_url_preparator: StorageClient) -> None:
    """A local path is skipped, as for the other media: the file cannot be fetched by the viewer."""
    cell = {"path": str(Path("path/of/the/mesh.glb")), "bytes": None}
    assert get_mesh_cell_value(cell, storage_client_with_url_preparator) is None


def test_get_mesh_cell_value_with_hf_path(storage_client_with_url_preparator: StorageClient) -> None:
    """A path of the dataset on the Hub is served from the Hub: only the thumbnail is stored."""
    ensure_mesh_rendering()
    asset_path = mesh_asset_path(2)
    mesh_bytes = PATH_TO_MESH_GLB.read_bytes()
    path = f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/data/mesh.glb"
    with patch("libcommon.viewer_utils.features.HfFileSystem") as HfFileSystem:
        HfFileSystem.return_value.open.return_value = FakeHfFile(mesh_bytes)
        HfFileSystem.return_value.size.return_value = len(mesh_bytes)
        value = get_mesh_cell_value(
            {"path": path, "bytes": None}, storage_client_with_url_preparator, row_idx=2, hf_token="api_token"
        )
        HfFileSystem.assert_called_once_with(endpoint=CI_HUB_ENDPOINT, token="api_token")
    assert value == {
        "src": f"{CI_HUB_ENDPOINT}/datasets/{MESH_DATASET}/resolve/{DEFAULT_REVISION}/data/mesh.glb",
        "size_bytes": len(mesh_bytes),
        "thumbnail": {
            "src": f"{ASSETS_BASE_URL}/{asset_path}/mesh.glb.png",
            "height": MESH_THUMBNAIL_HEIGHT,
            "width": MESH_THUMBNAIL_WIDTH,
        },
    }
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    # the 3D file is not stored, since the viewer fetches it from the Hub
    assert not storage_client_with_url_preparator.exists(f"{asset_path}/mesh.glb")


@pytest.mark.parametrize("on_the_hub", [True, False])
def test_get_mesh_cell_value_with_a_too_large_file(on_the_hub: bool, tmp_path: Path) -> None:
    """The thumbnail of a large mesh file takes several GiB to render: the cell is empty, and nothing is fetched."""
    storage_client = StorageClient(protocol="file", storage_root=str(tmp_path), base_url=ASSETS_BASE_URL)
    with (
        patch("libcommon.viewer_utils.features.MESH_MAX_FILE_SIZE", 1000),
        patch("libcommon.viewer_utils.features.HfFileSystem") as HfFileSystem,
        patch("libcommon.viewer_utils.asset._render_trimesh_scene_to_png") as render,
    ):
        HfFileSystem.return_value.size.return_value = 1001
        cell = (
            {"path": f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/data/mesh.glb", "bytes": None}
            if on_the_hub
            else {"path": "mesh.glb", "bytes": b"0" * 1001}
        )
        assert get_mesh_cell_value(cell, storage_client) is None
        HfFileSystem.return_value.open.assert_not_called()
        render.assert_not_called()
    assert not list(tmp_path.iterdir()), "nothing is stored"


def test_get_mesh_cell_value_with_path_of_other_dataset(storage_client_with_url_preparator: StorageClient) -> None:
    """Only the files of the dataset itself can be fetched and served: a path to another one is refused."""
    with patch("libcommon.viewer_utils.features.HfFileSystem") as HfFileSystem:
        with pytest.raises(ValueError, match="invalid path"):
            get_mesh_cell_value(
                {"path": f"hf://datasets/victim/private-dataset@{DEFAULT_REVISION}/mesh.glb", "bytes": None},
                storage_client_with_url_preparator,
            )
        HfFileSystem.assert_not_called()


@pytest.mark.parametrize("cell_type", ["trimesh", "scene"])
def test_get_mesh_cell_value_with_mesh_object(
    cell_type: str, storage_client_with_url_preparator: StorageClient
) -> None:
    """A cell which contains a decoded mesh, and not the bytes of a mesh file, is exported to glTF binary."""
    ensure_mesh_rendering()
    asset_path = mesh_asset_path(3)
    box = trimesh.creation.box()
    value = get_mesh_cell_value(
        box.scene() if cell_type == "scene" else box, storage_client_with_url_preparator, row_idx=3
    )
    assert value["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.glb"
    assert value["size_bytes"] > 0
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(f"{asset_path}/mesh.glb"), "rb"
    ) as file:
        mesh = trimesh.load(BytesIO(file.read()), file_type="glb")
        assert isinstance(mesh, trimesh.Scene)
        assert len(mesh.geometry) == 1, "the exported mesh loads back"


# Two red walls, 1 m wide, 0.5 m deep and 2 m high, Z up.
USD_TOWER = """#usda 1.0
(
    defaultPrim = "tower"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "tower" {
    def Mesh "walls" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [4, 4]
        int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 5, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 0, 2), (0, 0, 2), (1, 0.5, 0), (1, 0.5, 2)]
        rel material:binding = </tower/Red>
    }

    def Material "Red" {
        token outputs:surface.connect = </tower/Red/Surface.outputs:surface>

        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (1, 0, 0)
            float inputs:metallic = 0
            token outputs:surface
        }
    }
}
"""


def write_tower(path: Path) -> bytes:
    layer = Sdf.Layer.CreateAnonymous()
    layer.ImportFromString(USD_TOWER)
    target = path.with_suffix(".usdc") if path.suffix == ".usdz" else path
    layer.Export(str(target))
    if target.suffix != ".usda":
        assert target.read_bytes().startswith(b"PXR-USDC")
    if target != path:
        UsdUtils.CreateNewUsdzPackage(str(target), str(path))
    return path.read_bytes()


def test_load_usd_scene(tmp_path: Path) -> None:
    """The thumbnail is rendered from the USD file as a trimesh scene: Y up, with the color of its material."""
    path = tmp_path / "tower.usda"
    path.write_text(USD_TOWER)
    scene = load_usd_scene(str(path), local_dir=str(tmp_path))
    np.testing.assert_allclose(scene.extents, [1.0, 2.0, 0.5])
    (geometry,) = scene.geometry.values()
    assert list(geometry.visual.material.baseColorFactor[:3]) == [255, 0, 0]


def test_usd_thumbnail_materials(storage_client_with_url_preparator: StorageClient) -> None:
    """Untextured surfaces retain shading and respond to the authored material."""
    ensure_mesh_rendering()
    storage = storage_client_with_url_preparator

    def render(tower: str, row: int) -> np.ndarray:
        value = get_mesh_cell_value({"path": "tower.usda", "bytes": tower.encode()}, storage, row)
        pixels = thumbnail_pixels(value, storage)
        return pixels[pixels[:, :, 3] > 220, :3]

    fallback = render(USD_TOWER.replace("rel material:binding = </tower/Red>", ""), 0)
    dark, light = np.percentile(fallback, [5, 95])
    assert 40 < dark < light < 160 and light - dark > 10, "both walls are shaded mid-gray"

    red = render(USD_TOWER, 1)
    metal = render(USD_TOWER.replace("metallic = 0", "metallic = 1"), 2)
    assert abs(red[:, 0].mean() - metal[:, 0].mean()) > 10


@pytest.mark.parametrize("extension", ["usda", "usdc", "usd", "usdz"])
def test_get_mesh_cell_value_with_usd_bytes(
    extension: str, tmp_path: Path, storage_client_with_url_preparator: StorageClient
) -> None:
    """The viewer receives the original bytes, including binary layers and packages."""
    ensure_mesh_rendering()
    path = tmp_path / f"tower.{extension}"
    mesh_bytes = write_tower(path)
    asset_path = f"{mesh_asset_path(5)}/mesh.{extension}"
    value = get_mesh_cell_value({"path": path.name, "bytes": mesh_bytes}, storage_client_with_url_preparator, 5)
    assert value["src"] == f"{ASSETS_BASE_URL}/{asset_path}"
    assert value["thumbnail"]["src"] == f"{ASSETS_BASE_URL}/{asset_path}.png"
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(asset_path), "rb"
    ) as file:
        assert file.read() == mesh_bytes


def assert_mesh_has_placeholder(value: Any, storage_client: StorageClient, row_idx: int) -> None:
    """The cell keeps the URL of its file. The placeholder isn't stored as its thumbnail, which is tried again."""
    asset_path = mesh_asset_path(row_idx)
    assert value["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.usda"
    assert value["thumbnail"]["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.usda.placeholder.png"
    assert_output_has_valid_files(value, storage_client)
    assert not storage_client.exists(f"{asset_path}/mesh.usda.png")


USD_CLIPS = """#usda 1.0
def Xform "root" (clips = {
    dictionary default = {
        string templateAssetPath = "./clip.#.usda"
        double templateStartTime = 0
        double templateEndTime = 1000000000
        double templateStride = 1
    }
}) {}
"""
# Each level references the next one twice: 2^40 prims.
USD_REFERENCES = "#usda 1.0\n" + "\n".join(
    f"""def "L{level}" {{
    def "a" (prepend references = </L{level + 1}>) {{}}
    def "b" (prepend references = </L{level + 1}>) {{}}
}}"""
    for level in range(40)
)


@pytest.mark.parametrize(
    "row_idx,usd,reason",
    [
        (30, USD_CLIPS, "timed out"),
        (31, USD_REFERENCES, "timed out|stopped with exit code"),
        (32, "#usda 1.0", "ValueError: The USD file doesn't contain any visible mesh."),
        (33, "not a usd file", "ErrorException"),
    ],
    ids=["clips", "references", "empty", "invalid"],
)
def test_usd_renderer_failure_and_recovery(
    row_idx: int,
    usd: str,
    reason: str,
    storage_client_with_url_preparator: StorageClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A file that hangs, exhausts the memory or cannot be rendered only affects its cell."""
    ensure_mesh_rendering()
    storage = storage_client_with_url_preparator
    monkeypatch.setattr(usd_renderer, "USD_RENDER_TIMEOUT", 3)
    usd_renderer._close_renderer()
    tower = {"path": "tower.usda", "bytes": USD_TOWER.encode()}
    assert_output_has_valid_files(get_mesh_cell_value(tower, storage, 20), storage)
    renderer = usd_renderer._renderer
    assert renderer is not None
    get_mesh_cell_value(tower, storage, 21)
    assert usd_renderer._renderer is renderer, "the process is reused"

    value = get_mesh_cell_value({"path": "file.usda", "bytes": usd.encode()}, storage, row_idx)
    assert_mesh_has_placeholder(value, storage, row_idx)
    assert re.search(reason, caplog.text)
    assert renderer.process.returncode is not None

    value = get_mesh_cell_value(tower, storage, row_idx)
    assert value["thumbnail"]["src"].endswith("/mesh.usda.png")


def test_usd_is_rendered_again_if_a_reused_renderer_crashes(
    storage_client_with_url_preparator: StorageClient,
) -> None:
    """A renderer which has rendered other cells may miss memory: only a new one tells if the cell can be rendered."""
    ensure_mesh_rendering()
    storage = storage_client_with_url_preparator
    tower = {"path": "tower.usda", "bytes": USD_TOWER.encode()}
    request, crashes = usd_renderer._Renderer.request, 0

    def crash(renderer: Any, *args: Any) -> bytes:
        nonlocal crashes
        if crashes < max_crashes:
            crashes += 1
            renderer.process.kill()
            renderer.process.wait()
        return request(renderer, *args)

    usd_renderer._close_renderer()
    get_mesh_cell_value(tower, storage, 50)
    with patch.object(usd_renderer._Renderer, "request", crash):
        max_crashes = 1
        value = get_mesh_cell_value(tower, storage, 51)
        assert value["thumbnail"]["src"].endswith("/mesh.usda.png")
        max_crashes, crashes = 10, 0
        assert_mesh_has_placeholder(get_mesh_cell_value(tower, storage, 52), storage, 52)
        assert crashes == 2, "it's rendered again only once"
        assert_mesh_has_placeholder(get_mesh_cell_value(tower, storage, 53), storage, 53)
        assert crashes == 3, "the renderer was already a new one"


def test_mesh_render_deadline(storage_client_with_url_preparator: StorageClient) -> None:
    """A thumbnail which cannot start to render before the deadline is a placeholder, until the next request."""
    ensure_mesh_rendering()
    storage = storage_client_with_url_preparator
    tower = {"path": "tower.usda", "bytes": USD_TOWER.encode()}
    assert_mesh_has_placeholder(get_mesh_cell_value(tower, storage, 54, mesh_render_deadline=0), storage, 54)
    with MESH_RENDER_LOCK:
        value = get_mesh_cell_value(tower, storage, 54, mesh_render_deadline=time.monotonic() + 0.1)
        assert_mesh_has_placeholder(value, storage, 54)
    value = get_mesh_cell_value(tower, storage, 54, mesh_render_deadline=time.monotonic() + 60)
    assert value["thumbnail"]["src"].endswith("/mesh.usda.png")
    # the thumbnail is stored: it doesn't need time
    with patch.object(storage, "overwrite", False):
        assert get_mesh_cell_value(tower, storage, 54, mesh_render_deadline=0) == value


def test_usd_mesh_batching(tmp_path: Path) -> None:
    """Batch compatible triangles without losing their winding, normals, offsets or colors."""
    path = tmp_path / "triangles.usda"
    triangles = []
    for index, color in enumerate(["1,0,0", "1,0,0", "0,1,0"]):
        triangles.append(f"""def Mesh "m{index}" {{
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0,1,2]
            point3f[] points = [({index},0,0),({index},1,0),({index + 1},0,0)]
            normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1)] (interpolation = "faceVarying")
            uniform token orientation = "leftHanded"
            color3f[] primvars:displayColor = [({color})]
        }}""")
    path.write_text("#usda 1.0\n" + "\n".join(triangles))
    scene = load_usd_scene(str(path), str(tmp_path))
    assert len(scene.geometry) == 2
    red = next(geometry for geometry in scene.geometry.values() if geometry.visual.material.baseColorFactor[0] == 255)
    np.testing.assert_array_equal(red.faces, [[2, 1, 0], [5, 4, 3]])
    np.testing.assert_allclose(red.vertex_normals, [[0, 0, 1]] * 6)


def test_get_mesh_cell_value_with_usd_bytes_composing_a_local_file(
    tmp_path: Path, storage_client_with_url_preparator: StorageClient, caplog: pytest.LogCaptureFixture
) -> None:
    """USD resolves the paths of the composed files on the local disk: the files out of the cell are refused."""
    local_file = tmp_path / "secret.usda"
    local_file.write_text(USD_TOWER)
    usd = f"#usda 1.0\n( subLayers = [@{local_file}@] )"
    value = get_mesh_cell_value({"path": "scene.usda", "bytes": usd.encode()}, storage_client_with_url_preparator, 23)
    assert_mesh_has_placeholder(value, storage_client_with_url_preparator, 23)
    assert "composes a file out of the dataset" in caplog.text


def test_load_usd_scene_shares_the_meshes_of_instances(tmp_path: Path) -> None:
    # The original tower and two instances share two geometries.
    path = tmp_path / "towers.usda"
    path.write_text(
        USD_TOWER
        + """
def "left" (instanceable = true; prepend references = </tower>) {}
def "right" (instanceable = true; prepend references = </tower>) {
    double3 xformOp:translate = (3, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"""
    )
    scene = load_usd_scene(str(path), local_dir=str(tmp_path))
    assert len(scene.graph.nodes_geometry) == 3
    assert len(scene.geometry) == 2
    np.testing.assert_allclose(scene.extents, [4.0, 2.0, 0.5])


@pytest.mark.parametrize("root_path", ["assets/../../../tmp/escaped.usda", "/tmp/escaped.usda", "./tower.usda"])
def test_usd_refuses_invalid_root_before_download(root_path: str) -> None:
    fs = Mock()
    fs.resolve_path.return_value = HfFileSystemResolvedRepositoryPath(
        "dataset", MESH_DATASET, DEFAULT_REVISION, root_path
    )
    with pytest.raises(MeshRenderError, match="invalid path"):
        usd_renderer.render_usd(f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/{root_path}", fs, 10_000)
    fs.get_file.assert_not_called()


# Two squares side by side, facing the camera, with a texture that is scaled by 2 and moved by (1, 0). The display
# color is not the one of the object: it must not be used, even without the texture.
USD_PICTURE = """#usda 1.0
def Mesh "picture" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0)]
    texCoord2f[] primvars:map = [(0, 0), (0.5, 0), (1, 0), (0, 0.5), (0.5, 0.5), (1, 0.5)] (interpolation = "vertex")
    color3f[] primvars:displayColor = [(1, 0, 1)]
    rel material:binding = </Picture>
}}
def Material "Picture" {{
    token outputs:surface.connect = </Picture/Surface.outputs:surface>
    def Shader "Surface" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </Picture/Color.outputs:rgb>
        token outputs:surface
    }}
    def Shader "Color" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @{texture}@
        float2 inputs:st.connect = </Picture/Transform.outputs:result>
        float3 outputs:rgb
    }}
    def Shader "Transform" {{
        uniform token info:id = "UsdTransform2d"
        float2 inputs:in.connect = </Picture/Coordinates.outputs:result>
        float2 inputs:scale = (2, 2)
        float2 inputs:translation = (1, 0)
        float2 outputs:result
    }}
    def Shader "Coordinates" {{
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "map"
        float2 outputs:result
    }}
}}
"""


def write_texture(path: Path, color: tuple[int, int, int]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    # the image is transparent, but the material is opaque
    Image.new("RGBA", (4, 4), (*color, 0)).save(path)
    return path.read_bytes()


def test_load_usd_scene_with_udim_texture(tmp_path: Path) -> None:
    """Each square is in its own tile of the texture, and has the matching file and coordinates."""
    path = tmp_path / "layers" / "picture.usda"
    write_texture(tmp_path / "textures" / "color.1002.png", (255, 0, 0))
    path.parent.mkdir()
    path.write_text(USD_PICTURE.format(texture="../textures/color.<UDIM>.png"))
    scene = load_usd_scene(str(path), str(tmp_path))
    assert _missing_textures(scene, str(tmp_path)) == ["textures/color.1003.png"]
    write_texture(tmp_path / "textures" / "color.1003.png", (0, 0, 255))
    _add_textures(scene, str(tmp_path))
    colors = {}
    for mesh in scene.geometry.values():
        image = mesh.visual.material.baseColorTexture
        assert image.mode == "RGB"
        colors[image.getpixel((0, 0))] = mesh.bounds[:, 0].tolist()
        np.testing.assert_allclose(mesh.visual.uv, mesh.vertices[:, :2] - [mesh.bounds[0, 0], 0])
    assert colors == {(255, 0, 0): [0, 1], (0, 0, 255): [1, 2]}


@pytest.mark.parametrize("texture", ["{local_file}", "../outside.png", "missing.png", "invalid.png"])
def test_usd_texture_that_cannot_be_read(texture: str, tmp_path: Path) -> None:
    """The material is a neutral gray. The files out of the dataset are not read."""
    local_dir = tmp_path / "dataset"
    local_dir.mkdir()
    write_texture(tmp_path / "outside.png", (255, 0, 0))
    (local_dir / "invalid.png").write_text("not an image")
    path = local_dir / "picture.usda"
    path.write_text(USD_PICTURE.format(texture=texture.format(local_file=tmp_path / "outside.png")))
    (mesh,) = _add_textures(load_usd_scene(str(path), str(local_dir)), str(local_dir)).geometry.values()
    material = mesh.visual.material
    assert material.baseColorTexture is None
    assert material.baseColorFactor[0] == material.baseColorFactor[1] == material.baseColorFactor[2] < 128


def test_get_mesh_cell_value_with_usdz_texture(
    tmp_path: Path, storage_client_with_url_preparator: StorageClient
) -> None:
    ensure_mesh_rendering()
    write_texture(tmp_path / "color.png", (0, 255, 0))
    (tmp_path / "picture.usda").write_text(USD_PICTURE.format(texture="color.png"))
    package = tmp_path / "picture.usdz"
    assert UsdUtils.CreateNewUsdzPackage(str(tmp_path / "picture.usda"), str(package))
    cell = {"path": "picture.usdz", "bytes": package.read_bytes()}
    pixels = thumbnail_pixels(
        get_mesh_cell_value(cell, storage_client_with_url_preparator, 40), storage_client_with_url_preparator
    )
    drawn = pixels[pixels[:, :, 3] > 220]
    assert len(drawn), "the object is opaque"
    assert (drawn[:, 1] > 2 * drawn[:, [0, 2]].max(axis=1)).all(), "the object is green"


def test_get_mesh_cell_value_with_usd_hf_path_and_texture(
    tmp_path: Path, storage_client_with_url_preparator: StorageClient
) -> None:
    """The texture is downloaded from the dataset, unless it's too large."""
    ensure_mesh_rendering()
    storage = storage_client_with_url_preparator
    prefix = f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/"
    files = {
        prefix + "assets/picture.usda": USD_PICTURE.format(texture="../textures/color.png").encode(),
        prefix + "textures/color.png": write_texture(tmp_path / "color.png", (0, 255, 0)),
    }

    def render(row_idx: int) -> np.ndarray:
        cell = {"path": prefix + "assets/picture.usda", "bytes": None}
        pixels = thumbnail_pixels(get_mesh_cell_value(cell, storage, row_idx), storage)
        return np.asarray(pixels[pixels[:, :, 3] > 220, :3].mean(axis=0))

    with patch("libcommon.viewer_utils.features.HfFileSystem") as hub:
        fs = hub.return_value
        fs.resolve_path.return_value = HfFileSystemResolvedRepositoryPath(
            "dataset", MESH_DATASET, DEFAULT_REVISION, "assets/picture.usda"
        )
        fs.size.side_effect = lambda url: len(files[url])
        fs.get_file.side_effect = lambda url, dest: Path(dest).write_bytes(files[url])
        red, green, blue = render(41)
        assert green > 2 * max(red, blue)
        assert fs.get_file.call_count == 2
        with patch.object(usd_renderer, "USD_MAX_TEXTURES_SIZE", 1):
            red, green, blue = render(42)
        assert max(red, green, blue) - min(red, green, blue) < 2, "the object is gray"
        assert fs.get_file.call_count == 3


def test_get_mesh_cell_value_with_usd_hf_path_and_composed_files(
    tmp_path: Path, storage_client_with_url_preparator: StorageClient
) -> None:
    """Only the binary payload contains geometry, as in SimReady. Missing layers are skipped."""
    ensure_mesh_rendering()
    prefix = f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/"
    root = b"""#usda 1.0
( subLayers = [@./missing.usda@, @../../out_of_the_dataset.usda@] )
def Xform "asset" (prepend payload = @./payloads/geometry.usd@) {}
"""
    path = prefix + "assets/tower.usda"
    files = {path: root, prefix + "assets/payloads/geometry.usd": write_tower(tmp_path / "geometry.usd")}

    def size(url: str) -> int:
        if url == prefix + "assets/missing.usda":
            raise FileNotFoundError(url)
        return len(files[url])

    asset_path = mesh_asset_path(6)
    with patch("libcommon.viewer_utils.features.HfFileSystem") as hub:
        fs = hub.return_value
        fs.resolve_path.return_value = HfFileSystemResolvedRepositoryPath(
            "dataset", MESH_DATASET, DEFAULT_REVISION, "assets/tower.usda"
        )
        fs.size.side_effect = size
        fs.get_file.side_effect = lambda url, dest: Path(dest).write_bytes(files[url])
        cell = {"path": path, "bytes": None}
        with patch("libcommon.viewer_utils.features.MESH_MAX_FILE_SIZE", len(root)):
            value = get_mesh_cell_value(cell, storage_client_with_url_preparator, row_idx=6)
        assert value["thumbnail"]["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.usda.placeholder.png"
        fs.get_file.assert_called_once()
        value = get_mesh_cell_value(cell, storage_client_with_url_preparator, row_idx=6)
    assert value["src"] == f"{CI_HUB_ENDPOINT}/datasets/{MESH_DATASET}/resolve/{DEFAULT_REVISION}/assets/tower.usda"
    assert value["thumbnail"]["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.usda.png"
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    assert not storage_client_with_url_preparator.exists(f"{asset_path}/mesh.usda")


def test_usd_layers_are_downloaded_in_parallel(tmp_path: Path) -> None:
    """The layers of the same level are downloaded together, once, and only if they are within the limits."""
    dependencies = {"a/root.usda": ["left.usda", "../right.usda"], "a/left.usda": ["root.usda", "../right.usda"]}
    renderer = Mock()
    renderer.request_paths.side_effect = lambda command, path, local_dir: dependencies.get(
        path.relative_to(local_dir).as_posix(), []
    )
    both_layers = Barrier(2, timeout=10)

    def get_file(url: str, path: str) -> None:
        if not url.endswith("root.usda"):
            both_layers.wait()
        Path(path).write_bytes(b"layer")

    fs = Mock()
    fs.size.return_value = 5
    fs.get_file.side_effect = get_file

    def download(name: str, max_total_size: int) -> list[str]:
        fs.get_file.reset_mock()
        local_dir = tmp_path / name
        usd_renderer._download_layers(renderer, fs, "hf://", "a/root.usda", str(local_dir), max_total_size)
        return sorted(call.args[0] for call in fs.get_file.call_args_list)

    assert download("all", 15) == ["hf://a/left.usda", "hf://a/root.usda", "hf://right.usda"]
    with pytest.raises(MeshRenderError, match="exceed 14 bytes"):
        download("too_large", 14)
    fs.get_file.assert_called_once()
    with patch.object(usd_renderer, "USD_MAX_FILES", 2), pytest.raises(MeshRenderError, match="more than 2 files"):
        download("too_many", 15)
    fs.get_file.assert_called_once()


def point_cloud_ply(with_splat_colors: bool) -> bytes:
    """A ply file of points on a sphere, without faces: a point cloud, or a Gaussian splat (red splats)."""
    points = trimesh.creation.icosphere(subdivisions=3).vertices
    properties = ["x", "y", "z"] + (["f_dc_0", "f_dc_1", "f_dc_2", "opacity"] if with_splat_colors else [])
    header = ["ply", "format ascii 1.0", f"element vertex {len(points)}"]
    header += [f"property float {name}" for name in properties] + ["end_header"]
    # f_dc_0 = 1.7 is a red splat: 0.5 + 0.282 * 1.7 > 0.98, and 0.5 + 0.282 * -1.7 < 0.02
    rows = [" ".join(map(str, [*point, *([1.7, -1.7, -1.7, 1.0] if with_splat_colors else [])])) for point in points]
    return "\n".join(header + rows + [""]).encode()


@pytest.mark.parametrize("with_splat_colors", [False, True], ids=["point cloud", "gaussian splat"])
def test_get_mesh_cell_value_with_point_cloud(
    with_splat_colors: bool, storage_client_with_url_preparator: StorageClient
) -> None:
    """A ply file without faces is loaded as a point cloud: the thumbnail renders its points."""
    ensure_mesh_rendering()
    from PIL import Image

    asset_path = mesh_asset_path(4)
    ply_bytes = point_cloud_ply(with_splat_colors)
    value = get_mesh_cell_value({"path": "points.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    assert value["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.ply"
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(f"{asset_path}/mesh.ply.png"), "rb"
    ) as file:
        pixels = np.asarray(Image.open(file).convert("RGBA")).astype(int)
    # the antialiased edges of the points are partly transparent, and darker
    drawn = pixels[pixels[:, :, 3] > 127]
    assert len(drawn), "the points are drawn"
    if with_splat_colors:
        # the splats get their color from the f_dc coefficients: red, darkened by the shading
        assert (drawn[:, 0] > 4 * drawn[:, 1:3].max(axis=1)).all()


def splat_ply(
    positions: np.ndarray,
    red: np.ndarray,
    camera: Optional[tuple[np.ndarray, np.ndarray, list[int]]] = None,
    scales: tuple[float, float, float] = (0.05, 0.05, 0.05),
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> bytes:
    """A binary Gaussian splat ply file of opaque red or blue splats, with the capture camera of SHARP files."""
    rotation_fields = ["rot_0", "rot_1", "rot_2", "rot_3"]
    fields = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        *rotation_fields,
    ]
    splats = np.zeros(len(positions), dtype=[(name, "<f4") for name in fields])
    for i, name in enumerate(["x", "y", "z"]):
        splats[name] = positions[:, i]
    # f_dc = 1.7 is a full channel: 0.5 + 0.282 * 1.7 > 0.98, and 0.5 + 0.282 * -1.7 < 0.02
    splats["f_dc_0"] = np.where(red, 1.7, -1.7)
    splats["f_dc_2"] = np.where(red, -1.7, 1.7)
    splats["f_dc_1"] = -1.7
    splats["opacity"] = 5.0
    for name, scale in zip(["scale_0", "scale_1", "scale_2"], scales):
        splats[name] = np.log(scale)
    for name, component in zip(rotation_fields, rotation):
        splats[name] = component
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(splats)}"]
    header += [f"property float {name}" for name in fields]
    body = splats.tobytes()
    if camera:
        extrinsic, intrinsic, image_size = camera
        header += [
            "element extrinsic 16",
            "property float extrinsic",
            "element intrinsic 9",
            "property float intrinsic",
        ]
        header += ["element image_size 2", "property int image_size"]
        body += extrinsic.astype("<f4").tobytes() + intrinsic.astype("<f4").tobytes()
        body += np.array(image_size, dtype="<i4").tobytes()
    return "\n".join(header + ["end_header", ""]).encode() + body


def thumbnail_pixels(value: Any, storage_client: StorageClient) -> np.ndarray:
    from PIL import Image

    path = parse.urlparse(value["thumbnail"]["src"]).path.removeprefix(f"{parse.urlparse(ASSETS_BASE_URL).path}/")
    with storage_client._fs.open(storage_client.get_full_path(path), "rb") as file:
        return np.asarray(Image.open(file).convert("RGBA")).astype(int)


def test_get_mesh_cell_value_with_gaussian_splats(storage_client_with_url_preparator: StorageClient) -> None:
    """Splats with a shape and an opacity are drawn as ellipses of their color."""
    ensure_mesh_rendering()
    points = trimesh.creation.icosphere(subdivisions=3).vertices
    ply_bytes = splat_ply(points, red=np.ones(len(points), dtype=bool))
    value = get_mesh_cell_value({"path": "splats.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    pixels = thumbnail_pixels(value, storage_client_with_url_preparator)
    drawn = pixels[pixels[:, :, 3] > 127]
    assert len(drawn) > 0.2 * MESH_THUMBNAIL_WIDTH * MESH_THUMBNAIL_HEIGHT, "the ellipses cover the sphere"
    assert (drawn[:, 0] > 4 * drawn[:, 1:3].max(axis=1)).all(), "the splats are red"


def test_get_mesh_cell_value_with_gaussian_splats_and_capture_camera(
    storage_client_with_url_preparator: StorageClient,
) -> None:
    """Splats are seen from the camera stored in the file: the thumbnail has the size of its photo."""
    ensure_mesh_rendering()
    # a camera at the origin looking along +z, with a 160x60 photo: red splats in front of it, blue ones behind
    grid = np.stack(np.meshgrid(np.linspace(-4, 4, 80), np.linspace(-1.5, 1.5, 30)), axis=-1).reshape(-1, 2)
    in_front = np.column_stack([grid, np.full(len(grid), 5.0)])
    behind = in_front * [1, 1, -1]
    camera = (np.eye(4), np.array([[100.0, 0, 80], [0, 100.0, 30], [0, 0, 1]]), [160, 60])
    red = np.arange(2 * len(grid)) < len(grid)
    ply_bytes = splat_ply(np.concatenate([in_front, behind]), red=red, camera=camera)
    value = get_mesh_cell_value({"path": "scene.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    pixels = thumbnail_pixels(value, storage_client_with_url_preparator)
    # the 160x60 photo fits in the 800x600 thumbnail as 800x300, centered
    assert (pixels[:140, :, 3] == 0).all() and (pixels[-140:, :, 3] == 0).all()
    center = pixels[160:440, 20:780]
    assert (center[:, :, 3] > 127).mean() > 0.9, "the splats in front of the camera fill the photo"
    drawn = center[center[:, :, 3] > 127]
    assert (drawn[:, 0] > 4 * drawn[:, 1:3].max(axis=-1)).all(), "the blue splats behind the camera are not drawn"


@pytest.mark.parametrize("version", [2, 3])
def test_get_mesh_cell_value_with_sog(version: int, storage_client_with_url_preparator: StorageClient) -> None:
    """A SOG file is stored as-is, and its splats are drawn like the ones of a ply file.

    The fixtures were written by PlayCanvas' splat-transform (v2.7.1 for version 2, v3.12.0 for version 3) from
    a ply file of red splats on an icosphere, all with the rotation below: versions 2 and 3 encode it differently.
    """
    ensure_mesh_rendering()
    sog_bytes = sog_fixture_bytes(version)
    asset_path = mesh_asset_path(4)
    value = get_mesh_cell_value({"path": "splats.sog", "bytes": sog_bytes}, storage_client_with_url_preparator, 4)
    assert value["src"] == f"{ASSETS_BASE_URL}/{asset_path}/mesh.sog"
    with storage_client_with_url_preparator._fs.open(
        storage_client_with_url_preparator.get_full_path(f"{asset_path}/mesh.sog"), "rb"
    ) as file:
        assert file.read() == sog_bytes
    pixels = thumbnail_pixels(value, storage_client_with_url_preparator)
    drawn = pixels[pixels[:, :, 3] > 127]
    assert len(drawn) > 0.05 * MESH_THUMBNAIL_WIDTH * MESH_THUMBNAIL_HEIGHT, "the splats are drawn"
    assert (drawn[:, 0] > 4 * drawn[:, 1:3].max(axis=1)).all(), "the splats are red"

    splats = _load_sog(BytesIO(sog_bytes))
    vertex = splats.metadata["_ply_raw"]["vertex"]["data"]
    distances = np.linalg.norm(splats.vertices[:, None] - trimesh.creation.icosphere(subdivisions=2).vertices, axis=2)
    assert distances.min(axis=1).max() < 1e-3, "the splats are on the icosphere"
    rotation = np.array([0.3, 0.8, -0.4, 0.33]) / np.linalg.norm([0.3, 0.8, -0.4, 0.33])
    rotations = np.column_stack([vertex[f"rot_{i}"] for i in range(4)])
    assert (np.abs(rotations @ rotation) > 0.999).all(), "q and -q are the same rotation"
    opacities = 1 / (1 + np.exp(-vertex["opacity"]))
    assert np.allclose(opacities, 1 / (1 + np.exp(-5.0)), atol=0.005), "the opacity of the splats is 5 as a logit"
    scales = np.column_stack([np.exp(vertex[f"scale_{i}"]) for i in range(3)])
    assert np.allclose(scales, [0.1, 0.03, 0.03], rtol=0.02), "the splats are long along their x axis"


def sog_fixture_bytes(version: int) -> bytes:
    return (Path(__file__).resolve().parent.parent / "fixtures" / "data" / f"test_splats_v{version}.sog").read_bytes()


def replace_sog_image(sog_bytes: bytes, kind: str, image: Image.Image) -> bytes:
    """Return a copy of a SOG file where the image of one kind of property ("quats", "sh0"...) is replaced."""
    output = BytesIO()
    with zipfile.ZipFile(BytesIO(sog_bytes)) as source, zipfile.ZipFile(output, "w") as target:
        name = json.loads(source.read("meta.json"))[kind]["files"][0]
        for member in source.namelist():
            if member != name:
                target.writestr(member, source.read(member))
        with BytesIO() as image_buffer:
            image.save(image_buffer, "WEBP", lossless=True)
            target.writestr(name, image_buffer.getvalue())
    return output.getvalue()


def test_load_sog_keeps_a_random_subset_of_a_large_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("libcommon.viewer_utils.features.MESH_THUMBNAIL_MAX_POINTS", 50)
    splats = _load_sog(BytesIO(sog_fixture_bytes(3)))
    assert len(np.unique(splats.vertices, axis=0)) == 50
    assert all(len(values) == 50 for values in splats.metadata["_ply_raw"]["vertex"]["data"].values())
    distances = np.linalg.norm(splats.vertices[:, None] - trimesh.creation.icosphere(subdivisions=2).vertices, axis=2)
    assert distances.min(axis=1).max() < 1e-3, "the subset holds splats of the scene"


def test_load_sog_rejects_an_invalid_quaternion() -> None:
    with zipfile.ZipFile(BytesIO(sog_fixture_bytes(2))) as archive:
        quats_name = json.loads(archive.read("meta.json"))["quats"]["files"][0]
        quats = Image.open(BytesIO(archive.read(quats_name))).convert("RGBA")
    # the alpha byte tells which component of the quaternion is left out: 252 to 255
    quats.putalpha(200)
    with pytest.raises(ValueError, match="quaternion"):
        _load_sog(BytesIO(replace_sog_image(sog_fixture_bytes(2), "quats", quats)))


@pytest.mark.parametrize("side", [4, 512], ids=["fewer pixels than splats", "much larger than the scene"])
def test_load_sog_rejects_an_image_that_does_not_match_the_scene(side: int) -> None:
    sog_bytes = replace_sog_image(sog_fixture_bytes(3), "sh0", Image.new("RGBA", (side, side)))
    with pytest.raises(ValueError, match="does not match the 162 splats"):
        _load_sog(BytesIO(sog_bytes))


# a camera at the origin looking along +z, with a 200x200 photo: the thumbnail shows it at 600x600
SPLAT_TEST_CAMERA = (np.eye(4), np.array([[100.0, 0, 100], [0, 100.0, 100], [0, 0, 1]]), [200, 200])


@pytest.mark.parametrize(
    "rotation,long_axis",
    [((1.0, 0.0, 0.0, 0.0), "x"), ((np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)), "y")],
    ids=["not rotated", "rotated by 90 degrees around the view"],
)
def test_get_mesh_cell_value_with_gaussian_splats_shape(
    rotation: tuple[float, float, float, float], long_axis: str, storage_client_with_url_preparator: StorageClient
) -> None:
    """A long and thin splat is drawn long and thin, along the direction its rotation gives it."""
    ensure_mesh_rendering()
    ply_bytes = splat_ply(
        np.array([[0.0, 0.0, 5.0]]),
        red=np.array([True]),
        camera=SPLAT_TEST_CAMERA,
        scales=(0.5, 0.01, 0.01),
        rotation=rotation,
    )
    value = get_mesh_cell_value({"path": "scene.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    rows, columns = np.nonzero(thumbnail_pixels(value, storage_client_with_url_preparator)[:, :, 3] > 127)
    extent_x, extent_y = np.ptp(columns) + 1, np.ptp(rows) + 1
    assert (extent_x > 5 * extent_y) if long_axis == "x" else (extent_y > 5 * extent_x)


@pytest.mark.parametrize("near_first_in_file", [True, False], ids=["near one first", "far one first"])
def test_get_mesh_cell_value_with_gaussian_splats_order(
    near_first_in_file: bool, storage_client_with_url_preparator: StorageClient
) -> None:
    """The nearest of two opaque splats hides the other one, whatever their order in the file."""
    ensure_mesh_rendering()
    near_then_far = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 10.0]])
    positions = near_then_far if near_first_in_file else near_then_far[::-1]
    # the near splat is blue, and the far one is red
    red = np.array([False, True]) if near_first_in_file else np.array([True, False])
    ply_bytes = splat_ply(positions, red=red, camera=SPLAT_TEST_CAMERA, scales=(0.2, 0.2, 0.2))
    value = get_mesh_cell_value({"path": "scene.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    center = thumbnail_pixels(value, storage_client_with_url_preparator)[300, 400]
    assert center[2] > 4 * center[0], "the near blue splat is in front"


@pytest.mark.parametrize(
    "extrinsic,intrinsic,image_size",
    [
        (np.eye(4), SPLAT_TEST_CAMERA[1], [-1, -100_000]),
        (np.eye(4), SPLAT_TEST_CAMERA[1], [0, 0]),
        (np.eye(4), np.zeros((3, 3)), [200, 200]),
        (np.eye(4), np.full((3, 3), np.nan), [200, 200]),
        (np.full((4, 4), np.inf), SPLAT_TEST_CAMERA[1], [200, 200]),
    ],
    ids=["negative size", "empty size", "no focal length", "invalid lens", "invalid pose"],
)
def test_get_mesh_cell_value_with_gaussian_splats_and_invalid_capture_camera(
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    image_size: list[int],
    storage_client_with_url_preparator: StorageClient,
) -> None:
    """An invalid camera is ignored: the splats behind it are drawn from the default view, in a normal frame."""
    ensure_mesh_rendering()
    points = trimesh.creation.icosphere(subdivisions=3).vertices - [0.0, 0.0, 5.0]
    ply_bytes = splat_ply(points, red=np.ones(len(points), dtype=bool), camera=(extrinsic, intrinsic, image_size))
    value = get_mesh_cell_value({"path": "splats.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    pixels = thumbnail_pixels(value, storage_client_with_url_preparator)
    assert pixels.shape[:2] == (MESH_THUMBNAIL_HEIGHT, MESH_THUMBNAIL_WIDTH)
    assert (pixels[:, :, 3] > 127).sum() > 0.2 * MESH_THUMBNAIL_WIDTH * MESH_THUMBNAIL_HEIGHT


def test_get_mesh_cell_value_with_too_many_points(
    monkeypatch: pytest.MonkeyPatch, storage_client_with_url_preparator: StorageClient
) -> None:
    """A point cloud with too many points only renders a subset of them, with the colors of these points."""
    ensure_mesh_rendering()
    import pyrender

    rendered_counts = []
    from_points = pyrender.Mesh.from_points

    def spy(points: np.ndarray, colors: np.ndarray) -> Any:
        assert len(colors) == len(points)
        rendered_counts.append(len(points))
        return from_points(points, colors=colors)

    monkeypatch.setattr(pyrender.Mesh, "from_points", spy)
    monkeypatch.setattr("libcommon.viewer_utils.asset.MESH_THUMBNAIL_MAX_POINTS", 100)
    ply_bytes = point_cloud_ply(with_splat_colors=False)
    value = get_mesh_cell_value({"path": "points.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)
    assert_output_has_valid_files(value, storage_client_with_url_preparator)
    assert rendered_counts == [100]


@pytest.mark.parametrize(
    "field,value",
    [
        ("scale_0", np.nan),
        ("scale_1", np.inf),
        ("scale_2", 700.0),
        ("x", np.nan),
        ("opacity", np.nan),
        ("f_dc_0", np.inf),
    ],
)
def test_get_mesh_cell_value_with_gaussian_splats_with_invalid_values(
    field: str, value: float, monkeypatch: pytest.MonkeyPatch, storage_client_with_url_preparator: StorageClient
) -> None:
    """One invalid splat is left out, and doesn't disable the limit of the pixels covered by the splats."""
    ensure_mesh_rendering()
    monkeypatch.setattr("libcommon.viewer_utils.asset.MESH_THUMBNAIL_MAX_SPLAT_COVERAGE", 2_000)
    points = trimesh.creation.icosphere(subdivisions=3).vertices - [0.0, 0.0, 5.0]
    valid_ply = splat_ply(points, red=np.ones(len(points), dtype=bool), scales=(0.5, 0.5, 0.5))
    head, body = valid_ply.split(b"end_header\n")
    fields = [line.split()[-1].decode() for line in head.splitlines() if line.startswith(b"property")]
    splats = np.frombuffer(body, dtype=[(name, "<f4") for name in fields]).copy()
    splats[0][field] = value
    invalid_ply = head + b"end_header\n" + splats.tobytes()

    def drawn_pixels(ply_bytes: bytes, row_idx: int) -> int:
        cell = {"path": "splats.ply", "bytes": ply_bytes}
        cell_value = get_mesh_cell_value(cell, storage_client_with_url_preparator, row_idx)
        return int((thumbnail_pixels(cell_value, storage_client_with_url_preparator)[:, :, 3] > 0).sum())

    valid_pixels = drawn_pixels(valid_ply, 0)
    assert 0 < drawn_pixels(invalid_ply, 1) < 1.5 * valid_pixels


def test_get_mesh_cell_value_with_only_invalid_gaussian_splats(
    storage_client_with_url_preparator: StorageClient,
) -> None:
    ensure_mesh_rendering()
    points = trimesh.creation.icosphere(subdivisions=1).vertices - [0.0, 0.0, 5.0]
    ply_bytes = splat_ply(points, red=np.ones(len(points), dtype=bool), rotation=(0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="valid splat"):
        get_mesh_cell_value({"path": "splats.ply", "bytes": ply_bytes}, storage_client_with_url_preparator, 4)


def test_create_mesh_thumbnail_limit_of_points_is_for_the_whole_scene(
    monkeypatch: pytest.MonkeyPatch, storage_client_with_url_preparator: StorageClient
) -> None:
    """Point clouds repeated in a scene don't get around the limit of points."""
    ensure_mesh_rendering()
    import pyrender

    rendered_counts = []
    from_points = pyrender.Mesh.from_points

    def spy(points: np.ndarray, colors: np.ndarray) -> Any:
        rendered_counts.append(len(points))
        return from_points(points, colors=colors)

    monkeypatch.setattr(pyrender.Mesh, "from_points", spy)
    monkeypatch.setattr("libcommon.viewer_utils.asset.MESH_THUMBNAIL_MAX_POINTS", 1000)
    vertices = trimesh.creation.icosphere(subdivisions=4).vertices
    scene = trimesh.Scene()
    for i in range(10):
        cloud = trimesh.PointCloud(vertices + [i, 0.0, 0.0])  # type: ignore[no-untyped-call]
        scene.add_geometry(cloud, node_name=f"cloud_{i}")
    shared = trimesh.PointCloud(vertices)  # type: ignore[no-untyped-call]
    scene.add_geometry(shared, geom_name="shared", node_name="shared")
    for i in range(10):
        pose = np.eye(4)
        pose[1, 3] = i
        scene.graph.update(frame_to=f"copy_{i}", geometry="shared", matrix=pose)  # type: ignore[no-untyped-call]
    create_mesh_thumbnail(
        dataset="dataset",
        revision="revision",
        config="config",
        split="split",
        row_idx=0,
        column="col",
        filename="points.glb",
        render_thumbnail=lambda: render_mesh(lambda: scene),
        storage_client=storage_client_with_url_preparator,
    )
    # 11 geometries, one of them drawn 11 times: 21 point clouds in the image
    assert len(rendered_counts) == 11
    assert 21 * max(rendered_counts) <= 1000


@pytest.mark.parametrize("cell", ["a string", 42, {"path": None, "bytes": None}])
def test_get_mesh_cell_value_with_unsupported_value(
    cell: Any, storage_client_with_url_preparator: StorageClient
) -> None:
    with pytest.raises(TypeError, match="Mesh cell must be a `trimesh.Scene` object"):
        get_mesh_cell_value(cell, storage_client_with_url_preparator)


@pytest.mark.parametrize("on_the_hub", [True, False])
def test_get_mesh_cell_value_reuses_a_stored_thumbnail(on_the_hub: bool, tmp_path: Path) -> None:
    """A mesh rendered by an earlier request is neither downloaded nor rendered again."""
    ensure_mesh_rendering()
    # the storage client of the fixtures overwrites the stored assets
    storage_client = StorageClient(
        protocol="file",
        storage_root=str(tmp_path),
        base_url=ASSETS_BASE_URL,
        url_preparator=URLPreparator(url_signer=None, hf_endpoint=CI_HUB_ENDPOINT, assets_base_url=ASSETS_BASE_URL),
    )
    mesh_bytes = PATH_TO_MESH_GLB.read_bytes()
    cell: dict[str, Any]
    if on_the_hub:
        cell = {"path": f"hf://datasets/{MESH_DATASET}@{DEFAULT_REVISION}/data/mesh.glb", "bytes": None}
    else:
        cell = {"path": "mesh.glb", "bytes": mesh_bytes}

    def render(*args: Any, **kwargs: Any) -> None:
        assert MESH_RENDER_LOCK.locked(), "the cells of a page are prepared in parallel: one render at a time"
        _render_trimesh_scene_to_png(*args, **kwargs)

    with (
        patch("libcommon.viewer_utils.features.HfFileSystem") as HfFileSystem,
        patch("libcommon.viewer_utils.asset._render_trimesh_scene_to_png", side_effect=render) as render_mock,
    ):
        HfFileSystem.return_value.open.side_effect = lambda *args, **kwargs: FakeHfFile(mesh_bytes)
        HfFileSystem.return_value.size.return_value = len(mesh_bytes)
        first = get_mesh_cell_value(cell, storage_client, row_idx=3)
        second = get_mesh_cell_value(cell, storage_client, row_idx=3)
        assert render_mock.call_count == 1
        assert HfFileSystem.return_value.open.call_count == (1 if on_the_hub else 0)
    assert first == second
