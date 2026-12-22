# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Convert visible USD meshes and instances to trimesh for thumbnails.

The materials are simplified: a color or a color texture, with constant metallic, roughness and opacity values.
The viewer gets the original file.
"""

import json
import logging
import os
import resource
import signal
import sys
from collections.abc import Iterator
from functools import cache
from io import BytesIO
from multiprocessing.connection import Connection
from typing import Any, NamedTuple, Optional

import numpy as np
import trimesh
from PIL import Image as PILImage
from pxr import Ar, Sdf, Usd, UsdGeom, UsdShade

from libcommon.viewer_utils.asset import MESH_THUMBNAIL_MAX_TEXTURE_SIZE, MeshLighting, render_mesh
from libcommon.viewer_utils.usd_renderer import RESPONSE_ERROR, RESPONSE_OK, USD_MAX_FILES

USD_DEFAULT_COLOR = (0.14, 0.14, 0.14)
# A large soft light in front of the object, and darker creases to bring out its relief.
USD_LIGHTING = MeshLighting(
    lights=[((-0.8, 1.0, 0.7), 2.6), ((1.0, 0.15, 0.5), 1.3), ((0.0, -0.3, 1.0), 0.5), ((0.6, 0.8, -1.0), 2.2)],
    ambient=0.38,
    creases=0.5,
)


class _Material(NamedTuple):
    color: tuple[float, ...] = USD_DEFAULT_COLOR
    metallic: float = 0.0
    roughness: float = 0.5
    opacity: float = 1.0
    # the path of the color texture. It replaces the color, unless it cannot be read
    texture: Optional[str] = None
    # the primvar of the texture coordinates, then their scale, rotation in degrees and translation
    uv_name: str = "st"
    uv_transform: tuple[float, ...] = (1.0, 1.0, 0.0, 0.0, 0.0)


class _MeshPart(NamedTuple):
    vertices: np.ndarray
    normals: Optional[np.ndarray]
    faces: np.ndarray
    material: _Material
    uv: Optional[np.ndarray] = None


def load_usd_scene(path: str, local_dir: str) -> trimesh.Scene:
    """Convert the stage to glTF coordinates (Y up, in meters). The textures are not read: see _add_textures."""
    stage = _open_stage(path, local_dir)
    time = Usd.TimeCode.EarliestTime()
    xform_cache = UsdGeom.XformCache(time)
    root_transform = np.diag([UsdGeom.GetStageMetersPerUnit(stage)] * 3 + [1.0])
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        # a rotation of -90 degrees around X: Z up becomes Y up
        root_transform = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]) @ root_transform

    scene = trimesh.Scene()
    # Instances share geometry but can inherit different materials.
    prototypes: dict[str, list[_MeshPart]] = {}
    materials: dict[str, Optional[_Material]] = {}
    groups: dict[tuple[bytes, _Material, bool], list[_MeshPart]] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or not _is_rendered(UsdGeom.Imageable(prim), time):
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        material_key = _prototype_path(material.GetPrim()) if material else ""
        if material_key not in materials:
            materials[material_key] = _convert_material(material)
        mesh_key = f"{_prototype_path(prim)}@{material_key}"
        parts = prototypes.get(mesh_key)
        if parts is None:
            parts = _convert_mesh(UsdGeom.Mesh(prim), time, materials[material_key])
            if prim.IsInstanceProxy():
                prototypes[mesh_key] = parts
        # USD matrices transform row vectors: the transpose is the matrix of the column vectors of trimesh
        transform = root_transform @ np.array(xform_cache.GetLocalToWorldTransform(prim)).T
        for index, part in enumerate(parts):
            # Thousands of tiny meshes can share one draw call. Preserve instancing and transparency order.
            if not prim.IsInstanceProxy() and part.material.opacity == 1 and len(part.faces) < 10_000:
                groups.setdefault((transform.tobytes(), part.material, part.normals is None), []).append(part)
                continue
            geom_name, node_name = f"{mesh_key}#{index}", f"{prim.GetPath()}#{index}"
            if geom_name in scene.geometry:
                scene.graph.update(frame_to=node_name, matrix=transform, geometry=geom_name)  # type: ignore[no-untyped-call]
            else:
                scene.add_geometry(_join_parts([part]), geom_name=geom_name, node_name=node_name, transform=transform)
    for (matrix, _, _), group in groups.items():
        scene.add_geometry(_join_parts(group), transform=np.frombuffer(matrix, dtype=np.float64).reshape(4, 4))
    if scene.is_empty:
        raise ValueError("The USD file doesn't contain any visible mesh.")
    return scene


def _open_stage(path: str, local_dir: str) -> Usd.Stage:
    """Open the stage, unless it composes files out of the local directory: USD resolves absolute and parent paths."""
    stage = Usd.Stage.Open(path)
    if any(layer.realPath and not _is_in_directory(layer.realPath, local_dir) for layer in stage.GetUsedLayers()):
        raise ValueError("The USD file composes a file out of the dataset.")
    return stage


def _is_in_directory(path: str, directory: str) -> bool:
    # the files of a package have paths like "package.usdz[layer.usd]"
    return os.path.realpath(path.split("[", 1)[0]).startswith(os.path.join(os.path.realpath(directory), ""))


def _prototype_path(prim: Any) -> str:
    return str(prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath())


def _is_rendered(imageable: Any, time: Any) -> bool:
    return imageable.ComputeVisibility(time) != UsdGeom.Tokens.invisible and imageable.ComputePurpose() in (
        UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render,
    )


def _convert_mesh(usd_mesh: Any, time: Any, material: Optional[_Material]) -> list[_MeshPart]:
    """Convert a USD mesh to triangle meshes, one per material of its faces (see UsdGeom.Subset)."""
    points = np.asarray(usd_mesh.GetPointsAttr().Get(time) or [], dtype=np.float64).reshape(-1, 3)
    counts = np.asarray(usd_mesh.GetFaceVertexCountsAttr().Get(time) or [], dtype=np.int64)
    indices = np.asarray(usd_mesh.GetFaceVertexIndicesAttr().Get(time) or [], dtype=np.int64)
    if len(points) == 0 or len(counts) == 0 or counts.min() < 0 or counts.sum() != len(indices):
        return []
    if len(indices) and (indices.min() < 0 or indices.max() >= len(points)):
        return []

    # Preserve authored normals at hard edges.
    normals_primvar = UsdGeom.PrimvarsAPI(usd_mesh.GetPrim()).GetPrimvar("normals")
    if normals_primvar and normals_primvar.HasValue():
        normals, interpolation = normals_primvar.ComputeFlattened(time), normals_primvar.GetInterpolation()
    else:
        normals, interpolation = usd_mesh.GetNormalsAttr().Get(time), usd_mesh.GetNormalsInterpolation()
    normals = np.asarray(normals if normals is not None else [], dtype=np.float64).reshape(-1, 3)

    mesh_material = material or _display_material(usd_mesh, time)
    subsets = UsdShade.MaterialBindingAPI(usd_mesh.GetPrim()).GetMaterialBindSubsets()
    left_handed = usd_mesh.GetOrientationAttr().Get(time) == UsdGeom.Tokens.leftHanded
    per_corner = interpolation == UsdGeom.Tokens.faceVarying and len(normals) == len(indices)
    # For small triangle meshes, one vertex per corner is cheaper than deduplicating normals.
    if per_corner and not subsets and not mesh_material.texture and len(indices) <= 3 * 1024 and (counts == 3).all():
        faces = np.arange(len(indices)).reshape(-1, 3)
        return [_MeshPart(points[indices], normals, faces[:, ::-1] if left_handed else faces, mesh_material)]

    # Fan triangulation uses corners 0, k + 1 and k + 2 of each polygon.
    triangle_counts = np.maximum(counts - 2, 0)
    polygon_of_triangles = np.repeat(np.arange(len(counts)), triangle_counts)
    polygon_of_corners = np.repeat(np.arange(len(counts)), counts)
    first_triangles = np.cumsum(triangle_counts) - triangle_counts
    k = np.arange(triangle_counts.sum()) - first_triangles[polygon_of_triangles]
    starts = (np.cumsum(counts) - counts)[polygon_of_triangles]
    corners = np.stack([starts, starts + k + 1, starts + k + 2], axis=1)
    if left_handed:
        corners = corners[:, ::-1]

    if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(normals) == len(points):
        vertices, vertex_normals, triangles = points, normals, indices[corners]
    elif per_corner or (interpolation == UsdGeom.Tokens.uniform and len(normals) == len(counts)):
        # normals per corner or per face: a vertex per point and normal, so that only the hard edges are split
        if interpolation == UsdGeom.Tokens.uniform:
            normals = normals[polygon_of_corners]
        vertex_keys, vertex_of_corners = np.unique(np.column_stack([indices, normals]), axis=0, return_inverse=True)
        vertices, vertex_normals = points[vertex_keys[:, 0].astype(np.int64)], vertex_keys[:, 1:]
        triangles = vertex_of_corners.reshape(-1)[corners]
    else:
        vertices, vertex_normals, triangles = points, None, indices[corners]

    # the faces of a subset have the material bound to the subset, the other faces have the one of the mesh
    materials, polygon_materials = [mesh_material], np.zeros(len(counts), dtype=np.int64)
    for subset in subsets:
        subset_material = _convert_material(UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0])
        polygons = np.asarray(subset.GetIndicesAttr().Get(time) or [], dtype=np.int64)
        if subset_material:
            polygon_materials[polygons[(polygons >= 0) & (polygons < len(counts))]] = len(materials)
            materials.append(subset_material)
    triangle_materials = polygon_materials[polygon_of_triangles]
    parts: list[_MeshPart] = []
    for index, part_material in enumerate(materials):
        is_selected = triangle_materials == index
        selected = triangles[is_selected]
        if not len(selected):
            continue
        if part_material.texture:
            uv = UsdGeom.PrimvarsAPI(usd_mesh.GetPrim()).FindPrimvarWithInheritance(part_material.uv_name)
            uv_indices = {
                UsdGeom.Tokens.faceVarying: corners,
                UsdGeom.Tokens.vertex: indices[corners],
                UsdGeom.Tokens.varying: indices[corners],
                UsdGeom.Tokens.uniform: polygon_of_corners[corners],
                UsdGeom.Tokens.constant: np.zeros_like(corners),
            }[uv.GetInterpolation() if uv else UsdGeom.Tokens.constant][is_selected]
            uv_values = np.asarray((uv.ComputeFlattened(time) if uv else None) or [], dtype=np.float64)
            if uv_values.ndim == 2 and uv_values.shape[1] == 2 and uv_indices.max() < len(uv_values):
                parts += _textured_parts(vertices, vertex_normals, selected, uv_values[uv_indices], part_material)
                continue
            part_material = part_material._replace(texture=None)
        used, faces = np.unique(selected, return_inverse=True)
        part_normals = None if vertex_normals is None else vertex_normals[used]
        parts.append(_MeshPart(vertices[used], part_normals, faces.reshape(-1, 3), part_material))
    return parts


def _textured_parts(
    vertices: np.ndarray, normals: Optional[np.ndarray], triangles: np.ndarray, uv: np.ndarray, material: _Material
) -> Iterator[_MeshPart]:
    """Make a vertex per corner of the triangles, with its texture coordinates, and a part per UDIM tile."""
    scale_u, scale_v, rotation, *translation = material.uv_transform
    cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
    uv = (uv * [scale_u, scale_v]) @ [[cos, sin], [-sin, cos]] + translation
    texture = str(material.texture)
    # a <UDIM> texture has a file per unit square of the texture coordinates, numbered from 1001 in rows of 10
    tiles = np.floor(uv.mean(axis=1)) if "<UDIM>" in texture else np.zeros((len(uv), 2))
    for tile in np.unique(tiles, axis=0):
        in_tile = (tiles == tile).all(axis=1)
        used = triangles[in_tile].reshape(-1)
        yield _MeshPart(
            vertices[used],
            None if normals is None else normals[used],
            np.arange(len(used)).reshape(-1, 3),
            material._replace(texture=texture.replace("<UDIM>", f"{1001 + tile[0] + 10 * tile[1]:.0f}")),
            uv[in_tile].reshape(-1, 2) - tile,
        )


def _join_parts(parts: list[_MeshPart]) -> trimesh.Trimesh:
    """Join parts sharing a material and transform without merging vertices at hard edges."""
    vertices, normals, faces, material, uv = parts[0]
    if len(parts) > 1:
        offsets = np.cumsum([0] + [len(part.vertices) for part in parts[:-1]])
        vertices = np.concatenate([part.vertices for part in parts])
        faces = np.concatenate([part.faces + offset for part, offset in zip(parts, offsets)])
        if normals is not None:
            normals = np.concatenate([part.normals for part in parts if part.normals is not None])
        if uv is not None:
            uv = np.concatenate([part.uv for part in parts if part.uv is not None])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals, process=False)
    pbr_material = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
        baseColorFactor=[*material.color, material.opacity],
        metallicFactor=material.metallic,
        roughnessFactor=material.roughness,
        alphaMode="BLEND" if material.opacity < 1 else "OPAQUE",
        # The winding of the faces of many USD files is inconsistent. But the triangles of a transparent mesh are not
        # sorted: its back faces would be drawn over some of its front faces.
        doubleSided=material.opacity == 1,
    )
    # without texture coordinates, the material would be replaced by vertex colors, which are not metallic nor rough
    uv = np.zeros((len(vertices), 2)) if uv is None else uv
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=pbr_material)  # type: ignore[no-untyped-call]
    mesh.metadata["texture"] = material.texture
    return mesh


def _convert_material(material: Any) -> Optional[_Material]:
    """Simplify a UsdPreviewSurface."""
    if not material:
        return None
    shader = material.ComputeSurfaceSource()[0]
    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
        return None

    def scalar(name: str, default: float) -> float:
        value = _constant(shader, name)
        return default if value is None else float(value)

    converted = _Material(
        metallic=scalar("metallic", 0.0), roughness=scalar("roughness", 0.5), opacity=scalar("opacity", 1.0)
    )
    texture_shader = _connected_shader(shader, "diffuseColor")
    if texture_shader is None:
        color = _constant(shader, "diffuseColor")
        return converted._replace(color=(0.18, 0.18, 0.18) if color is None else tuple(map(float, color)))
    # The display color is not a fallback for a texture: it's often a random color, to tell the parts apart.
    return converted._replace(**_convert_texture(texture_shader))


def _constant(shader: Any, name: str) -> Any:
    """Get the value of a shader input, following the inputs of the material but not the outputs of the textures."""
    shader_input = shader.GetInput(name)
    attributes = shader_input.GetValueProducingAttributes() if shader_input else []
    return attributes[0].Get() if attributes and UsdShade.Input.IsInput(attributes[0]) else None


def _connected_shader(shader: Any, name: str) -> Any:
    """Get the shader whose output is connected to a shader input."""
    shader_input = shader.GetInput(name)
    attributes = shader_input.GetValueProducingAttributes() if shader_input else []
    return UsdShade.Shader(attributes[0].GetPrim()) if attributes and UsdShade.Output.IsOutput(attributes[0]) else None


def _convert_texture(shader: Any) -> dict[str, Any]:
    """Get the texture fields of a material from a UsdUVTexture, and from the shaders of its coordinates."""
    asset_path = _constant(shader, "file")
    if shader.GetIdAttr().Get() != "UsdUVTexture" or not asset_path or not asset_path.path:
        return {}
    # the path is relative to the layer which has it. It's only resolved if the file exists
    file = shader.GetInput("file").GetValueProducingAttributes()[0]
    layer = next(spec.layer for spec in file.GetPropertyStack() if spec.default is not None)
    fields: dict[str, Any] = {"texture": asset_path.resolvedPath or layer.ComputeAbsolutePath(asset_path.path)}
    coordinates = _connected_shader(shader, "st")
    if coordinates and coordinates.GetIdAttr().Get() == "UsdTransform2d":
        scale, rotation, translation = (_constant(coordinates, name) for name in ("scale", "rotation", "translation"))
        fields["uv_transform"] = (*(scale or (1.0, 1.0)), rotation or 0.0, *(translation or (0.0, 0.0)))
        coordinates = _connected_shader(coordinates, "in")
    if coordinates and (uv_name := _constant(coordinates, "varname")):
        fields["uv_name"] = str(uv_name)
    return fields


def _display_material(usd_mesh: Any, time: Any) -> _Material:
    colors = usd_mesh.GetDisplayColorPrimvar().Get(time)
    return _Material(color=tuple(map(float, colors[0]))) if colors else _Material()


def _missing_textures(scene: trimesh.Scene, local_dir: str) -> list[str]:
    """List the paths, relative to the local directory, of the textures to download."""
    textures = {mesh.metadata["texture"] for mesh in scene.geometry.values()} - {None}
    missing = {os.path.relpath(path, local_dir) for path in textures if "[" not in path and not os.path.exists(path)}
    return sorted(missing)[:USD_MAX_FILES]


def _add_textures(scene: trimesh.Scene, local_dir: str) -> trimesh.Scene:
    """Add the textures to the materials. Without its texture, a material keeps its neutral color."""

    @cache
    def open_texture(path: str) -> Optional[PILImage.Image]:
        if not _is_in_directory(path, local_dir):
            return None
        asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path))
        if asset is None:
            return None
        try:
            image: PILImage.Image = PILImage.open(BytesIO(asset.GetBuffer()))
            size = (MESH_THUMBNAIL_MAX_TEXTURE_SIZE, MESH_THUMBNAIL_MAX_TEXTURE_SIZE)
            image.draft("RGB", size)
            # the opacity is the one of the material, not the one of the image
            image = image.convert("RGB")
            image.thumbnail(size)
            return image
        except Exception:
            logging.warning("Cannot read a USD texture.", exc_info=True)
            return None

    for mesh in scene.geometry.values():
        texture = open_texture(mesh.metadata["texture"]) if mesh.metadata["texture"] else None
        if texture is not None:
            material = mesh.visual.material
            material.baseColorTexture = texture
            material.baseColorFactor = [1.0, 1.0, 1.0, material.baseColorFactor[3] / 255]
    return scene


def _serve_cell(connection: Connection, timeout: float) -> None:
    """Answer the requests of one cell: "layer" for each of its layers, "scene", then "render"."""
    # Hold discovered layers until the stage has reused them, and the scene until it's rendered.
    layers: list[Any] = []
    scenes: list[trimesh.Scene] = []
    while True:
        command, path, local_dir = json.loads(connection.recv_bytes(64 * 1024))
        # The signal kills the process, even inside OpenUSD, and even if the parent process is gone.
        signal.setitimer(signal.ITIMER_REAL, timeout)
        if command == "layer":
            layers.append(Sdf.Layer.FindOrOpen(path))
            response = json.dumps(list(layers[-1].GetCompositionAssetDependencies())).encode()
        elif command == "scene":
            scenes.append(load_usd_scene(path, local_dir))
            layers.clear()
            response = json.dumps(_missing_textures(scenes[0], local_dir)).encode()
        else:
            response = render_mesh(lambda: _add_textures(scenes.pop(), local_dir), lighting=USD_LIGHTING)
        connection.send_bytes(RESPONSE_OK + response)
        # The requests of a cell share its time budget. The time of the downloads doesn't count.
        timeout, _ = signal.setitimer(signal.ITIMER_REAL, 0)
        if command == "render":
            return


if __name__ == "__main__":
    # Bound what a tiny file can expand to: compressed arrays, references that double at each level, value clips...
    limit = 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with Connection(int(sys.argv[1])) as connection:
        try:
            while True:
                _serve_cell(connection, timeout=float(sys.argv[2]))
        except EOFError:
            sys.exit(0)
        except Exception as err:
            reason = " ".join(f"{type(err).__name__}: {err}".split())
            connection.send_bytes(RESPONSE_ERROR + reason[:1000].encode(errors="replace"))
            sys.exit(1)
