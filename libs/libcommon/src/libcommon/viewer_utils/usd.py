# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Convert visible USD meshes and instances to trimesh for thumbnails.

Only constant UsdPreviewSurface values and display colors are used. The viewer gets the original file.
"""

import json
import os
import resource
import signal
import sys
from multiprocessing.connection import Connection
from typing import Any, NamedTuple, Optional

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdShade

from libcommon.viewer_utils.asset import render_mesh
from libcommon.viewer_utils.usd_renderer import RESPONSE_ERROR, RESPONSE_OK

USD_DEFAULT_COLOR = (0.14, 0.14, 0.14)
# More light from the sides brings out the relief of the untextured surfaces.
USD_THUMBNAIL_LIGHTS = [((-1.0, 1.0, 0.3), 3.0), ((1.0, -0.5, 0.3), 1.75), ((1.0, 0.5, -1.0), 3.0)]


class _MeshPart(NamedTuple):
    vertices: np.ndarray
    normals: Optional[np.ndarray]
    faces: np.ndarray
    color: tuple[float, ...]


def load_usd_scene(path: str, local_dir: str) -> trimesh.Scene:
    """Convert the stage to glTF coordinates (Y up, in meters)."""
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
    colors: dict[str, Optional[tuple[float, ...]]] = {}
    groups: dict[tuple[bytes, tuple[float, ...], bool], list[_MeshPart]] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or not _is_rendered(UsdGeom.Imageable(prim), time):
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        material_key = _prototype_path(material.GetPrim()) if material else ""
        if material_key not in colors:
            colors[material_key] = _material_color(material)
        mesh_key = f"{_prototype_path(prim)}@{material_key}"
        parts = prototypes.get(mesh_key)
        if parts is None:
            parts = _convert_mesh(UsdGeom.Mesh(prim), time, colors[material_key])
            if prim.IsInstanceProxy():
                prototypes[mesh_key] = parts
        # USD matrices transform row vectors: the transpose is the matrix of the column vectors of trimesh
        transform = root_transform @ np.array(xform_cache.GetLocalToWorldTransform(prim)).T
        for index, part in enumerate(parts):
            # Thousands of tiny meshes can share one draw call. Preserve instancing and transparency order.
            if not prim.IsInstanceProxy() and part.color[-1] == 1 and len(part.faces) < 10_000:
                groups.setdefault((transform.tobytes(), part.color, part.normals is None), []).append(part)
                continue
            geom_name, node_name = f"{mesh_key}#{index}", f"{prim.GetPath()}#{index}"
            if geom_name in scene.geometry:
                scene.graph.update(frame_to=node_name, matrix=transform, geometry=geom_name)  # type: ignore[no-untyped-call]
            else:
                scene.add_geometry(
                    _colored_mesh([part]), geom_name=geom_name, node_name=node_name, transform=transform
                )
    for (matrix, _, _), group in groups.items():
        scene.add_geometry(_colored_mesh(group), transform=np.frombuffer(matrix, dtype=np.float64).reshape(4, 4))
    if scene.is_empty:
        raise ValueError("The USD file doesn't contain any visible mesh.")
    return scene


def _open_stage(path: str, local_dir: str) -> Usd.Stage:
    """Open the stage, unless it composes files out of the local directory: USD resolves absolute and parent paths."""
    stage = Usd.Stage.Open(path)
    local_root = os.path.join(os.path.realpath(local_dir), "")
    for layer in stage.GetUsedLayers():
        # the layers of a package have paths like "package.usdz[layer.usd]"
        if layer.realPath and not os.path.realpath(layer.realPath.split("[", 1)[0]).startswith(local_root):
            raise ValueError("The USD file composes a file out of the dataset.")
    return stage


def _prototype_path(prim: Any) -> str:
    return str(prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath())


def _is_rendered(imageable: Any, time: Any) -> bool:
    return imageable.ComputeVisibility(time) != UsdGeom.Tokens.invisible and imageable.ComputePurpose() in (
        UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render,
    )


def _convert_mesh(usd_mesh: Any, time: Any, material_color: Optional[tuple[float, ...]]) -> list[_MeshPart]:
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

    mesh_color = material_color or _display_color(usd_mesh, time)
    subsets = UsdShade.MaterialBindingAPI(usd_mesh.GetPrim()).GetMaterialBindSubsets()
    left_handed = usd_mesh.GetOrientationAttr().Get(time) == UsdGeom.Tokens.leftHanded
    per_corner = interpolation == UsdGeom.Tokens.faceVarying and len(normals) == len(indices)
    # For small triangle meshes, one vertex per corner is cheaper than deduplicating normals.
    if per_corner and not subsets and len(indices) <= 3 * 1024 and (counts == 3).all():
        faces = np.arange(len(indices)).reshape(-1, 3)
        return [_MeshPart(points[indices], normals, faces[:, ::-1] if left_handed else faces, mesh_color)]

    # Fan triangulation uses corners 0, k + 1 and k + 2 of each polygon.
    triangle_counts = np.maximum(counts - 2, 0)
    polygon_of_triangles = np.repeat(np.arange(len(counts)), triangle_counts)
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
            normals = normals[np.repeat(np.arange(len(counts)), counts)]
        vertex_keys, vertex_of_corners = np.unique(np.column_stack([indices, normals]), axis=0, return_inverse=True)
        vertices, vertex_normals = points[vertex_keys[:, 0].astype(np.int64)], vertex_keys[:, 1:]
        triangles = vertex_of_corners.reshape(-1)[corners]
    else:
        vertices, vertex_normals, triangles = points, None, indices[corners]

    # the faces of a subset have the material bound to the subset, the other faces have the one of the mesh
    colors, polygon_colors = [mesh_color], np.zeros(len(counts), dtype=np.int64)
    for subset in subsets:
        subset_color = _material_color(UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0])
        polygons = np.asarray(subset.GetIndicesAttr().Get(time) or [], dtype=np.int64)
        if subset_color:
            polygon_colors[polygons[(polygons >= 0) & (polygons < len(counts))]] = len(colors)
            colors.append(subset_color)
    triangle_colors = polygon_colors[polygon_of_triangles]
    parts = []
    for color_index, color in enumerate(colors):
        selected = triangles[triangle_colors == color_index]
        if not len(selected):
            continue
        used, faces = np.unique(selected, return_inverse=True)
        part_normals = None if vertex_normals is None else vertex_normals[used]
        parts.append(_MeshPart(vertices[used], part_normals, faces.reshape(-1, 3), color))
    return parts


def _colored_mesh(parts: list[_MeshPart]) -> trimesh.Trimesh:
    """Join parts sharing a material and transform without merging vertices at hard edges."""
    vertices, normals, faces, color = parts[0]
    if len(parts) > 1:
        offsets = np.cumsum([0] + [len(part.vertices) for part in parts[:-1]])
        vertices = np.concatenate([part.vertices for part in parts])
        faces = np.concatenate([part.faces + offset for part, offset in zip(parts, offsets)])
        if normals is not None:
            normals = np.concatenate([part.normals for part in parts if part.normals is not None])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals, process=False)
    *rgb, metallic, roughness, opacity = color
    material = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
        baseColorFactor=[*rgb, opacity],
        metallicFactor=metallic,
        roughnessFactor=roughness,
        alphaMode="BLEND" if opacity < 1 else "OPAQUE",
        # the winding of the faces of many USD files is inconsistent
        doubleSided=True,
    )
    # without texture coordinates, the material would be replaced by vertex colors, which are not metallic nor rough
    uv = np.zeros((len(vertices), 2))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)  # type: ignore[no-untyped-call]
    return mesh


def _material_color(material: Any) -> Optional[tuple[float, ...]]:
    """Get constant RGB, metallic, roughness and opacity from a UsdPreviewSurface."""
    if not material:
        return None
    shader = material.ComputeSurfaceSource()[0]
    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
        return None

    def constant(name: str, default: Any) -> Any:
        shader_input = shader.GetInput(name)
        if not shader_input:
            return default
        # Follow material inputs but ignore texture outputs.
        attributes = shader_input.GetValueProducingAttributes()
        if not attributes or not UsdShade.Input.IsInput(attributes[0]):
            return None
        value = attributes[0].Get()
        return default if value is None else value

    diffuse_color = constant("diffuseColor", (0.18, 0.18, 0.18))
    if diffuse_color is None:
        return None

    def scalar(name: str, default: float) -> float:
        value = constant(name, default)
        return default if value is None else float(value)

    return (*map(float, diffuse_color), scalar("metallic", 0.0), scalar("roughness", 0.5), scalar("opacity", 1.0))


def _display_color(usd_mesh: Any, time: Any) -> tuple[float, ...]:
    colors = usd_mesh.GetDisplayColorPrimvar().Get(time)
    color = tuple(float(c) for c in colors[0]) if colors else USD_DEFAULT_COLOR
    return (*color, 0.0, 0.5, 1.0)


def _serve_cell(connection: Connection, timeout: float) -> None:
    """Answer the requests of one cell: the dependencies of each of its layers, then the thumbnail."""
    # Hold discovered layers until the stage has reused them.
    layers = []
    while True:
        path, local_dir = json.loads(connection.recv_bytes(64 * 1024))
        # The signal kills the process, even inside OpenUSD, and even if the parent process is gone.
        signal.setitimer(signal.ITIMER_REAL, timeout)
        if local_dir is not None:
            response = render_mesh(lambda: load_usd_scene(path, local_dir), lights=USD_THUMBNAIL_LIGHTS)
        else:
            layers.append(Sdf.Layer.FindOrOpen(path))
            response = json.dumps(list(layers[-1].GetCompositionAssetDependencies())).encode()
        connection.send_bytes(RESPONSE_OK + response)
        # The requests of a cell share its time budget. The time of the downloads doesn't count.
        timeout, _ = signal.setitimer(signal.ITIMER_REAL, 0)
        if local_dir is not None:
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
