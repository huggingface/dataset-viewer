# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

"""Convert OpenUSD files (.usd, .usda, .usdc and .usdz) to trimesh scenes.

trimesh doesn't read USD: the thumbnail of a USD cell is rendered from the trimesh scene it's converted to. The
viewer renders the USD file itself.

Only the geometry and the base colors are converted: the visible meshes of the stage, with their transforms,
their instances, and the constant values of their UsdPreviewSurface materials (or their displayColor). The
textures, the MDL materials, the point instancers, the lights and the cameras are ignored.
"""

import json
import logging
import os
import resource
import sys
from multiprocessing.connection import Connection
from typing import Any, NamedTuple, Optional

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdShade

from libcommon.viewer_utils.asset import render_mesh

# The color of the meshes without a material nor a displayColor
USD_DEFAULT_COLOR = (0.7, 0.7, 0.7)
# A few kilobytes of references can compose an exponential number of prims, before any of them can be counted on
# the stage: their number is bounded from the layers before composing them (see _check_composed_prims). A composed
# prim takes about 3.5 KB: 100k prims are about 350 MB, and our 57 MB Sandflow sample has about 12k.
USD_MAX_PRIMS = 100_000
USD_MAX_TRIANGLES = 20_000_000


class _MeshPart(NamedTuple):
    vertices: np.ndarray
    normals: Optional[np.ndarray]
    faces: np.ndarray
    color: tuple[float, ...]


def load_usd_scene(path: str, local_dir: str) -> trimesh.Scene:
    """Load a local USD file as a trimesh scene: Y up and in meters, like glTF.

    The files it composes must be in local_dir, where the files of the cell are: USD resolves the absolute and
    relative paths of the composition arcs on the local disk, where other files must not be read from.
    """
    checked_layers = _check_composed_prims(path, local_dir)
    stage = Usd.Stage.Open(path)
    del checked_layers
    if stage is None:
        raise ValueError("The USD file cannot be opened.")
    local_root = os.path.join(os.path.realpath(local_dir), "")
    for layer in stage.GetUsedLayers():
        # the layers of a .usdz package are "package.usdz[layer.usd]", and the anonymous layers have no path
        layer_path = layer.realPath.split("[", 1)[0]
        if layer_path and not os.path.realpath(layer_path).startswith(local_root):
            raise ValueError("The USD file composes a file out of the dataset.")
    time = Usd.TimeCode.EarliestTime()
    xform_cache = UsdGeom.XformCache(time)
    root_transform = np.diag([UsdGeom.GetStageMetersPerUnit(stage)] * 3 + [1.0])
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        # a rotation of -90 degrees around X: Z up becomes Y up
        root_transform = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]) @ root_transform

    scene = trimesh.Scene()
    # the meshes of the instances are the same prims of a prototype: they are converted once, and added to the
    # scene with the transform of each instance. An instance can inherit another material from its ancestors.
    prototypes: dict[str, list[_MeshPart]] = {}
    colors: dict[str, Optional[tuple[float, ...]]] = {}
    groups: dict[tuple[bytes, tuple[float, ...], bool], list[_MeshPart]] = {}
    total_triangles = 0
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
        total_triangles += sum(len(part.faces) for part in parts)
        if total_triangles > USD_MAX_TRIANGLES:
            raise ValueError(f"The USD file contains more than {USD_MAX_TRIANGLES} triangles.")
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


def _check_composed_prims(path: str, local_dir: str) -> list[Any]:
    """Raise a ValueError if the stage of a USD file can compose more than USD_MAX_PRIMS prims.

    Composing the stage takes memory for every prim it composes, and a few kilobytes of layers where each prim
    references the next one twice compose billions of them: the stage would run out of memory before any of
    them can be counted. The number is bounded from the layers instead, which only takes the memory of their
    specs: every prim spec, plus everything its arcs (references, payloads, inherits, specializes, in all its
    variants) can bring. An arc to a prim of another layer counts the layer stack of that layer, and an arc to
    a prim of the same layer stack counts every layer of the cell: it's more than USD composes, never less. The
    counts of the specs are shared between the arcs that target them, so it doesn't take exponential time.

    Refuse existing layers outside local_dir before composition. Keep the opened layers alive so the stage
    can reuse them without parsing them again.
    """
    local_root = os.path.join(os.path.realpath(local_dir), "")
    layers: dict[str, Optional[Sdf.Layer]] = {}

    def open_layer(anchor: Optional[Sdf.Layer], asset_path: str) -> Optional[Sdf.Layer]:
        layer_path = anchor.ComputeAbsolutePath(asset_path) if anchor is not None else asset_path
        if layer_path not in layers:
            resolved = os.path.realpath(layer_path.split("[", 1)[0])
            if resolved.startswith(local_root):
                layers[layer_path] = Sdf.Layer.FindOrOpen(layer_path)
            elif os.path.exists(resolved):
                raise ValueError("The USD file composes a file out of the dataset.")
            else:
                layers[layer_path] = None
        return layers[layer_path]

    root = open_layer(None, path)
    if root is None:
        raise ValueError("The USD file cannot be opened.")
    # every layer the stage can compose, before counting anything
    all_layers, to_visit = {root.identifier: root}, [root]
    while to_visit:
        layer = to_visit.pop()
        for asset_path in layer.GetCompositionAssetDependencies():
            dependency = open_layer(layer, asset_path) if asset_path else None
            if dependency is not None and dependency.identifier not in all_layers:
                all_layers[dependency.identifier] = dependency
                to_visit.append(dependency)

    def layer_stack(layer: Sdf.Layer, seen: frozenset[str] = frozenset()) -> list[Sdf.Layer]:
        stack = [layer]
        for sublayer_path in layer.subLayerPaths:
            sublayer = open_layer(layer, sublayer_path) if sublayer_path else None
            if sublayer is not None and sublayer.identifier not in seen | {layer.identifier}:
                stack += layer_stack(sublayer, seen | {layer.identifier})
        return stack

    counts: dict[tuple[str, str], int] = {}

    def count_arc(layer: Sdf.Layer, asset_path: str, prim_path: Sdf.Path) -> int:
        if not asset_path:
            return _bounded(sum(count_spec(any_layer, prim_path) for any_layer in all_layers.values()))
        target = open_layer(layer, asset_path)
        if target is None:
            return 0
        if prim_path.isEmpty:
            if not target.defaultPrim:
                return 0
            prim_path = Sdf.Path.absoluteRootPath.AppendChild(target.defaultPrim)
        return _bounded(sum(count_spec(stack_layer, prim_path) for stack_layer in layer_stack(target)))

    def count_spec(layer: Sdf.Layer, prim_path: Sdf.Path) -> int:
        key = (layer.identifier, str(prim_path))
        if key not in counts:
            # a cycle of arcs adds nothing: USD doesn't compose it either
            counts[key] = 0
            spec = None if prim_path.isEmpty else layer.GetPrimAtPath(prim_path)
            counts[key] = 0 if spec is None else _bounded(1 + count_contents(layer, spec))
        return counts[key]

    def count_contents(layer: Sdf.Layer, spec: Sdf.PrimSpec) -> int:
        # a clip template can make the stage generate the paths of billions of clip files: a thumbnail doesn't
        # need the values that clips animate
        if spec.HasInfo("clips") or spec.HasInfo("clipSets"):
            raise ValueError("The USD file has value clips, which are not supported.")
        total = sum(count_spec(layer, child.path) for child in spec.nameChildren)
        for field in ("references", "payload"):
            for arc in _list_op_items(spec, field):
                total += count_arc(layer, arc.assetPath, arc.primPath)
        for field in ("inheritPaths", "specializes"):
            for arc_path in _list_op_items(spec, field):
                total += count_arc(layer, "", arc_path)
        for variant_set in spec.variantSets.values():
            for variant in variant_set.variants.values():
                total += count_contents(layer, variant.primSpec)
        return _bounded(total)

    try:
        _bounded(sum(count_spec(layer, prim.path) for layer in layer_stack(root) for prim in layer.rootPrims))
    except RecursionError as err:
        raise ValueError("The USD file nests its prims too deeply.") from err
    return list(all_layers.values())


def _bounded(count: int) -> int:
    if count > USD_MAX_PRIMS:
        raise ValueError(f"The USD file composes more than {USD_MAX_PRIMS} prims.")
    return count


def _list_op_items(spec: Any, field: str) -> list[Any]:
    """The items a list op field of a prim spec (e.g its references) can add, whatever its operations.

    The field is only read if it's authored: reading it builds a proxy, which is slow for the prims without arcs.
    """
    if not spec.HasInfo(field):
        return []
    list_op = spec.GetInfo(field)
    return [*list_op.explicitItems, *list_op.prependedItems, *list_op.appendedItems, *list_op.addedItems]


def _prototype_path(prim: Any) -> str:
    """The path of a prim, or of the prim of its prototype if it's in an instance: the same for all the instances."""
    return str(prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath())


def _is_rendered(imageable: Any, time: Any) -> bool:
    """Is a prim visible in a render: not invisible, and not a guide or a proxy (like a collision mesh)?"""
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

    # the authored normals keep the hard edges of the mesh: without them, the normals are smoothed over the faces
    # which share a point
    normals_primvar = UsdGeom.PrimvarsAPI(usd_mesh.GetPrim()).GetPrimvar("normals")
    if normals_primvar and normals_primvar.HasValue():
        normals, interpolation = normals_primvar.ComputeFlattened(time), normals_primvar.GetInterpolation()
    else:
        normals, interpolation = usd_mesh.GetNormalsAttr().Get(time), usd_mesh.GetNormalsInterpolation()
    normals = np.asarray(normals if normals is not None else [], dtype=np.float64).reshape(-1, 3)

    mesh_color = material_color or _display_color(usd_mesh, time)
    subsets = UsdShade.MaterialBindingAPI(usd_mesh.GetPrim()).GetMaterialBindSubsets()
    left_handed = usd_mesh.GetOrientationAttr().Get(time) == UsdGeom.Tokens.leftHanded
    # For small triangle meshes with per-corner normals, keeping a vertex per corner is cheaper
    # than deduplicating the point/normal pairs and remapping every face.
    if (
        len(indices) <= 3 * 1024
        and interpolation == UsdGeom.Tokens.faceVarying
        and len(normals) == len(indices)
        and not subsets
        and (counts == 3).all()
    ):
        faces = np.arange(len(indices)).reshape(-1, 3)
        return [_MeshPart(points[indices], normals, faces[:, ::-1] if left_handed else faces, mesh_color)]

    # the polygons are triangulated as fans: the triangle k of a polygon has its corners 0, k + 1 and k + 2 (the
    # corners are the items of faceVertexIndices)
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
    elif (interpolation == UsdGeom.Tokens.faceVarying and len(normals) == len(indices)) or (
        interpolation == UsdGeom.Tokens.uniform and len(normals) == len(counts)
    ):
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
        parts.append(
            _MeshPart(
                vertices[used], None if vertex_normals is None else vertex_normals[used], faces.reshape(-1, 3), color
            )
        )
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
    mesh.visual = trimesh.visual.TextureVisuals(material=material)  # type: ignore[no-untyped-call]
    return mesh


def _material_color(material: Any) -> Optional[tuple[float, ...]]:
    """Return the constant (red, green, blue, metallic, roughness, opacity) of a UsdPreviewSurface material.

    None if the material is not a UsdPreviewSurface, or if its diffuse color comes from a texture.
    """
    if not material:
        return None
    shader = material.ComputeSurfaceSource()[0]
    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
        return None

    def constant(name: str, default: Any) -> Any:
        shader_input = shader.GetInput(name)
        if not shader_input:
            return default
        # the value can be authored on the shader, or on an input of the material it's connected to: it's not a
        # constant if it's the output of another shader, like a texture
        attributes = shader_input.GetValueProducingAttributes()
        if not attributes or not UsdShade.Input.IsInput(attributes[0]):
            return None
        value = attributes[0].Get()
        return default if value is None else value

    diffuse_color = constant("diffuseColor", (0.18, 0.18, 0.18))
    if diffuse_color is None:
        return None
    metallic, roughness, opacity = constant("metallic", 0.0), constant("roughness", 0.5), constant("opacity", 1.0)
    return (
        *(float(c) for c in diffuse_color),
        float(metallic or 0.0),
        float(0.5 if roughness is None else roughness),
        float(1.0 if opacity is None else opacity),
    )


def _display_color(usd_mesh: Any, time: Any) -> tuple[float, ...]:
    """Return the color of a mesh without material: its displayColor, or a default gray."""
    colors = usd_mesh.GetDisplayColorPrimvar().Get(time)
    color = tuple(float(c) for c in colors[0]) if colors else USD_DEFAULT_COLOR
    return (*color, 0.0, 0.5, 1.0)


def _serve(connection: Connection) -> None:
    # Hold the layers opened for discovery so the stage can reuse them without parsing them twice.
    layers = []
    while True:
        try:
            message = connection.recv_bytes(64 * 1024)
        except EOFError:
            return
        path, local_dir = json.loads(message)
        if local_dir is None:
            layer = Sdf.Layer.FindOrOpen(path)
            if layer is None:
                raise ValueError("Cannot open USD layer.")
            layers.append(layer)
            connection.send_bytes(json.dumps(list(layer.GetCompositionAssetDependencies())).encode())
            del layer
        else:
            thumbnail = render_mesh(lambda: load_usd_scene(path, local_dir))
            layers.clear()
            connection.send_bytes(thumbnail)
            del thumbnail


if __name__ == "__main__":
    # A compressed array can exhaust memory inside OpenUSD before Python can check its length.
    limit = 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with Connection(int(sys.argv[1])) as connection:
        try:
            _serve(connection)
        except Exception:
            logging.exception("Could not render USD thumbnail")
            sys.exit(1)
