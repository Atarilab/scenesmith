"""Native pose-locked photorealistic Blender scene assembler.

Constructs ``photoreal/house_photoreal.blend`` directly from SceneSmith's
settled state (``house_state_settled.json`` or ``house_state.json``) and source
SDF/GLTF/AmbientCG assets—bypassing Drake's stripped glTF dump—so that:
- Every object pose matches the MuJoCo & Isaac Lab settled physics state 1:1.
- Full PBR texture maps (Color, Normal, Roughness, Metallic, AO, Displacement)
  are wired cleanly into Cycles Principled BSDF graphs.
- Visual-only architectural realism (ceilings, baseboards, architectural glass,
  subtle edge bevels) enhances lighting and reflections without modifying
  simulator collision geometry.
- The resulting ``.blend`` is organized into semantic collections, configured
  for Cycles OptiX GPU + AgX color management + Nishita/HDRI + window portals +
  practical interior lighting, and packed with ``pack_all()`` for portability.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any

import numpy as np

from scenesmith.agent_utils.materials import infer_material_from_name
from scenesmith.photoreal_blender.config import PhotorealBlenderConfig

console_logger = logging.getLogger(__name__)


def _parse_sdf_xml(sdf_path: Path) -> ET.ElementTree:
    content = sdf_path.read_text(encoding="utf-8")
    if "drake:" in content and "xmlns:drake" not in content:
        for version in ("1.7", "1.8", "1.9", "1.10", "1.11"):
            content = content.replace(
                f'<sdf version="{version}">',
                f'<sdf version="{version}" xmlns:drake="http://drake.mit.edu">',
            )
    return ET.ElementTree(ET.fromstring(content))


def _parse_pose_text(pose_elem: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (translation [3], rotation_matrix [3, 3]) from an SDF <pose> element."""
    if pose_elem is None or not pose_elem.text:
        return np.zeros(3), np.eye(3)
    vals = [float(v) for v in pose_elem.text.split()]
    t = np.array(vals[:3], dtype=float)
    if len(vals) >= 6:
        r, p, y = vals[3], vals[4], vals[5]
        cx, sx = math.cos(r), math.sin(r)
        cy, sy = math.cos(p), math.sin(p)
        cz, sz = math.cos(y), math.sin(y)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
    else:
        R = np.eye(3)
    return t, R


def _quat_wxyz_to_mat3(q: list[float]) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _pose_to_mat4(t: np.ndarray, R: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=float)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def _transform_dict_to_mat4(
    td: dict[str, Any] | None, offset_xyz: np.ndarray | None = None
) -> np.ndarray:
    td = td or {}
    t = np.array(td.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    if offset_xyz is not None:
        t = t + offset_xyz
    q = td.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0])
    return _pose_to_mat4(t, _quat_wxyz_to_mat3(q))


def _resolve_scene_path(
    path_str: str | None,
    scene_dir: Path,
    room_id: str | None = None,
) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p.resolve()
    # Handle moved scene directories by rebasing after scene_NNN/ or room_*/.
    parts = p.parts
    for i, part in enumerate(parts):
        if part.startswith("scene_") and i + 1 < len(parts):
            cand = scene_dir / Path(*parts[i + 1 :])
            if cand.exists():
                return cand.resolve()
    if not p.is_absolute():
        if room_id:
            room_cand = (scene_dir / f"room_{room_id}" / p).resolve()
            if room_cand.exists():
                return room_cand
        cand = (scene_dir / p).resolve()
        if cand.exists():
            return cand
    return None


def _resolve_sdf_mesh_uri(uri: str, sdf_dir: Path, scene_dir: Path) -> Path | None:
    if not uri.startswith("package://"):
        cand = (sdf_dir / uri).resolve()
        return cand if cand.exists() else None
    pkg_path = uri[len("package://") :]
    if pkg_path.startswith("scene/"):
        cand = (scene_dir / pkg_path[len("scene/") :]).resolve()
        if cand.exists():
            return cand
    parts = pkg_path.split("/", 1)
    if len(parts) == 2:
        pkg_name, rel = parts
        for parent in (
            sdf_dir.parent,
            sdf_dir.parent.parent,
            sdf_dir.parent.parent.parent,
        ):
            for c in (parent / rel, parent / pkg_name / rel):
                if c.exists():
                    return c.resolve()
    cand = (sdf_dir / pkg_path).resolve()
    return cand if cand.exists() else None


def _read_physics_material(
    sdf_path: Path, metadata: dict[str, Any] | None, fallback_name: str
) -> str:
    if metadata and metadata.get("material"):
        return str(metadata["material"])
    meta_file = sdf_path.parent / "physics_metadata.json"
    if meta_file.exists():
        try:
            mat = json.loads(meta_file.read_text(encoding="utf-8")).get("material")
            if mat:
                return str(mat)
        except Exception:
            pass
    return infer_material_from_name(fallback_name, default="wood")


def _extract_sdf_visuals(sdf_path: Path, scene_dir: Path) -> list[dict[str, Any]]:
    """Extract all visual mesh entries with model-frame transforms and scales from SDF."""
    tree = _parse_sdf_xml(sdf_path)
    model = tree.getroot().find(".//model")
    if model is None:
        return []
    visuals: list[dict[str, Any]] = []
    for link in model.findall("./link"):
        link_name = link.get("name", "link")
        lt, lR = _parse_pose_text(link.find("pose"))
        M_link = _pose_to_mat4(lt, lR)
        for vis in link.findall("visual"):
            vis_name = vis.get("name", "visual")
            vt, vR = _parse_pose_text(vis.find("pose"))
            M_vis = M_link @ _pose_to_mat4(vt, vR)
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            uri_el = mesh_el.find("uri")
            if uri_el is None or not uri_el.text:
                continue
            mesh_path = _resolve_sdf_mesh_uri(
                uri_el.text.strip(), sdf_path.parent, scene_dir
            )
            if mesh_path is None:
                continue
            scale_el = mesh_el.find("scale")
            if scale_el is not None and scale_el.text:
                svals = [float(x) for x in scale_el.text.split()]
                scale = svals if len(svals) == 3 else [svals[0]] * 3
            else:
                scale = [1.0, 1.0, 1.0]
            visuals.append(
                {
                    "link_name": link_name,
                    "visual_name": vis_name,
                    "mesh_path": mesh_path,
                    "model_matrix": M_vis,
                    "scale": scale,
                }
            )
    return visuals


def _get_or_create_collection(
    name: str, parent: "bpy.types.Collection | None" = None
) -> "bpy.types.Collection":
    import bpy

    if name in bpy.data.collections:
        return bpy.data.collections[name]
    coll = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(coll)
    else:
        parent.children.link(coll)
    return coll


def _import_mesh_into_collection(
    mesh_path: Path,
    world_matrix: np.ndarray,
    scale: list[float],
    collection: "bpy.types.Collection",
    name_prefix: str,
) -> list["bpy.types.Object"]:
    """Import GLTF/GLB/OBJ mesh directly into Blender and apply exact world transform."""
    import bpy

    from mathutils import Matrix

    before = set(bpy.data.objects)
    suffix = mesh_path.suffix.lower()
    if suffix in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(mesh_path))
    else:
        return []

    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        return []

    # Wrap imported roots under a clean parent Empty carrying world_matrix * diag(scale).
    roots = [obj for obj in imported if obj.parent is None]
    scale_mat = np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.0])
    final_M = world_matrix @ scale_mat
    bl_mat = Matrix(final_M.tolist())

    for idx, root in enumerate(roots):
        root.matrix_world = bl_mat @ root.matrix_world
        root.name = f"{name_prefix}_{idx}" if len(roots) > 1 else name_prefix

    mesh_objs: list[bpy.types.Object] = []
    for obj in imported:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        collection.objects.link(obj)
        if obj.type == "MESH":
            mesh_objs.append(obj)
    return mesh_objs


def _create_box_object(
    name: str,
    size_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float],
    collection: "bpy.types.Collection",
    material: "bpy.types.Material | None" = None,
    uv_scale: float = 1.0,
) -> "bpy.types.Object":
    """Create a box mesh with clean metric box-projected UVs in Blender."""
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(name=name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size_xyz
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x / uv_scale, co.y / uv_scale)
            elif ay >= ax and ay >= az:
                loop[uv_layer].uv = (co.x / uv_scale, co.z / uv_scale)
            else:
                loop[uv_layer].uv = (co.y / uv_scale, co.z / uv_scale)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name=name, object_data=mesh)
    obj.location = center_xyz
    collection.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    return obj


def _build_matte_architectural_material(
    name: str,
    rgba: tuple[float, float, float, float],
    roughness: float = 0.85,
) -> "bpy.types.Material":
    import bpy

    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.04
    return mat


def _add_room_ceiling_and_baseboards(
    room_id: str,
    room_center_xy: tuple[float, float],
    room_w: float,
    room_d: float,
    wall_height: float,
    wall_thickness: float,
    openings: list[dict[str, Any]],
    ceilings_coll: "bpy.types.Collection",
    trim_coll: "bpy.types.Collection",
    add_ceilings: bool,
    add_baseboards: bool,
    ceiling_mat_dir: Path | None = None,
    industrial: bool = False,
) -> None:
    """Create visual-only ceiling slab and door-aware baseboards for a room."""
    from scenesmith.photoreal_blender.material_enhancer import (
        apply_smooth_shading_and_bevel,
        build_full_ambientcg_material,
    )

    cx, cy = room_center_xy
    if add_ceilings:
        if ceiling_mat_dir is not None and ceiling_mat_dir.exists():
            ceil_mat = build_full_ambientcg_material(
                name=f"Ceiling_{room_id}",
                material_dir=ceiling_mat_dir,
                uv_scale_multiplier=1.0,
            )
        else:
            ceil_mat = _build_matte_architectural_material(
                name="PhotorealCeilingPlaster",
                rgba=(0.88, 0.87, 0.85, 1.0),
                roughness=0.88,
            )
        slab_thickness = 0.08
        ceil_obj = _create_box_object(
            name=f"ceiling_{room_id}",
            size_xyz=(
                room_w + wall_thickness * 2.0,
                room_d + wall_thickness * 2.0,
                slab_thickness,
            ),
            center_xyz=(cx, cy, wall_height + slab_thickness * 0.5),
            collection=ceilings_coll,
            material=ceil_mat,
            uv_scale=1.0,
        )
        apply_smooth_shading_and_bevel(ceil_obj, is_architectural=True, add_bevel=False)

    if not add_baseboards:
        return

    trim_mat = _build_matte_architectural_material(
        name="PhotorealBaseboardTrim",
        rgba=(0.09, 0.11, 0.13, 1.0) if industrial else (0.90, 0.89, 0.86, 1.0),
        roughness=0.42,
    )
    trim_h = 0.085
    trim_t = 0.014

    # Map passable door/open intervals per wall direction so baseboards never cross doorways.
    blocked_by_dir: dict[str, list[tuple[float, float]]] = {
        "north": [],
        "south": [],
        "east": [],
        "west": [],
    }
    for op in openings:
        otype = str(op.get("opening_type", "")).lower()
        if otype == "window":
            continue
        wdir = str(op.get("wall_direction", "")).lower()
        pos = float(op.get("position_along_wall", 0.0))
        ow = float(op.get("width", 0.0))
        if wdir in blocked_by_dir and ow > 0:
            blocked_by_dir[wdir].append((pos, pos + ow))

    wall_defs = [
        ("north", room_w, True, cx, cy + room_d * 0.5 - wall_thickness - trim_t * 0.5),
        ("south", room_w, True, cx, cy - room_d * 0.5 + wall_thickness + trim_t * 0.5),
        ("east", room_d, False, cx + room_w * 0.5 - wall_thickness - trim_t * 0.5, cy),
        ("west", room_d, False, cx - room_w * 0.5 + wall_thickness + trim_t * 0.5, cy),
    ]

    for wdir, wlen, is_horiz, base_x, base_y in wall_defs:
        cuts = sorted(blocked_by_dir[wdir])
        cur = 0.0
        segs: list[tuple[float, float]] = []
        for s, e in cuts:
            if s > cur + 0.05:
                segs.append((cur, min(s, wlen)))
            cur = max(cur, e)
        if cur < wlen - 0.05:
            segs.append((cur, wlen))

        for sidx, (s, e) in enumerate(segs):
            seg_len = e - s
            if seg_len < 0.08:
                continue
            mid_along = s + seg_len * 0.5 - wlen * 0.5
            if is_horiz:
                size = (seg_len, trim_t, trim_h)
                pos = (base_x + mid_along, base_y, trim_h * 0.5)
            else:
                size = (trim_t, seg_len, trim_h)
                pos = (base_x, base_y + mid_along, trim_h * 0.5)
            trim_obj = _create_box_object(
                name=f"baseboard_{room_id}_{wdir}_{sidx}",
                size_xyz=size,
                center_xyz=pos,
                collection=trim_coll,
                material=trim_mat,
            )
            apply_smooth_shading_and_bevel(
                trim_obj, is_architectural=True, add_bevel=True, bevel_width_m=0.002
            )


def _add_linear_fixtures(lighting, ceilings) -> None:
    """Make area emitters visible as flush fixtures, hidden with the ceiling."""
    for light in lighting.objects:
        if not light.get("linear_fixture"):
            continue
        x, y, z = light.location
        w, d = light.data.size, light.data.size_y
        housing = _build_matte_architectural_material(
            "FixtureHousing", (0.32, 0.34, 0.35, 1.0), 0.46
        )
        diffuser = _build_matte_architectural_material(
            "FixtureDiffuser", (0.9, 0.9, 0.9, 1.0), 0.32
        )
        # The matched area light supplies the flux. Only show the luminous
        # surface to camera and glossy rays to avoid lighting the room twice.
        bsdf = next(n for n in diffuser.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Emission Color"].default_value = (*light.data.color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 10.0
        _create_box_object(
            light.name + "_housing",
            (w + 0.04, d + 0.04, 0.05),
            (x, y, z + 0.055),
            ceilings,
            housing,
        )
        cover = _create_box_object(
            light.name + "_diffuser", (w, d, 0.02), (x, y, z + 0.02), ceilings, diffuser
        )
        cover.visible_diffuse = False


def _placed_room_center(room: dict[str, Any]) -> tuple[float, float]:
    """Convert the layout's minimum corner to the origin of room-local meshes."""
    x, y = room.get("position", [0.0, 0.0])
    return (
        float(x) + float(room.get("width", 4.0)) / 2,
        float(y) + float(room.get("depth", 4.0)) / 2,
    )


def _extract_window_portals_from_layout(
    layout_dict: dict[str, Any],
    room_positions: dict[str, tuple[float, float]],
    wall_thickness: float,
) -> list[dict[str, Any]]:
    """Compute world-space Cycles window portal placements from HouseLayout JSON."""
    portals: list[dict[str, Any]] = []
    inward_normals = {
        "north": [0.0, -1.0, 0.0],
        "south": [0.0, 1.0, 0.0],
        "east": [-1.0, 0.0, 0.0],
        "west": [1.0, 0.0, 0.0],
    }

    for pr in layout_dict.get("placed_rooms", []):
        rid = pr.get("room_id", "")
        ox, oy = room_positions.get(rid, _placed_room_center(pr))
        rw = float(pr.get("width", 4.0))
        rd = float(pr.get("depth", 4.0))
        for wall in pr.get("walls", []):
            if not wall.get("is_exterior", True):
                continue
            wdir = str(wall.get("direction", "")).lower()
            is_horiz = wdir in ("north", "south")
            wlen = rw if is_horiz else rd
            for op in wall.get("openings", []):
                if str(op.get("opening_type", "")).lower() != "window":
                    continue
                ow = float(op.get("width", 1.2))
                oh = float(op.get("height", 1.2))
                sill = float(op.get("sill_height", 0.9))
                along = (
                    float(op.get("position_along_wall", 0.0)) + ow * 0.5 - wlen * 0.5
                )
                wz = sill + oh * 0.5
                if wdir == "north":
                    wx, wy = ox + along, oy + rd * 0.5 + wall_thickness * 0.25
                elif wdir == "south":
                    wx, wy = ox + along, oy - rd * 0.5 - wall_thickness * 0.25
                elif wdir == "east":
                    wx, wy = ox + rw * 0.5 + wall_thickness * 0.25, oy + along
                else:
                    wx, wy = ox - rw * 0.5 - wall_thickness * 0.25, oy + along
                portals.append(
                    {
                        "room_id": rid,
                        "center": [wx, wy, wz],
                        "width": ow,
                        "height": oh,
                        "inward_normal": inward_normals.get(wdir, [0.0, -1.0, 0.0]),
                    }
                )
    return portals


def build_photoreal_blend_for_scene(
    scene_dir: Path,
    cfg: PhotorealBlenderConfig | None = None,
    output_dir: Path | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble a pose-locked photorealistic Cycles/AgX ``.blend`` and preview renders."""
    import bpy

    from mathutils import Vector

    from scenesmith.photoreal_blender.lighting_and_cameras import (
        add_practical_interior_lights,
        add_window_portals,
        configure_cycles_and_agx,
        create_photoreal_cameras,
        render_photoreal_previews,
        resolve_lighting_preset,
        setup_physical_world,
    )
    from scenesmith.photoreal_blender.material_enhancer import (
        apply_smooth_shading_and_bevel,
        enhance_object_materials_for_cycles,
    )

    config = cfg or PhotorealBlenderConfig()
    scene_root = Path(scene_dir).resolve()
    out_dir = Path(output_dir).resolve() if output_dir else (scene_root / "photoreal")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Locate house_state (prefer settled state for 1:1 simulator pose lock).
    resolved_state_path = state_path
    if resolved_state_path is None:
        candidates = [
            scene_root / "combined_house" / config.state_filename,
            scene_root / "combined_house" / "house_state_settled.json",
            scene_root / "combined_house" / "house_state.json",
        ]
        # Also look for any combined_house_* snapshot if combined_house hasn't been written.
        for snap in sorted(scene_root.glob("combined_house*/house_state*.json")):
            candidates.append(snap)
        resolved_state_path = next((c for c in candidates if c.exists()), None)

    if resolved_state_path is None or not resolved_state_path.exists():
        raise FileNotFoundError(f"No house_state JSON found under {scene_root}")

    state_dict = json.loads(resolved_state_path.read_text(encoding="utf-8"))
    layout_dict = state_dict.get("layout", {})
    if not layout_dict and (scene_root / "house_layout.json").exists():
        layout_dict = json.loads(
            (scene_root / "house_layout.json").read_text(encoding="utf-8")
        )

    # Reset Blender cleanly to empty scene (no default cube, no peach world, no single point light).
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Create semantic Blender collections.
    arch_coll = _get_or_create_collection("Architecture")
    floors_coll = _get_or_create_collection("Floors", arch_coll)
    walls_coll = _get_or_create_collection("Walls", arch_coll)
    ceilings_coll = _get_or_create_collection("Ceilings", arch_coll)
    windows_coll = _get_or_create_collection("Windows", arch_coll)
    trim_coll = _get_or_create_collection("Trim", arch_coll)
    furniture_coll = _get_or_create_collection("Furniture")
    articulated_coll = _get_or_create_collection("Articulated")
    wall_mounted_coll = _get_or_create_collection("WallMounted")
    ceiling_mounted_coll = _get_or_create_collection("CeilingMounted")
    manipulands_coll = _get_or_create_collection("Manipulands")
    lighting_coll = _get_or_create_collection("Lighting")
    cameras_coll = _get_or_create_collection("Cameras")

    # Build room position & dimension lookup from layout.
    room_positions: dict[str, tuple[float, float]] = {}
    room_dims: dict[str, tuple[float, float]] = {}
    room_openings_by_id: dict[str, list[dict[str, Any]]] = {}
    for pr in layout_dict.get("placed_rooms", []):
        rid = pr["room_id"]
        room_positions[rid] = _placed_room_center(pr)
        room_dims[rid] = (float(pr.get("width", 4.0)), float(pr.get("depth", 4.0)))
        ops = []
        for w in pr.get("walls", []):
            wdir = w.get("direction", "")
            for op in w.get("openings", []):
                op_copy = dict(op)
                op_copy["wall_direction"] = wdir
                ops.append(op_copy)
        room_openings_by_id[rid] = ops

    for rs in layout_dict.get("room_specs", []):
        rid = rs["room_id"]
        room_positions.setdefault(
            rid,
            (
                float(rs.get("position", [0, 0])[0]),
                float(rs.get("position", [0, 0])[1]),
            ),
        )
        room_dims.setdefault(
            rid, (float(rs.get("width", 4.0)), float(rs.get("length", 4.0)))
        )

    wall_height = float(layout_dict.get("wall_height", 2.7))
    wall_thickness = float(layout_dict.get("wall_thickness", 0.05))
    room_materials_cfg = layout_dict.get("room_materials", {})
    preset_name, preset_params = resolve_lighting_preset(
        preset_name=config.lighting_preset,
        scene_prompt=str(layout_dict.get("house_prompt", "")),
        seed=config.seed,
    )
    industrial = preset_name == "industrial_bright" and config.upgrade_materials

    room_boxes: list[dict[str, Any]] = []
    furniture_centers: list[tuple[float, float, float]] = []
    ceiling_fixtures: list[dict[str, Any]] = []
    all_wall_objs: list[bpy.types.Object] = []
    imported_object_count = 0

    for room_id, room_data in state_dict.get("rooms", {}).items():
        rx, ry = room_positions.get(room_id, (0.0, 0.0))
        room_offset = np.array([rx, ry, 0.0], dtype=float)
        M_room = _pose_to_mat4(room_offset, np.eye(3))

        rg = room_data.get("room_geometry") or {}
        rw, rd = room_dims.get(
            room_id,
            (float(rg.get("width", 4.0)), float(rg.get("length", 4.0))),
        )
        r_wall_h = float(rg.get("wall_height", wall_height))
        room_boxes.append(
            {
                "room_id": room_id,
                "center_x": rx,
                "center_y": ry,
                "width": rw,
                "depth": rd,
                "wall_height": r_wall_h,
            }
        )

        # Resolve room's AmbientCG floor/wall material directories if available.
        rmat = room_materials_cfg.get(room_id, {})
        floor_mat_dir = _resolve_scene_path(
            (rmat.get("floor_material") or {}).get("path"), scene_root
        )
        wall_mat_dir = _resolve_scene_path(
            (rmat.get("wall_material") or {}).get("path"), scene_root
        )
        ext_mat_dir = _resolve_scene_path(
            (layout_dict.get("exterior_material") or {}).get("path"), scene_root
        )

        # 1. Import room architecture (floor, walls, exterior walls, windows) from room_geometry SDF.
        rg_sdf = _resolve_scene_path(rg.get("sdf_path"), scene_root)
        if rg_sdf and rg_sdf.exists():
            window_walls = {
                op["opening_id"]: op["wall_direction"]
                for op in room_openings_by_id.get(room_id, [])
                if op.get("opening_type") == "window" and "opening_id" in op
            }
            for vis in _extract_sdf_visuals(rg_sdf, scene_root):
                vname = vis["visual_name"]
                vlow = vname.lower()
                is_floor = "floor" in vlow
                is_window = "window" in vlow
                is_ext_wall = "exterior" in vlow
                # The cutaway renderer and GLB viewer hide walls by direction.
                # Keep the glazing with its parent wall in those views.
                direction = window_walls.get(vname.removesuffix("_visual"))
                if is_window and direction:
                    vname = f"{direction}_wall_{vname}"
                target_coll = (
                    floors_coll
                    if is_floor
                    else (windows_coll if is_window else walls_coll)
                )
                objs = _import_mesh_into_collection(
                    mesh_path=vis["mesh_path"],
                    world_matrix=M_room @ vis["model_matrix"],
                    scale=vis["scale"],
                    collection=target_coll,
                    name_prefix=f"{room_id}_{vname}",
                )
                if not objs:
                    continue
                imported_object_count += len(objs)
                if not is_floor:
                    all_wall_objs.extend(objs)

                if config.upgrade_materials:
                    acg_dir = (
                        floor_mat_dir
                        if is_floor
                        else (
                            None
                            if is_window
                            else (ext_mat_dir if is_ext_wall else wall_mat_dir)
                        )
                    )
                    phys_mat = (
                        "wood_floor"
                        if is_floor
                        else ("glass" if is_window else "plaster")
                    )
                    enhance_object_materials_for_cycles(
                        mesh_objects=objs,
                        physical_material=phys_mat,
                        is_window=is_window,
                        is_floor=is_floor,
                        coated_wall=industrial
                        and not (is_floor or is_ext_wall or is_window),
                        ambientcg_dir=acg_dir,
                    )
                for bobj in objs:
                    apply_smooth_shading_and_bevel(
                        bobj,
                        is_architectural=True,
                        add_bevel=config.add_architectural_bevels and not is_window,
                        bevel_width_m=0.003,
                    )

        # 2. Add visual-only ceiling slab & door-aware baseboards.
        _add_room_ceiling_and_baseboards(
            room_id=room_id,
            room_center_xy=(rx, ry),
            room_w=rw,
            room_d=rd,
            wall_height=r_wall_h,
            wall_thickness=wall_thickness,
            openings=room_openings_by_id.get(room_id, []),
            ceilings_coll=ceilings_coll,
            trim_coll=trim_coll,
            add_ceilings=config.add_ceilings,
            add_baseboards=config.add_baseboards,
            industrial=industrial,
        )

        # 3. Import scene objects (furniture, articulated, wall, ceiling, manipulands, composites).
        for oid, obj_data in (room_data.get("objects") or {}).items():
            otype = str(obj_data.get("object_type", "furniture")).lower()
            if otype in ("wall", "floor"):
                continue

            metadata = obj_data.get("metadata") or {}
            comp_type = metadata.get("composite_type")
            items_to_import: list[tuple[str, Path, np.ndarray, dict[str, Any]]] = []

            if comp_type in ("stack", "pile"):
                for idx, member in enumerate(metadata.get("member_assets", [])):
                    msdf = _resolve_scene_path(
                        member.get("sdf_path"), scene_root, room_id=room_id
                    )
                    if msdf:
                        items_to_import.append(
                            (
                                f"{room_id}_{oid}_m{idx}",
                                msdf,
                                _transform_dict_to_mat4(
                                    member.get("transform"), room_offset
                                ),
                                member,
                            )
                        )
            elif comp_type == "filled_container":
                container = metadata.get("container_asset") or {}
                csdf = _resolve_scene_path(
                    container.get("sdf_path"), scene_root, room_id=room_id
                )
                if csdf:
                    items_to_import.append(
                        (
                            f"{room_id}_{oid}_container",
                            csdf,
                            _transform_dict_to_mat4(
                                container.get("transform"), room_offset
                            ),
                            container,
                        )
                    )
                for idx, fill in enumerate(metadata.get("fill_assets", [])):
                    fsdf = _resolve_scene_path(
                        fill.get("sdf_path"), scene_root, room_id=room_id
                    )
                    if fsdf:
                        items_to_import.append(
                            (
                                f"{room_id}_{oid}_fill{idx}",
                                fsdf,
                                _transform_dict_to_mat4(
                                    fill.get("transform"), room_offset
                                ),
                                fill,
                            )
                        )
            else:
                sdf_path = _resolve_scene_path(
                    obj_data.get("sdf_path"), scene_root, room_id=room_id
                )
                if sdf_path:
                    items_to_import.append(
                        (
                            f"{room_id}_{oid}",
                            sdf_path,
                            _transform_dict_to_mat4(
                                obj_data.get("transform"), room_offset
                            ),
                            metadata,
                        )
                    )

            for item_name, sdf_path, M_world, item_meta in items_to_import:
                visuals = _extract_sdf_visuals(sdf_path, scene_root)
                is_articulated = bool(
                    item_meta.get("is_articulated")
                    or len({v["link_name"] for v in visuals}) > 1
                )
                if is_articulated:
                    coll = articulated_coll
                elif otype == "furniture":
                    coll = furniture_coll
                elif otype == "wall_mounted":
                    coll = wall_mounted_coll
                elif otype == "ceiling_mounted":
                    coll = ceiling_mounted_coll
                else:
                    coll = manipulands_coll

                phys_mat = _read_physics_material(
                    sdf_path, item_meta, obj_data.get("name", item_name)
                )
                item_blender_objs: list[bpy.types.Object] = []
                for vidx, vis in enumerate(visuals):
                    objs = _import_mesh_into_collection(
                        mesh_path=vis["mesh_path"],
                        world_matrix=M_world @ vis["model_matrix"],
                        scale=vis["scale"],
                        collection=coll,
                        name_prefix=f"{item_name}_{vis['link_name']}_{vidx}",
                    )
                    item_blender_objs.extend(objs)

                if not item_blender_objs:
                    continue
                imported_object_count += len(item_blender_objs)

                if config.upgrade_materials:
                    enhance_object_materials_for_cycles(
                        mesh_objects=item_blender_objs,
                        physical_material=phys_mat,
                        description=str(obj_data.get("description") or ""),
                    )
                for bobj in item_blender_objs:
                    hard_surface = any(
                        mat
                        and mat.get("scenesmith_surface")
                        in {
                            "steel",
                            "metal",
                            "painted_metal",
                            "aluminum",
                            "plastic",
                            "rubber",
                            "hdpe_plastic",
                            "wood",
                            "cardboard",
                        }
                        for mat in bobj.data.materials
                    )
                    apply_smooth_shading_and_bevel(
                        bobj,
                        add_bevel=hard_surface,
                        bevel_width_m=0.0012,
                    )

                world_pos = M_world[:3, 3]
                if (
                    otype in ("furniture", "manipuland") or item_meta.get("opening_id")
                ) and item_meta.get("asset_source") != "thin_covering":
                    bounds = np.asarray(
                        [
                            (part.matrix_world @ Vector(c))[:]
                            for part in item_blender_objs
                            for c in part.bound_box
                        ]
                    )
                    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
                    furniture_centers.append(tuple(map(float, center)))
                if otype == "ceiling_mounted":
                    # Compute lowest Z of fixture for light placement.
                    min_z = min(
                        (bobj.matrix_world @ Vector(c)).z
                        for bobj in item_blender_objs
                        for c in bobj.bound_box
                    )
                    ceiling_fixtures.append(
                        {
                            "room_id": room_id,
                            "name": obj_data.get("name", item_name),
                            "position": [
                                float(world_pos[0]),
                                float(world_pos[1]),
                                float(world_pos[2]),
                            ],
                            "z_bottom": float(min_z),
                            "blender_objects": item_blender_objs,
                        }
                    )

    # 4. Lighting, World, Cycles OptiX + AgX, and Auto-Cameras.
    configure_cycles_and_agx(
        cfg=config, exposure_offset=float(preset_params.get("exposure", 0.0))
    )
    environment = setup_physical_world(
        preset_params=preset_params,
        hdri_dir=config.hdri_dir,
        seed=config.seed,
        lighting_collection=lighting_coll,
    )
    portals = _extract_window_portals_from_layout(
        layout_dict=layout_dict,
        room_positions=room_positions,
        wall_thickness=wall_thickness,
    )
    num_portals = add_window_portals(lighting_coll, portals)
    num_interior_lights = add_practical_interior_lights(
        lighting_collection=lighting_coll,
        room_boxes=room_boxes,
        ceiling_fixtures=ceiling_fixtures,
        preset_params=preset_params,
    )
    if config.add_ceilings:
        _add_linear_fixtures(lighting_coll, ceilings_coll)
    cameras = create_photoreal_cameras(
        cameras_collection=cameras_coll,
        room_boxes=room_boxes,
        furniture_centers=furniture_centers,
        aspect_ratio=config.preview_resolution[0] / config.preview_resolution[1],
    )

    # 5. Pack external textures & save portable .blend.
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = config.preview_resolution
    scene.render.resolution_percentage = 100
    if config.pack_textures:
        try:
            bpy.ops.file.pack_all()
        except Exception as exc:
            console_logger.warning(f"pack_all completed with warning: {exc}")

    blend_path = out_dir / "house_photoreal.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    console_logger.info(f"Saved photoreal Blender scene to {blend_path}")

    # 6. Optional photoreal preview renders.
    rendered_paths: list[str] = []
    if config.render_previews and cameras:
        renders_dir = out_dir / "renders"
        paths = render_photoreal_previews(
            cameras=cameras,
            output_dir=renders_dir,
            resolution=(config.preview_resolution[0], config.preview_resolution[1]),
            ceiling_collection=ceilings_coll,
            wall_objects_for_cutaway=all_wall_objs,
        )
        rendered_paths = [str(p) for p in paths]

    summary = {
        "blend_path": str(blend_path),
        "state_source": str(resolved_state_path),
        "lighting_preset": preset_name,
        "environment": environment,
        "samples": config.samples,
        "resolution": list(config.preview_resolution),
        "imported_meshes": imported_object_count,
        "window_portals": num_portals,
        "interior_lights": num_interior_lights,
        "cameras": list(cameras.keys()),
        "rendered_previews": rendered_paths,
    }
    (out_dir / "photoreal_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_photoreal_blender_subprocess(
    scene_dir: Path,
    cfg: PhotorealBlenderConfig | dict[str, Any] | None = None,
    output_dir: Path | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run ``scripts/build_photoreal_blend.py`` in a clean headless subprocess."""
    config = (
        cfg
        if isinstance(cfg, PhotorealBlenderConfig)
        else PhotorealBlenderConfig.from_dict(cfg if isinstance(cfg, dict) else None)
    )
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "build_photoreal_blend.py"
    out_dir = (
        Path(output_dir).resolve()
        if output_dir
        else (Path(scene_dir).resolve() / "photoreal")
    )

    cmd = [
        sys.executable,
        str(script_path),
        str(Path(scene_dir).resolve()),
        "--output",
        str(out_dir),
        "--samples",
        str(config.samples),
        "--exposure",
        str(config.exposure),
        "--noise-threshold",
        str(config.noise_threshold),
        "--lighting-preset",
        config.lighting_preset,
        "--width",
        str(config.preview_resolution[0]),
        "--height",
        str(config.preview_resolution[1]),
        "--seed",
        str(config.seed),
    ]
    if not config.use_adaptive_sampling:
        cmd.append("--no-adaptive-sampling")
    if not config.use_denoising:
        cmd.append("--no-denoising")
    if config.hdri_dir:
        cmd.extend(["--hdri-dir", str(config.hdri_dir)])
    if not config.add_ceilings:
        cmd.append("--no-ceilings")
    if not config.add_baseboards:
        cmd.append("--no-baseboards")
    if not config.upgrade_materials:
        cmd.append("--no-material-upgrade")
    if not config.pack_textures:
        cmd.append("--no-pack")
    if not config.render_previews:
        cmd.append("--no-render")

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    report_path = out_dir / "photoreal_report.json"
    if proc.returncode == 0 and report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    raise RuntimeError(
        f"Photoreal Blender build failed (exit {proc.returncode}): "
        f"{proc.stderr.strip() or proc.stdout.strip()}"
    )
