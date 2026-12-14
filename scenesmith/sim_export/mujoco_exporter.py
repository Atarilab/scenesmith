"""Hardened SceneSmith -> MuJoCo MJCF exporter with full body-map metadata.

Produces a self-contained MuJoCo scene directory containing:
- ``scene.xml``: MJCF tuned for multi-contact manipulation & legged robots
- ``meshes/``: Z-up OBJ visual/collision meshes and PNG textures
- ``mujoco_body_map.json``: Mapping from MuJoCo body names to source SceneSmith
  object IDs, room IDs, SDFs, GLTF visuals, PBR material folders, and contact
  physics properties (used by pose sync-back, USD PBR upgrade, and Isaac Lab
  manifest generation).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
import yaml

from PIL import Image
from pydrake.all import Quaternion, RigidTransform, RotationMatrix

from scenesmith.agent_utils.coacd_sdf import prepare_collisions
from scenesmith.agent_utils.drake_utils import create_plant_from_dmd
from scenesmith.agent_utils.house import HouseScene
from scenesmith.agent_utils.materials import (
    get_contact_properties,
    infer_material_from_name,
)
from scenesmith.agent_utils.room import ObjectType, SceneObject, UniqueID
from scenesmith.sim_export.collision_audit import audit_collisions
from scenesmith.sim_export.geom_groups import (
    COACD,
    GROUND_GRID,
    PRIMITIVE,
    VISUAL,
    hull_color,
)
from scenesmith.utils.sdf_utils import parse_scale

console_logger = logging.getLogger(__name__)

SDF_TO_MJCF_JOINT_TYPE = {
    "revolute": mujoco.mjtJoint.mjJNT_HINGE,
    "prismatic": mujoco.mjtJoint.mjJNT_SLIDE,
    "continuous": mujoco.mjtJoint.mjJNT_HINGE,
    "ball": mujoco.mjtJoint.mjJNT_BALL,
}

YUP_TO_ZUP_4X4 = np.array(
    [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float
)


def apply_scale_to_trimesh(mesh: trimesh.Trimesh, scale: list[float]) -> None:
    """Apply scale transformation to mesh vertices in-place."""
    if scale == [1.0, 1.0, 1.0]:
        return
    scale_matrix = np.diag([scale[0], scale[1], scale[2], 1.0])
    mesh.apply_transform(scale_matrix)


def build_mesh_asset_filename(
    mesh_path: Path,
    sdf_dir: Path,
    room_id: str,
    scale: list[float],
) -> str:
    """Build a stable, collision-free mesh filename preserving per-link subpaths."""
    room_prefix = f"{room_id}_" if room_id else ""
    scale_suffix = ""
    if scale != [1.0, 1.0, 1.0]:
        scale_suffix = f"_s{'_'.join(f'{s:.3g}' for s in scale)}"

    try:
        relative_parts = mesh_path.relative_to(sdf_dir).parts[:-1]
        relative_prefix = "_".join(relative_parts)
    except ValueError:
        relative_prefix = mesh_path.parent.name

    parts = [room_prefix.rstrip("_"), sdf_dir.name, relative_prefix, mesh_path.stem]
    stem = "_".join(part for part in parts if part)
    return f"{stem}{scale_suffix}{mesh_path.suffix}"


def get_degenerate_trimesh_reason(mesh: trimesh.Trimesh) -> str | None:
    """Return a reason when a mesh is not a valid 3D collider for MuJoCo/PhysX."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        return f"unexpected vertex shape {vertices.shape}"
    if vertices.shape[0] < 4:
        return f"only {vertices.shape[0]} vertices"
    if not np.isfinite(vertices).all():
        return "non-finite vertices"

    centered = vertices - vertices.mean(axis=0, keepdims=True)
    extents = np.ptp(vertices, axis=0)
    scale = max(float(np.max(extents)), 1.0)
    tol = max(scale * 1e-6, 1e-9)
    rank = np.linalg.matrix_rank(centered, tol=tol)
    if rank < 3:
        extents_str = ", ".join(f"{extent:.6g}" for extent in extents)
        return f"rank {rank} geometry with extents [{extents_str}]"

    return None


def maybe_drop_degenerate_collision_geom(
    spec: mujoco.MjSpec,
    geom: mujoco._specs.MjsGeom,
    geom_name: str,
    mesh: trimesh.Trimesh,
    mesh_path: Path,
) -> bool:
    """Delete one collision geom when its mesh is too degenerate for MuJoCo."""
    reason = get_degenerate_trimesh_reason(mesh)
    if reason is None:
        return False

    console_logger.warning(
        "Dropping degenerate collision geom '%s' from '%s': %s",
        geom_name,
        mesh_path,
        reason,
    )
    spec.delete(geom)
    return True


def drop_bad_collision_mesh_from_spec(
    spec: mujoco.MjSpec,
    bad_mesh: str,
    mesh_assets: dict[str, str],
) -> bool:
    """Remove a single collision geom+mesh pair when MuJoCo rejects it."""
    if not bad_mesh.endswith("_mesh"):
        return False

    geom_name = bad_mesh.removesuffix("_mesh")
    if not geom_name.endswith("_collision"):
        return False

    geom = next((g for g in spec.geoms if g.name == geom_name), None)
    if geom is None:
        return False

    console_logger.warning(
        "Dropping collision geom '%s' after MuJoCo rejected mesh '%s'",
        geom_name,
        bad_mesh,
    )
    spec.delete(geom)
    mesh_assets.pop(bad_mesh, None)

    mesh = next((m for m in spec.meshes if m.name == bad_mesh), None)
    if mesh is not None:
        spec.delete(mesh)
    return True


def get_bad_mesh_name_from_compile_error(err_str: str) -> str | None:
    """Extract the offending mesh name from common MuJoCo compile errors."""
    volume_match = re.search(r"mesh volume is too small: (\S+)", err_str)
    if volume_match:
        return volume_match.group(1)

    if "qhull error" not in err_str:
        return None

    qhull_match = re.search(r"Element name '([^']+)'", err_str)
    if qhull_match:
        return qhull_match.group(1)

    return None


def parse_transform_dict(transform_data: dict) -> RigidTransform:
    """Parse a serialized transform dict into a RigidTransform."""
    translation = np.array(transform_data.get("translation", [0, 0, 0]))
    rotation_wxyz = transform_data.get("rotation_wxyz", [1, 0, 0, 0])
    quaternion = Quaternion(wxyz=rotation_wxyz)
    rotation_matrix = RotationMatrix(quaternion)
    return RigidTransform(rotation_matrix, translation)


def expand_composite_to_members(
    obj: SceneObject, room_offset: np.ndarray
) -> list[tuple[Path, RigidTransform, str, str]]:
    """Expand composite object into (sdf_path, transform, name, role) tuples."""
    metadata = obj.metadata
    composite_type = metadata.get("composite_type")
    members: list[tuple[Path, RigidTransform, str, str]] = []

    if composite_type in ("stack", "pile"):
        for idx, asset in enumerate(metadata.get("member_assets", [])):
            sdf_path_str = asset.get("sdf_path")
            if not sdf_path_str:
                continue
            sdf_path = Path(sdf_path_str)
            transform = parse_transform_dict(asset.get("transform", {}))
            new_pos = transform.translation() + room_offset
            new_transform = RigidTransform(R=transform.rotation(), p=new_pos)
            members.append(
                (sdf_path, new_transform, asset.get("name", "member"), f"member:{idx}")
            )

    elif composite_type == "filled_container":
        container = metadata.get("container_asset", {})
        if container.get("sdf_path"):
            sdf_path = Path(container["sdf_path"])
            transform = parse_transform_dict(container.get("transform", {}))
            new_pos = transform.translation() + room_offset
            new_transform = RigidTransform(R=transform.rotation(), p=new_pos)
            members.append(
                (
                    sdf_path,
                    new_transform,
                    container.get("name", "container"),
                    "container",
                )
            )
        for idx, asset in enumerate(metadata.get("fill_assets", [])):
            sdf_path_str = asset.get("sdf_path")
            if not sdf_path_str:
                continue
            sdf_path = Path(sdf_path_str)
            transform = parse_transform_dict(asset.get("transform", {}))
            new_pos = transform.translation() + room_offset
            new_transform = RigidTransform(R=transform.rotation(), p=new_pos)
            members.append(
                (sdf_path, new_transform, asset.get("name", "fill"), f"fill:{idx}")
            )

    return members


def parse_dmd_yaml(dmd_path: Path) -> list[dict]:
    """Parse Drake Model Directive YAML file."""

    def angle_axis_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> dict:
        return {"!AngleAxis": loader.construct_mapping(node)}

    yaml.SafeLoader.add_constructor("!AngleAxis", angle_axis_constructor)

    with open(dmd_path) as f:
        data = yaml.safe_load(f)

    return data.get("directives", []) if data else []


def get_model_directives(directives: list[dict]) -> list[dict]:
    return [d["add_model"] for d in directives if "add_model" in d]


def get_weld_directives_by_model(directives: list[dict]) -> dict[str, dict]:
    welds: dict[str, dict] = {}
    for directive in directives:
        if "add_weld" not in directive:
            continue
        child = directive["add_weld"].get("child", "")
        if "::" not in child:
            continue
        model_name = child.split("::", 1)[0]
        welds[model_name] = directive["add_weld"]
    return welds


def get_welded_models(directives: list[dict]) -> set[str]:
    welded = set()
    for d in directives:
        if "add_weld" not in d:
            continue
        child = d["add_weld"].get("child", "")
        model_name = child.split("::")[0]
        welded.add(model_name)
    return welded


def resolve_package_uri(uri: str, sdf_dir: Path) -> Path | None:
    """Resolve package:// URI or relative path to filesystem path."""
    if not uri.startswith("package://"):
        candidate = sdf_dir / uri
        return candidate if candidate.exists() else (sdf_dir / uri)

    package_path = uri[len("package://") :]
    parts = package_path.split("/", 1)
    if len(parts) == 2:
        pkg_name, rel_path = parts
        for parent in [
            sdf_dir.parent,
            sdf_dir.parent.parent,
            sdf_dir.parent.parent.parent,
        ]:
            candidate = parent / rel_path
            if candidate.exists():
                return candidate
            candidate = parent / pkg_name / rel_path
            if candidate.exists():
                return candidate

    candidate = sdf_dir / package_path
    if candidate.exists():
        return candidate
    return None


def resolve_scene_file_uri(uri: str, scene_dir: Path, dmd_dir: Path) -> Path | None:
    if uri.startswith("package://scene/"):
        rel_path = uri[len("package://scene/") :]
        candidate = scene_dir / rel_path
        return candidate if candidate.exists() else None
    if uri.startswith("file://"):
        candidate = Path(uri[len("file://") :])
        return candidate if candidate.exists() else None
    candidate = Path(uri)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    candidate = dmd_dir / uri
    return candidate if candidate.exists() else None


def parse_sdf_with_drake_namespace(sdf_path: Path) -> ET.ElementTree:
    """Parse SDF file that may use undeclared drake: XML prefixes."""
    content = sdf_path.read_text(encoding="utf-8")
    if "drake:" in content and "xmlns:drake" not in content:
        for version in ("1.7", "1.8", "1.9", "1.10", "1.11"):
            content = content.replace(
                f'<sdf version="{version}">',
                f'<sdf version="{version}" xmlns:drake="http://drake.mit.edu">',
            )
    return ET.ElementTree(ET.fromstring(content))


def get_sdf_link_poses_and_roots(
    sdf_path: Path,
) -> tuple[dict[str, tuple[list[float], list[float]]], list[str]]:
    tree = parse_sdf_with_drake_namespace(sdf_path)
    model_elem = tree.getroot().find(".//model")
    if model_elem is None:
        return {}, []

    link_absolute_poses: dict[str, tuple[list[float], list[float]]] = {}
    links = model_elem.findall("./link")
    for link_elem in links:
        link_name = link_elem.get("name")
        if link_name:
            link_absolute_poses[link_name] = parse_pose(link_elem.find("pose"))

    child_links = {
        j.find("child").text
        for j in model_elem.findall("./joint")
        if j.find("child") is not None and j.find("child").text
    }
    root_links = [
        l.get("name")
        for l in links
        if l.get("name") and l.get("name") not in child_links
    ]
    return link_absolute_poses, root_links


def get_dmd_reference_link_name(
    add_model_data: dict,
    weld_data: dict | None,
    link_absolute_poses: dict[str, tuple[list[float], list[float]]],
    root_links: list[str],
) -> str | None:
    free_body_pose = add_model_data.get("default_free_body_pose", {})
    if free_body_pose:
        link_name = next(iter(free_body_pose))
        if link_name in link_absolute_poses:
            return link_name
    if weld_data:
        child = weld_data.get("child", "")
        if "::" in child:
            link_name = child.split("::", 1)[1]
            if link_name in link_absolute_poses:
                return link_name
    if root_links:
        return root_links[0]
    if link_absolute_poses:
        return next(iter(link_absolute_poses))
    return None


def infer_is_furniture_from_sdf_path(sdf_path: Path) -> bool:
    return "/generated_assets/furniture/" in sdf_path.as_posix()


def infer_room_id_from_scene_asset_path(scene_dir: Path, sdf_path: Path) -> str:
    try:
        rel_path = sdf_path.relative_to(scene_dir)
    except ValueError:
        rel_path = sdf_path

    if rel_path.parts:
        first = rel_path.parts[0]
        if first.startswith("room_") and first != "room_geometry":
            return first[len("room_") :]
    stem = sdf_path.stem
    if stem.startswith("room_geometry_"):
        return stem[len("room_geometry_") :]
    return ""


def read_companion_physics_metadata(sdf_path: Path) -> dict[str, Any]:
    """Read optional physics_metadata.json located next to an SDF file."""
    meta_path = sdf_path.parent / "physics_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def create_mujoco_spec_with_environment(
    model_name: str,
    ground_collides: bool = False,
    timestep: float = 0.002,
) -> mujoco.MjSpec:
    """Create MuJoCo spec configured for stable multi-contact robotic simulation."""
    spec = mujoco.MjSpec()
    spec.modelname = model_name
    spec.compiler.degree = False
    spec.compiler.balanceinertia = True
    spec.compiler.boundmass = 0.001
    spec.compiler.boundinertia = 1e-5

    # Physics solver tuned for manipulation, stacking, and legged contact.
    spec.option.timestep = timestep
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 80
    spec.option.noslip_iterations = 3
    spec.option.noslip_tolerance = 1e-6
    # Multi-point convex-hull contact manifolds (critical for flat mesh-on-mesh stability).
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)

    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.8, 0.8, 0.8]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]

    skybox = spec.add_texture(name="skybox")
    skybox.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    skybox.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    skybox.rgb1 = [0.3, 0.5, 0.7]
    skybox.rgb2 = [0.0, 0.0, 0.0]
    skybox.width = 512
    skybox.height = 512

    grid_texture = spec.add_texture(name="grid")
    grid_texture.type = mujoco.mjtTexture.mjTEXTURE_2D
    grid_texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    grid_texture.rgb1 = [0.2, 0.3, 0.4]
    grid_texture.rgb2 = [0.1, 0.2, 0.3]
    grid_texture.width = 512
    grid_texture.height = 512
    grid_texture.mark = mujoco.mjtMark.mjMARK_EDGE
    grid_texture.markrgb = [0.8, 0.8, 0.8]

    grid_material = spec.add_material(name="grid")
    grid_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    grid_material.texrepeat = [10, 10]
    grid_material.reflectance = 0.0

    ground = spec.worldbody.add_geom(name="ground_plane")
    ground.group = GROUND_GRID
    ground.type = mujoco.mjtGeom.mjGEOM_PLANE
    ground.size = [0, 0, 0.05]
    ground.pos = [0, 0, -0.001]
    ground.material = "grid"
    ground.contype = 1 if ground_collides else 0
    ground.conaffinity = 1 if ground_collides else 0

    return spec


def find_gltf_pbr_textures(gltf_path: Path) -> dict[str, Any]:
    """Extract PBR texture paths and scalar factors from a GLTF file."""
    info: dict[str, Any] = {
        "color": None,
        "normal": None,
        "metallic_roughness": None,
        "occlusion": None,
        "base_color_factor": None,
        "metallic_factor": 0.0,
        "roughness_factor": 0.65,
        "alpha_mode": "OPAQUE",
    }
    try:
        gltf_data = json.loads(gltf_path.read_text(encoding="utf-8"))
        images = gltf_data.get("images", [])
        textures = gltf_data.get("textures", [])
        materials = gltf_data.get("materials", [])

        def _resolve_tex(tex_info: dict | None) -> str | None:
            if not tex_info or "index" not in tex_info:
                return None
            idx = tex_info["index"]
            if idx >= len(textures):
                return None
            src = textures[idx].get("source")
            if src is None or src >= len(images):
                return None
            uri = images[src].get("uri")
            if not uri or uri.startswith("data:"):
                return None
            p = (gltf_path.parent / uri).resolve()
            return str(p) if p.exists() else None

        if materials:
            mat = materials[0]
            pbr = mat.get("pbrMetallicRoughness", {})
            info["color"] = _resolve_tex(pbr.get("baseColorTexture"))
            info["metallic_roughness"] = _resolve_tex(
                pbr.get("metallicRoughnessTexture")
            )
            info["normal"] = _resolve_tex(mat.get("normalTexture"))
            info["occlusion"] = _resolve_tex(mat.get("occlusionTexture"))
            if "baseColorFactor" in pbr:
                bcf = list(pbr["baseColorFactor"])
                if len(bcf) == 3:
                    bcf.append(1.0)
                info["base_color_factor"] = bcf
            if "metallicFactor" in pbr:
                info["metallic_factor"] = float(pbr["metallicFactor"])
            if "roughnessFactor" in pbr:
                info["roughness_factor"] = float(pbr["roughnessFactor"])
            if "alphaMode" in mat:
                info["alpha_mode"] = str(mat["alphaMode"])

        if info["color"] is None and images:
            uri = images[0].get("uri")
            if uri and not uri.startswith("data:"):
                p = (gltf_path.parent / uri).resolve()
                if p.exists():
                    info["color"] = str(p)
    except Exception as exc:
        console_logger.debug(f"Could not parse GLTF PBR metadata for {gltf_path}: {exc}")
    return info


def find_gltf_color_texture(gltf_path: Path) -> Path | None:
    color = find_gltf_pbr_textures(gltf_path).get("color")
    return Path(color) if color else None


def get_gltf_base_color(gltf_path: Path) -> list[float] | None:
    return find_gltf_pbr_textures(gltf_path).get("base_color_factor")


def convert_gltf_to_obj(
    gltf_path: Path,
    obj_path: Path,
    texture_dir: Path | None = None,
    scale: list[float] | None = None,
) -> tuple[bool, Path | None, list[float] | None]:
    """Convert GLTF/GLB mesh to Z-up OBJ for MuJoCo and extract color texture."""
    try:
        mesh = trimesh.load(gltf_path, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = [
                g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)
            ]
            if not geoms:
                return False, None, None
            mesh = trimesh.util.concatenate(geoms)

        if mesh.vertices.shape[0] < 4:
            console_logger.warning(
                f"Mesh {gltf_path.name} has only {mesh.vertices.shape[0]} vertices; skipping."
            )
            return False, None, None

        mesh.apply_transform(YUP_TO_ZUP_4X4)
        if scale is not None and scale != [1.0, 1.0, 1.0]:
            apply_scale_to_trimesh(mesh, scale)

        mesh.export(obj_path)

        texture_path = None
        base_color = None
        if texture_dir:
            external_texture = find_gltf_color_texture(gltf_path)
            if external_texture and external_texture.exists():
                dest_texture = texture_dir / f"{obj_path.stem}_texture.png"
                if not dest_texture.exists():
                    if external_texture.suffix.lower() in (".jpg", ".jpeg"):
                        Image.open(external_texture).save(dest_texture, "PNG")
                    else:
                        shutil.copy(external_texture, dest_texture)
                texture_path = dest_texture

            if texture_path is None:
                try:
                    if hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
                        mat = mesh.visual.material
                        image = getattr(mat, "image", None) or getattr(
                            mat, "baseColorTexture", None
                        )
                        if image is not None:
                            texture_path = texture_dir / f"{obj_path.stem}_texture.png"
                            image.save(texture_path)
                except Exception:
                    pass

        if texture_path is None:
            base_color = get_gltf_base_color(gltf_path)

        return True, texture_path, base_color
    except Exception as exc:
        console_logger.warning(f"Failed to convert {gltf_path}: {exc}")
        return False, None, None


def _remap_room_geometry_paths(state_dict: dict, scene_dir: Path) -> None:
    for room_data in state_dict.get("rooms", {}).values():
        rg = room_data.get("room_geometry", {})
        sdf_path_str = rg.get("sdf_path")
        if not sdf_path_str:
            continue
        sdf_path = Path(sdf_path_str)
        if sdf_path.is_absolute() and not sdf_path.exists():
            parts = sdf_path.parts
            for i, part in enumerate(parts):
                if part.startswith("scene_"):
                    relative = str(Path(*parts[i + 1 :]))
                    candidate = scene_dir / relative
                    if candidate.exists():
                        rg["sdf_path"] = str(candidate.resolve())
                    break


def load_house_from_directory(
    scene_dir: Path, state_filename: str = "house_state.json"
) -> HouseScene:
    house_state_path = scene_dir / "combined_house" / state_filename
    if not house_state_path.exists():
        raise FileNotFoundError(f"House state not found: {house_state_path}")
    state_dict = json.loads(house_state_path.read_text(encoding="utf-8"))
    _remap_room_geometry_paths(state_dict, scene_dir)
    return HouseScene.from_state_dict(state_dict, house_dir=scene_dir.resolve())


def parse_pose(pose_elem: ET.Element | None) -> tuple[list[float], list[float]]:
    if pose_elem is None or pose_elem.text is None:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    values = [float(v) for v in pose_elem.text.split()]
    pos = values[:3]
    quat = (
        rpy_to_quat(values[3], values[4], values[5])
        if len(values) >= 6
        else [1.0, 0.0, 0.0, 0.0]
    )
    return pos, quat


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    return [
        float(cr * cp * cy + sr * sp * sy),
        float(sr * cp * cy - cr * sp * sy),
        float(cr * sp * cy + sr * cp * sy),
        float(cr * cp * sy - sr * sp * cy),
    ]


def quat_conjugate(q: list[float]) -> list[float]:
    return [q[0], -q[1], -q[2], -q[3]]


def quat_multiply(q1: list[float], q2: list[float]) -> list[float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quat_rotate_vector(q: list[float], v: list[float]) -> list[float]:
    res = quat_multiply(quat_multiply(q, [0.0, v[0], v[1], v[2]]), quat_conjugate(q))
    return [res[1], res[2], res[3]]


def quat_to_rotation_matrix(q: list[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def compute_relative_pose(
    parent_pos: list[float],
    parent_quat: list[float],
    child_pos: list[float],
    child_quat: list[float],
) -> tuple[list[float], list[float]]:
    delta_pos = [child_pos[i] - parent_pos[i] for i in range(3)]
    parent_quat_inv = quat_conjugate(parent_quat)
    rel_pos = quat_rotate_vector(parent_quat_inv, delta_pos)
    rel_quat = quat_multiply(parent_quat_inv, child_quat)
    return rel_pos, rel_quat


def get_float(parent: ET.Element, tag: str, default: float) -> float:
    elem = parent.find(tag)
    if elem is not None and elem.text:
        return float(elem.text)
    return default


def apply_inertial(body: mujoco._specs.MjsBody, inertial_elem: ET.Element) -> None:
    mass_elem = inertial_elem.find("mass")
    if mass_elem is not None and mass_elem.text:
        body.mass = max(float(mass_elem.text), 0.001)

    pose_elem = inertial_elem.find("pose")
    pos, quat = parse_pose(pose_elem)
    body.ipos = pos

    inertia_elem = inertial_elem.find("inertia")
    if inertia_elem is not None:
        ixx = get_float(inertia_elem, "ixx", 0.0)
        iyy = get_float(inertia_elem, "iyy", 0.0)
        izz = get_float(inertia_elem, "izz", 0.0)
        ixy = get_float(inertia_elem, "ixy", 0.0)
        ixz = get_float(inertia_elem, "ixz", 0.0)
        iyz = get_float(inertia_elem, "iyz", 0.0)

        has_off_diagonal = ixy != 0.0 or ixz != 0.0 or iyz != 0.0
        has_rotation = quat != [1.0, 0.0, 0.0, 0.0]

        if has_off_diagonal or has_rotation:
            I_local = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            if has_rotation:
                R = quat_to_rotation_matrix(quat)
                I_body = R @ I_local @ R.T
            else:
                I_body = I_local
            body.fullinertia = [
                float(I_body[0, 0]),
                float(I_body[1, 1]),
                float(I_body[2, 2]),
                float(I_body[0, 1]),
                float(I_body[0, 2]),
                float(I_body[1, 2]),
            ]
        else:
            body.inertia = [max(ixx, 1e-5), max(iyy, 1e-5), max(izz, 1e-5)]
            body.iquat = quat

    body.explicitinertial = True


def add_joint_from_sdf(
    body: mujoco._specs.MjsBody,
    joint_elem: ET.Element,
    child_abs_quat: list[float] | None = None,
    joint_pos: list[float] | None = None,
    name_prefix: str = "",
) -> dict[str, Any] | None:
    raw_joint_name = joint_elem.get("name", "joint")
    joint_name = f"{name_prefix}_{raw_joint_name}" if name_prefix else raw_joint_name
    joint_type_str = joint_elem.get("type", "revolute")

    mj_joint_type = SDF_TO_MJCF_JOINT_TYPE.get(joint_type_str)
    if mj_joint_type is None:
        return None

    joint = body.add_joint(name=joint_name)
    joint.type = mj_joint_type
    if joint_pos is not None:
        joint.pos = joint_pos

    axis_values = [0.0, 0.0, 1.0]
    joint_range: list[float] | None = None
    damping_val = 0.0
    friction_val = 0.0

    axis_elem = joint_elem.find("axis")
    if axis_elem is not None:
        xyz_elem = axis_elem.find("xyz")
        if xyz_elem is not None and xyz_elem.text:
            axis_values = [float(v) for v in xyz_elem.text.split()]
            if xyz_elem.get("expressed_in", "") == "__model__" and child_abs_quat:
                axis_values = quat_rotate_vector(
                    quat_conjugate(child_abs_quat), axis_values
                )
            joint.axis = axis_values

        limit_elem = axis_elem.find("limit")
        if limit_elem is not None:
            lower = get_float(limit_elem, "lower", -np.inf)
            upper = get_float(limit_elem, "upper", np.inf)
            if np.isfinite(lower) and np.isfinite(upper):
                joint.limited = True
                joint.range = [lower, upper]
                joint_range = [float(lower), float(upper)]

        dynamics_elem = axis_elem.find("dynamics")
        if dynamics_elem is not None:
            damping_val = get_float(dynamics_elem, "damping", 0.0)
            friction_val = get_float(dynamics_elem, "friction", 0.0)

    # Guarantee modest joint damping so unactuated doors/drawers don't oscillate wildly.
    joint.damping = damping_val if damping_val > 0 else 0.5
    if friction_val > 0:
        joint.frictionloss = friction_val

    return {
        "name": joint_name,
        "raw_name": raw_joint_name,
        "type": joint_type_str,
        "axis": axis_values,
        "range": joint_range,
        "damping": float(joint.damping),
    }


def _extract_contact_friction_tuple(
    geom_elem: ET.Element, default_material: str
) -> list[float]:
    props = get_contact_properties(default_material)
    mu_slide = props.friction
    mu_torsional = props.torsional_friction
    mu_rolling = props.rolling_friction

    surface_elem = geom_elem.find("surface")
    if surface_elem is not None:
        friction_elem = surface_elem.find("friction")
        if friction_elem is not None:
            ode_elem = friction_elem.find("ode")
            if ode_elem is not None:
                mu_slide = get_float(ode_elem, "mu", mu_slide)
            torsional_elem = friction_elem.find("torsional")
            if torsional_elem is not None:
                mu_torsional = get_float(torsional_elem, "coefficient", mu_torsional)
    return [float(mu_slide), float(mu_torsional), float(mu_rolling)]


def add_geom_from_sdf(
    spec: mujoco.MjSpec,
    body: mujoco._specs.MjsBody,
    geom_elem: ET.Element,
    sdf_dir: Path,
    meshes_dir: Path,
    mesh_assets: dict[str, str],
    texture_assets: dict[str, str],
    color_assets: dict[str, list[float]],
    visual_sources: dict[str, dict[str, Any]],
    is_collision: bool,
    name_prefix: str,
    room_id: str = "",
    material_name: str = "wood",
) -> None:
    """Add visual or collision geom from SDF into MuJoCo MjSpec."""
    base_name = geom_elem.get("name", "geom")
    geom_kind = "collision" if is_collision else "visual"
    geom_name = f"{name_prefix}_{base_name}_{geom_kind}"

    geometry_elem = geom_elem.find("geometry")
    if geometry_elem is None:
        return

    pos, quat = parse_pose(geom_elem.find("pose"))
    geom = body.add_geom(name=geom_name)
    geom.pos = pos
    geom.quat = quat

    if is_collision:
        geom.contype = 1
        geom.conaffinity = 1
        geom.group = PRIMITIVE
        geom.condim = 4
        geom.margin = 0.0
        geom.gap = 0.0
        geom.friction = _extract_contact_friction_tuple(geom_elem, material_name)
    else:
        geom.contype = 0
        geom.conaffinity = 0
        geom.group = VISUAL

    box_elem = geometry_elem.find("box")
    if box_elem is not None:
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        size_elem = box_elem.find("size")
        if size_elem is not None and size_elem.text:
            sizes = [float(v) for v in size_elem.text.split()]
            geom.size = [s / 2.0 for s in sizes]
        return

    sphere_elem = geometry_elem.find("sphere")
    if sphere_elem is not None:
        geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        radius_elem = sphere_elem.find("radius")
        if radius_elem is not None and radius_elem.text:
            geom.size = [float(radius_elem.text), 0, 0]
        return

    cylinder_elem = geometry_elem.find("cylinder")
    if cylinder_elem is not None:
        geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        radius_elem = cylinder_elem.find("radius")
        length_elem = cylinder_elem.find("length")
        if radius_elem is not None and length_elem is not None:
            r = float(radius_elem.text) if radius_elem.text else 0.5
            h = float(length_elem.text) / 2.0 if length_elem.text else 0.5
            geom.size = [r, h, 0]
        return

    mesh_elem = geometry_elem.find("mesh")
    if mesh_elem is not None:
        uri_elem = mesh_elem.find("uri")
        scale_elem = mesh_elem.find("scale")
        mesh_scale = (
            parse_scale(scale_elem.text)
            if scale_elem is not None and scale_elem.text
            else [1.0, 1.0, 1.0]
        )
        if uri_elem is not None and uri_elem.text:
            mesh_uri = uri_elem.text
            mesh_path = resolve_package_uri(mesh_uri, sdf_dir)
            mesh_name = f"{geom_name}_mesh"
            texture_name = None
            base_color = None
            base_color_name = None

            if mesh_path is not None and mesh_path.exists():
                if mesh_path.suffix.lower() in (".gltf", ".glb"):
                    parent_prefix = mesh_path.parent.name
                    room_prefix = f"{room_id}_" if room_id else ""
                    scale_suffix = (
                        f"_s{'_'.join(f'{s:.3g}' for s in mesh_scale)}"
                        if mesh_scale != [1.0, 1.0, 1.0]
                        else ""
                    )
                    obj_filename = (
                        f"{room_prefix}{parent_prefix}_{mesh_path.stem}"
                        f"{scale_suffix}.obj"
                    )
                    obj_path = meshes_dir / obj_filename
                    base_texture_name = (
                        f"{room_prefix}{parent_prefix}_{mesh_path.stem}"
                        f"{scale_suffix}_tex"
                    )
                    base_color_name = (
                        f"{room_prefix}{parent_prefix}_{mesh_path.stem}"
                        f"{scale_suffix}_color"
                    )
                    expected_texture_file = (
                        f"{room_prefix}{parent_prefix}_{mesh_path.stem}"
                        f"{scale_suffix}_texture.png"
                    )

                    if not obj_path.exists():
                        success, texture_path, base_color = convert_gltf_to_obj(
                            gltf_path=mesh_path,
                            obj_path=obj_path,
                            texture_dir=meshes_dir,
                            scale=mesh_scale,
                        )
                        if not success:
                            if is_collision:
                                spec.delete(geom)
                            else:
                                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                                geom.size = [0.1, 0.1, 0.1]
                            return
                        if texture_path and texture_path.exists():
                            texture_name = base_texture_name
                            texture_assets[texture_name] = texture_path.name
                        elif base_color:
                            color_assets[base_color_name] = base_color
                    else:
                        existing_texture = meshes_dir / expected_texture_file
                        if existing_texture.exists():
                            texture_name = base_texture_name
                            texture_assets.setdefault(
                                texture_name, expected_texture_file
                            )
                        elif base_color_name not in color_assets:
                            base_color = get_gltf_base_color(mesh_path)
                            if base_color:
                                color_assets[base_color_name] = base_color

                    if not is_collision:
                        pbr_info = find_gltf_pbr_textures(mesh_path)
                        visual_sources[geom_name] = {
                            "gltf_path": str(mesh_path.resolve()),
                            "scale": mesh_scale,
                            "material_name": texture_name or base_color_name,
                            "pbr": pbr_info,
                            "physical_material": material_name,
                        }

                    if is_collision:
                        try:
                            collision_mesh = trimesh.load(obj_path, force="mesh")
                        except Exception:
                            spec.delete(geom)
                            return
                        if maybe_drop_degenerate_collision_geom(
                            spec=spec,
                            geom=geom,
                            geom_name=geom_name,
                            mesh=collision_mesh,
                            mesh_path=obj_path,
                        ):
                            return

                    mesh_assets[mesh_name] = obj_filename
                else:
                    try:
                        existing_mesh = trimesh.load(mesh_path, force="mesh")
                    except Exception:
                        if is_collision:
                            spec.delete(geom)
                        else:
                            geom.type = mujoco.mjtGeom.mjGEOM_BOX
                            geom.size = [0.05, 0.05, 0.05]
                        return

                    if mesh_scale != [1.0, 1.0, 1.0]:
                        apply_scale_to_trimesh(existing_mesh, mesh_scale)

                    if is_collision and maybe_drop_degenerate_collision_geom(
                        spec=spec,
                        geom=geom,
                        geom_name=geom_name,
                        mesh=existing_mesh,
                        mesh_path=mesh_path,
                    ):
                        return

                    dest_filename = build_mesh_asset_filename(
                        mesh_path=mesh_path,
                        sdf_dir=sdf_dir,
                        room_id=room_id,
                        scale=mesh_scale,
                    )
                    dest_path = meshes_dir / dest_filename
                    if mesh_path.parent == meshes_dir.resolve() and mesh_scale == [1, 1, 1]:
                        dest_filename = mesh_path.name
                    elif is_collision or not dest_path.exists():
                        if mesh_scale != [1.0, 1.0, 1.0]:
                            existing_mesh.export(dest_path)
                        else:
                            shutil.copy(mesh_path, dest_path)
                    mesh_assets[mesh_name] = dest_filename
            else:
                console_logger.warning(f"Mesh not found: {mesh_uri}")
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                geom.size = [0.1, 0.1, 0.1]
                return

            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = mesh_name
            if is_collision:
                geom.group = COACD
                geom.rgba = hull_color(geom_name)
            if not is_collision:
                if texture_name:
                    geom.material = texture_name
                elif base_color_name and base_color_name in color_assets:
                    geom.rgba = color_assets[base_color_name]
        return

    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [0.1, 0.1, 0.1]


def process_sdf_model(
    sdf_path: Path,
    sdf_dir: Path,
    model_name: str,
    transform_pos: list[float],
    transform_quat: list[float],
    is_static: bool,
    spec: mujoco.MjSpec,
    meshes_dir: Path,
    mesh_assets: dict[str, str],
    texture_assets: dict[str, str],
    color_assets: dict[str, list[float]],
    visual_sources: dict[str, dict[str, Any]],
    room_id: str = "",
    material_hint: str | None = None,
) -> tuple[list[str], list[dict[str, Any]], str]:
    """Process an SDF model and add bodies/joints/geoms to the MuJoCo spec."""
    tree = parse_sdf_with_drake_namespace(sdf_path)
    model_elem = tree.getroot().find(".//model")
    if model_elem is None:
        console_logger.warning(f"No model element in SDF: {sdf_path}")
        return [], [], "wood"

    prepare_collisions(sdf_path, model=model_elem, export_dir=meshes_dir)
    static_elem = model_elem.find("static")
    sdf_is_static = static_elem is not None and static_elem.text.lower() == "true"

    companion_meta = read_companion_physics_metadata(sdf_path)
    resolved_material = (
        material_hint
        or companion_meta.get("material")
        or infer_material_from_name(model_name, default="wood")
    )

    link_parents: dict[str, tuple[str, ET.Element | None]] = {}
    for joint_elem in model_elem.findall(".//joint"):
        parent_elem = joint_elem.find("parent")
        child_elem = joint_elem.find("child")
        if parent_elem is not None and child_elem is not None:
            link_parents[child_elem.text] = (parent_elem.text, joint_elem)

    links = model_elem.findall(".//link")
    link_absolute_poses: dict[str, tuple[list[float], list[float]]] = {}
    for link_elem in links:
        link_name = link_elem.get("name")
        link_absolute_poses[link_name] = parse_pose(link_elem.find("pose"))

    link_bodies: dict[str, mujoco._specs.MjsBody] = {}
    model_root = spec.worldbody.add_body(name=model_name)
    model_root.pos = transform_pos
    model_root.quat = transform_quat

    if not is_static and not sdf_is_static:
        model_root.add_freejoint(name=f"{model_name}_freejoint")

    joints_info: list[dict[str, Any]] = []
    processed: set[str] = set()
    while len(processed) < len(links):
        progress_made = False
        for link_elem in links:
            link_name = link_elem.get("name")
            if link_name in processed:
                continue

            parent_link_name, joint_elem = link_parents.get(link_name, (None, None))
            if parent_link_name is None:
                parent_body = model_root
                parent_abs_pos = [0.0, 0.0, 0.0]
                parent_abs_quat = [1.0, 0.0, 0.0, 0.0]
            elif parent_link_name in link_bodies:
                parent_body = link_bodies[parent_link_name]
                parent_abs_pos, parent_abs_quat = link_absolute_poses[parent_link_name]
            else:
                continue

            body_name = f"{model_name}_{link_name}"
            child_abs_pos, child_abs_quat = link_absolute_poses[link_name]
            rel_pos, rel_quat = compute_relative_pose(
                parent_abs_pos, parent_abs_quat, child_abs_pos, child_abs_quat
            )

            body = parent_body.add_body(name=body_name)
            body.pos = rel_pos
            body.quat = rel_quat

            inertial_elem = link_elem.find("inertial")
            if inertial_elem is not None:
                apply_inertial(body, inertial_elem)

            if joint_elem is not None:
                joint_type = joint_elem.get("type", "fixed")
                if joint_type != "fixed":
                    joint_pos, _ = parse_pose(joint_elem.find("pose"))
                    jinfo = add_joint_from_sdf(
                        body=body,
                        joint_elem=joint_elem,
                        child_abs_quat=child_abs_quat,
                        joint_pos=joint_pos,
                        name_prefix=body_name,
                    )
                    if jinfo is not None:
                        joints_info.append(jinfo)

            for collision_elem in link_elem.findall("collision"):
                add_geom_from_sdf(
                    spec=spec,
                    body=body,
                    geom_elem=collision_elem,
                    sdf_dir=sdf_dir,
                    meshes_dir=meshes_dir,
                    mesh_assets=mesh_assets,
                    texture_assets=texture_assets,
                    color_assets=color_assets,
                    visual_sources=visual_sources,
                    is_collision=True,
                    name_prefix=body_name,
                    room_id=room_id,
                    material_name=resolved_material,
                )

            for visual_elem in link_elem.findall("visual"):
                add_geom_from_sdf(
                    spec=spec,
                    body=body,
                    geom_elem=visual_elem,
                    sdf_dir=sdf_dir,
                    meshes_dir=meshes_dir,
                    mesh_assets=mesh_assets,
                    texture_assets=texture_assets,
                    color_assets=color_assets,
                    visual_sources=visual_sources,
                    is_collision=False,
                    name_prefix=body_name,
                    room_id=room_id,
                    material_name=resolved_material,
                )

            link_bodies[link_name] = body
            processed.add(link_name)
            progress_made = True

        if not progress_made:
            unprocessed = [
                l.get("name") for l in links if l.get("name") not in processed
            ]
            console_logger.warning(
                f"Could not process all links for {model_name}. Unprocessed: {unprocessed}"
            )
            break

    return [f"{model_name}_{l.get('name')}" for l in links], joints_info, resolved_material


def add_articulated_self_collision_exclusions(
    spec: mujoco.MjSpec, articulated_model_bodies: list[list[str]]
) -> None:
    for body_names in articulated_model_bodies:
        for i in range(len(body_names)):
            for j in range(i + 1, len(body_names)):
                exclude = spec.add_exclude()
                exclude.name = f"selfcol_{body_names[i]}_{body_names[j]}"
                exclude.bodyname1 = body_names[i]
                exclude.bodyname2 = body_names[j]


def add_mujoco_assets_to_spec(
    spec: mujoco.MjSpec,
    mesh_assets: dict[str, str],
    texture_assets: dict[str, str],
) -> None:
    for mesh_name, mesh_filename in mesh_assets.items():
        mesh = spec.add_mesh(name=mesh_name)
        mesh.file = mesh_filename

    for texture_name, texture_filename in texture_assets.items():
        texture = spec.add_texture(name=texture_name)
        texture.file = texture_filename
        texture.type = mujoco.mjtTexture.mjTEXTURE_2D
        material = spec.add_material(name=texture_name)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_name


def compile_and_write_mjcf(
    spec: mujoco.MjSpec,
    output_path: Path,
    meshes_dir: Path,
    mesh_assets: dict[str, str],
    texture_assets: dict[str, str],
) -> Path:
    original_cwd = os.getcwd()
    try:
        os.chdir(meshes_dir)
        dropped_meshes: set[str] = set()
        while True:
            try:
                spec.compile()
                break
            except ValueError as exc:
                bad_mesh = get_bad_mesh_name_from_compile_error(str(exc))
                if bad_mesh is None or bad_mesh in dropped_meshes:
                    raise
                if not drop_bad_collision_mesh_from_spec(spec, bad_mesh, mesh_assets):
                    raise
                dropped_meshes.add(bad_mesh)
        xml_string = spec.to_xml()
    finally:
        os.chdir(original_cwd)

    xml_string = re.sub(
        r"<compiler([^/]*)/\s*>",
        r'<compiler\1 meshdir="meshes" texturedir="meshes"/>',
        xml_string,
    )
    xml_string = re.sub(
        r"<compiler([^/>]*)>",
        r'<compiler\1 meshdir="meshes" texturedir="meshes">',
        xml_string,
    )
    output_path.write_text(xml_string, encoding="utf-8")
    audit_collisions(output_path)
    return output_path


def export_house_to_mujoco(
    house: HouseScene,
    output_dir: Path,
    include_floor_plan: bool = True,
    weld_furniture: bool = True,
    timestep: float = 0.002,
    exclude_object_ids: set[str] | None = None,
) -> tuple[Path, Path]:
    """Export a HouseScene to MuJoCo MJCF + ``mujoco_body_map.json``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    output_path = output_dir / "scene.xml"
    body_map_path = output_dir / "mujoco_body_map.json"

    spec = create_mujoco_spec_with_environment(
        model_name=f"scene_{house.house_dir.name}",
        ground_collides=False,
        timestep=timestep,
    )

    mesh_assets: dict[str, str] = {}
    texture_assets: dict[str, str] = {}
    color_assets: dict[str, list[float]] = {}
    visual_sources: dict[str, dict[str, Any]] = {}
    articulated_model_bodies: list[list[str]] = []
    body_map: dict[str, dict[str, Any]] = {}
    excluded = exclude_object_ids or set()

    dmd_path = house.house_dir / "combined_house" / "house.dmd.yaml"
    welded_models = (
        get_welded_models(parse_dmd_yaml(dmd_path)) if dmd_path.exists() else set()
    )

    def _add_scene_object(
        obj: SceneObject,
        is_static: bool,
        room_id: str,
        room_offset: np.ndarray,
        parent_composite_id: str | None = None,
        composite_role: str | None = None,
    ) -> list[str]:
        if not obj.sdf_path or not obj.sdf_path.exists():
            console_logger.warning(f"SDF not found for {obj.name}: {obj.sdf_path}")
            return []

        room_prefix = f"{room_id}_" if room_id else ""
        model_name = f"{room_prefix}{obj.object_id}"
        translation = obj.transform.translation()
        rotation = obj.transform.rotation().ToQuaternion()
        mat_hint = obj.metadata.get("material") if obj.metadata else None

        body_names, joints_info, resolved_material = process_sdf_model(
            sdf_path=obj.sdf_path,
            sdf_dir=obj.sdf_path.parent,
            model_name=model_name,
            transform_pos=[float(translation[i]) for i in range(3)],
            transform_quat=[
                float(rotation.w()),
                float(rotation.x()),
                float(rotation.y()),
                float(rotation.z()),
            ],
            is_static=is_static,
            spec=spec,
            meshes_dir=meshes_dir,
            mesh_assets=mesh_assets,
            texture_assets=texture_assets,
            color_assets=color_assets,
            visual_sources=visual_sources,
            room_id=room_id,
            material_hint=mat_hint,
        )
        if not body_names:
            return []

        is_articulated = len(joints_info) > 0
        contact_props = get_contact_properties(resolved_material)
        body_map[model_name] = {
            "model_name": model_name,
            "room_id": room_id,
            "room_offset": [float(room_offset[i]) for i in range(3)],
            "object_id": str(obj.object_id),
            "name": obj.name,
            "object_type": obj.object_type.value,
            "is_static": bool(is_static),
            "is_articulated": is_articulated,
            "sdf_path": str(obj.sdf_path.resolve()),
            "geometry_path": (
                str(obj.geometry_path.resolve()) if obj.geometry_path else None
            ),
            "material": resolved_material,
            "contact": {
                "static_friction": contact_props.static_friction,
                "dynamic_friction": contact_props.dynamic_friction,
                "restitution": contact_props.restitution,
            },
            "links": body_names,
            "joints": joints_info,
            "parent_composite_id": parent_composite_id,
            "composite_role": composite_role,
        }
        return body_names

    for room_id, room in house.rooms.items():
        room_offset_x, room_offset_y = house._get_room_position(room_id)
        room_offset = np.array([room_offset_x, room_offset_y, 0.0])

        if include_floor_plan and room.room_geometry and room.room_geometry.sdf_path:
            sdf_path = room.room_geometry.sdf_path
            if sdf_path.exists():
                room_mat = None
                if house.layout and house.layout.room_materials.get(room_id):
                    rm = house.layout.room_materials[room_id]
                    if rm.floor_material:
                        room_mat = infer_material_from_name(
                            rm.floor_material.material_id, default="wood_floor"
                        )
                rg_obj = SceneObject(
                    object_id=UniqueID(f"room_geometry_{room_id}"),
                    object_type=ObjectType.FLOOR,
                    name=f"room_geometry_{room_id}",
                    description=f"Room geometry for {room_id}",
                    transform=RigidTransform(p=room_offset),
                    sdf_path=sdf_path,
                    metadata={"material": room_mat or "wood_floor"},
                )
                _add_scene_object(
                    rg_obj, is_static=True, room_id=room_id, room_offset=room_offset
                )

        for obj in room.objects.values():
            if obj.object_type in (ObjectType.WALL, ObjectType.FLOOR):
                continue
            if str(obj.object_id) in excluded:
                continue

            composite_type = obj.metadata.get("composite_type")
            if composite_type in ("stack", "pile", "filled_container"):
                members = expand_composite_to_members(obj, room_offset)
                parent_id = str(obj.object_id)
                for idx, (sdf_path, transform, name, role) in enumerate(members):
                    member_id = f"{parent_id}m{idx}"
                    if member_id in excluded or not sdf_path.exists():
                        continue
                    member_obj = SceneObject(
                        object_id=UniqueID(member_id),
                        object_type=ObjectType.MANIPULAND,
                        name=f"{name}_m{idx}",
                        description=f"Member of {obj.name}",
                        transform=transform,
                        sdf_path=sdf_path,
                    )
                    _add_scene_object(
                        member_obj,
                        is_static=False,
                        room_id=room_id,
                        room_offset=room_offset,
                        parent_composite_id=parent_id,
                        composite_role=role,
                    )
                continue

            id_suffix = str(obj.object_id).split("_")[-1][:8]
            dmd_model_name = (
                f"{room_id}_{obj.name.lower().replace(' ', '_')}_{id_suffix}"
            )
            is_welded_in_dmd = dmd_model_name in welded_models
            is_mounted = obj.object_type in (
                ObjectType.WALL_MOUNTED,
                ObjectType.CEILING_MOUNTED,
            )
            should_be_static = (
                is_welded_in_dmd
                or is_mounted
                or (weld_furniture and obj.object_type == ObjectType.FURNITURE)
            )

            obj_translation = obj.transform.translation() + room_offset
            obj_with_offset = SceneObject(
                object_id=obj.object_id,
                object_type=obj.object_type,
                name=obj.name,
                description=obj.description,
                transform=RigidTransform(R=obj.transform.rotation(), p=obj_translation),
                sdf_path=obj.sdf_path,
                geometry_path=obj.geometry_path,
                image_path=obj.image_path,
                support_surfaces=obj.support_surfaces,
                placement_info=obj.placement_info,
                metadata=obj.metadata,
            )
            body_names = _add_scene_object(
                obj_with_offset,
                is_static=should_be_static,
                room_id=room_id,
                room_offset=room_offset,
            )
            if len(body_names) > 1:
                articulated_model_bodies.append(body_names)

    add_articulated_self_collision_exclusions(spec, articulated_model_bodies)
    add_mujoco_assets_to_spec(spec, mesh_assets, texture_assets)
    compile_and_write_mjcf(
        spec=spec,
        output_path=output_path,
        meshes_dir=meshes_dir,
        mesh_assets=mesh_assets,
        texture_assets=texture_assets,
    )

    body_map_payload = {
        "scene_dir": str(house.house_dir.resolve()),
        "weld_furniture": weld_furniture,
        "bodies": body_map,
        "visual_sources": visual_sources,
    }
    body_map_path.write_text(
        json.dumps(body_map_payload, indent=2) + "\n", encoding="utf-8"
    )
    return output_path, body_map_path


def export_dmd_scene_to_mujoco(
    scene_dir: Path,
    dmd_path: Path,
    output_dir: Path,
    include_floor_plan: bool = True,
    weld_furniture: bool = True,
    timestep: float = 0.002,
) -> tuple[Path, Path]:
    """Export a scene directly from ``house.dmd.yaml`` + referenced SDF assets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    output_path = output_dir / "scene.xml"
    body_map_path = output_dir / "mujoco_body_map.json"

    spec = create_mujoco_spec_with_environment(
        model_name=f"scene_{scene_dir.name}",
        ground_collides=False,
        timestep=timestep,
    )

    mesh_assets: dict[str, str] = {}
    texture_assets: dict[str, str] = {}
    color_assets: dict[str, list[float]] = {}
    visual_sources: dict[str, dict[str, Any]] = {}
    articulated_model_bodies: list[list[str]] = []
    body_map: dict[str, dict[str, Any]] = {}

    directives = parse_dmd_yaml(dmd_path)
    model_directives = get_model_directives(directives)
    welded_models = get_welded_models(directives)
    weld_directives = get_weld_directives_by_model(directives)

    builder, plant, scene_graph = create_plant_from_dmd(dmd_path, scene_dir)
    del builder, scene_graph
    context = plant.CreateDefaultContext()

    for add_model_data in model_directives:
        model_name = add_model_data.get("name")
        file_uri = add_model_data.get("file")
        if not model_name or not file_uri:
            continue
        if not include_floor_plan and model_name.startswith("room_geometry_"):
            continue

        sdf_path = resolve_scene_file_uri(
            file_uri, scene_dir=scene_dir, dmd_dir=dmd_path.parent
        )
        if sdf_path is None or not sdf_path.exists():
            continue

        room_id = infer_room_id_from_scene_asset_path(scene_dir, sdf_path)
        link_absolute_poses, root_links = get_sdf_link_poses_and_roots(sdf_path)
        reference_link_name = get_dmd_reference_link_name(
            add_model_data=add_model_data,
            weld_data=weld_directives.get(model_name),
            link_absolute_poses=link_absolute_poses,
            root_links=root_links,
        )
        if reference_link_name is None:
            continue

        try:
            model_instance = plant.GetModelInstanceByName(model_name)
            reference_body = plant.GetBodyByName(reference_link_name, model_instance)
        except RuntimeError:
            continue

        x_wl = plant.EvalBodyPoseInWorld(context, reference_body)
        ref_pos, ref_quat = link_absolute_poses.get(
            reference_link_name, ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        )
        x_ml = RigidTransform(RotationMatrix(Quaternion(wxyz=ref_quat)), ref_pos)
        x_wm = x_wl @ x_ml.inverse()
        q_wm = x_wm.rotation().ToQuaternion()

        is_furniture = infer_is_furniture_from_sdf_path(sdf_path)
        is_static = model_name in welded_models or (weld_furniture and is_furniture)

        body_names, joints_info, resolved_material = process_sdf_model(
            sdf_path=sdf_path,
            sdf_dir=sdf_path.parent,
            model_name=model_name,
            transform_pos=[float(x_wm.translation()[i]) for i in range(3)],
            transform_quat=[
                float(q_wm.w()),
                float(q_wm.x()),
                float(q_wm.y()),
                float(q_wm.z()),
            ],
            is_static=is_static,
            spec=spec,
            meshes_dir=meshes_dir,
            mesh_assets=mesh_assets,
            texture_assets=texture_assets,
            color_assets=color_assets,
            visual_sources=visual_sources,
            room_id=room_id,
        )
        if not body_names:
            continue

        if len(body_names) > 1:
            articulated_model_bodies.append(body_names)

        contact_props = get_contact_properties(resolved_material)
        obj_type = (
            "floor"
            if model_name.startswith("room_geometry_")
            else ("furniture" if is_furniture else "manipuland")
        )
        body_map[model_name] = {
            "model_name": model_name,
            "room_id": room_id,
            "room_offset": [0.0, 0.0, 0.0],
            "object_id": model_name,
            "name": model_name,
            "object_type": obj_type,
            "is_static": bool(is_static),
            "is_articulated": len(joints_info) > 0,
            "sdf_path": str(sdf_path.resolve()),
            "geometry_path": None,
            "material": resolved_material,
            "contact": {
                "static_friction": contact_props.static_friction,
                "dynamic_friction": contact_props.dynamic_friction,
                "restitution": contact_props.restitution,
            },
            "links": body_names,
            "joints": joints_info,
            "parent_composite_id": None,
            "composite_role": None,
        }

    add_articulated_self_collision_exclusions(spec, articulated_model_bodies)
    add_mujoco_assets_to_spec(spec, mesh_assets, texture_assets)
    compile_and_write_mjcf(
        spec=spec,
        output_path=output_path,
        meshes_dir=meshes_dir,
        mesh_assets=mesh_assets,
        texture_assets=texture_assets,
    )
    body_map_payload = {
        "scene_dir": str(scene_dir.resolve()),
        "weld_furniture": weld_furniture,
        "bodies": body_map,
        "visual_sources": visual_sources,
    }
    body_map_path.write_text(
        json.dumps(body_map_payload, indent=2) + "\n", encoding="utf-8"
    )
    return output_path, body_map_path


def export_sdf_to_mujoco(
    sdf_path: Path,
    output_dir: Path,
    is_static: bool = False,
    timestep: float = 0.002,
) -> tuple[Path, Path]:
    """Export a standalone SDF file to MuJoCo MJCF + body map."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    output_path = output_dir / "scene.xml"
    body_map_path = output_dir / "mujoco_body_map.json"

    spec = create_mujoco_spec_with_environment(
        model_name=sdf_path.stem, ground_collides=True, timestep=timestep
    )
    mesh_assets: dict[str, str] = {}
    texture_assets: dict[str, str] = {}
    color_assets: dict[str, list[float]] = {}
    visual_sources: dict[str, dict[str, Any]] = {}

    tree = parse_sdf_with_drake_namespace(sdf_path)
    model_elem = tree.getroot().find(".//model")
    if model_elem is None:
        raise ValueError(f"No model element in SDF: {sdf_path}")
    model_name = model_elem.get("name", sdf_path.stem)

    body_names, joints_info, resolved_material = process_sdf_model(
        sdf_path=sdf_path,
        sdf_dir=sdf_path.parent,
        model_name=model_name,
        transform_pos=[0.0, 0.0, 0.5],
        transform_quat=[1.0, 0.0, 0.0, 0.0],
        is_static=is_static,
        spec=spec,
        meshes_dir=meshes_dir,
        mesh_assets=mesh_assets,
        texture_assets=texture_assets,
        color_assets=color_assets,
        visual_sources=visual_sources,
        room_id="",
    )
    if len(body_names) > 1:
        add_articulated_self_collision_exclusions(spec, [body_names])
    add_mujoco_assets_to_spec(spec, mesh_assets, texture_assets)
    compile_and_write_mjcf(
        spec=spec,
        output_path=output_path,
        meshes_dir=meshes_dir,
        mesh_assets=mesh_assets,
        texture_assets=texture_assets,
    )
    contact_props = get_contact_properties(resolved_material)
    body_map_payload = {
        "scene_dir": str(sdf_path.parent.resolve()),
        "weld_furniture": is_static,
        "bodies": {
            model_name: {
                "model_name": model_name,
                "room_id": "",
                "room_offset": [0.0, 0.0, 0.0],
                "object_id": model_name,
                "name": model_name,
                "object_type": "furniture" if is_static else "manipuland",
                "is_static": bool(is_static),
                "is_articulated": len(joints_info) > 0,
                "sdf_path": str(sdf_path.resolve()),
                "geometry_path": None,
                "material": resolved_material,
                "contact": {
                    "static_friction": contact_props.static_friction,
                    "dynamic_friction": contact_props.dynamic_friction,
                    "restitution": contact_props.restitution,
                },
                "links": body_names,
                "joints": joints_info,
                "parent_composite_id": None,
                "composite_role": None,
            }
        },
        "visual_sources": visual_sources,
    }
    body_map_path.write_text(
        json.dumps(body_map_payload, indent=2) + "\n", encoding="utf-8"
    )
    return output_path, body_map_path
