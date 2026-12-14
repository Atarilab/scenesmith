"""Bridge between Articraft generative CAD/articulation and SceneSmith SDFs.

Invokes the local Articraft CLI to generate multi-link articulated 3D assets
from prompts and optional metric bounding boxes. Imports either native MJCF
or USDZ via Articraft's MuJoCo exporter into SceneSmith SDFormat 1.7 packages
(Z-up, +Y front, bottom at z=0, XY-centered, conditioned convex colliders,
explicit positive-definite inertia, and per-link PBR glTF visual meshes).

Also provides ``mutate_sdf_latent_parameters()`` to synthesize visually-identical
latent-world variants (differing in hidden mass, CoM offset, friction, joint
damping/jam limits, or joint kinematic mode) for Bayesian world-belief tasks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from scipy.spatial.transform import Rotation

from scenesmith.agent_utils.coacd_sdf import prepare_collisions
from scenesmith.agent_utils.convex_decomposition import decompose_parts
from scenesmith.agent_utils.materials import (
    get_contact_properties,
    infer_material_from_name,
)
from scenesmith.agent_utils.sdf_generator import (
    add_self_collision_filter,
    add_surface_contact_properties,
)
from scenesmith.utils.inertia_utils import ensure_valid_inertia
from scenesmith.utils.sdf_utils import has_movable_joint

console_logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = Path("data/articraft_cache")

# Z-up (Articraft / Drake) -> Y-up (glTF 2.0) transform: (x, y, z) -> (x, z, -y).
ZUP_TO_YUP_4X4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# 180-degree Z-rotation: Articraft front (-Y) -> SceneSmith front (+Y).
RZ_PI_4X4 = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


@dataclass
class ArticraftConfig:
    """Configuration for Articraft generative articulated asset authoring."""

    articraft_dir: Path | str | None = None
    provider: str | None = None
    model: str | None = None
    effort: str = "high"
    cache_dir: Path | str = DEFAULT_CACHE_DIR
    use_textures: bool = False
    physx_max_vertices_per_hull: int = 64
    timeout_s: float = 900.0
    rotate_front_180: bool = True
    mounted: bool = False


@dataclass
class ArticraftSdfResult:
    """Result of generating/compiling and converting an Articraft asset to SDF."""

    asset_name: str
    sdf_path: Path
    combined_gltf_path: Path
    sdf_dir: Path
    bbox_min: list[float]
    bbox_max: list[float]
    joints: list[dict[str, Any]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    source_run_dir: Path | None = None
    from_cache: bool = False


def resolve_articraft_dir(configured: Path | str | None = None) -> Path:
    """Locate the local Articraft installation directory."""
    location = configured or os.environ.get("SCENESMITH_ARTICRAFT_DIR")
    if location:
        return Path(location).expanduser().resolve()
    candidates = (
        REPO_ROOT / "external" / "Articraft",
        REPO_ROOT.parent / "Articraft",
        REPO_ROOT.parent / "embody" / "third_party" / "Articraft",
    )
    return next((d for d in candidates if d.is_dir()), candidates[0])


def resolve_articraft_python(articraft_dir: Path | str | None = None) -> Path | None:
    """Locate Articraft's virtualenv python without resolving symlinks."""
    root = resolve_articraft_dir(articraft_dir)
    py = root / ".venv" / "bin" / "python"
    if py.exists():
        return py.absolute()
    # Also check embody's envs/articraft/.venv if present.
    alt = root.parent.parent / "envs" / "articraft" / ".venv" / "bin" / "python"
    if alt.exists():
        return alt.absolute()
    return None


def _sanitize_slug(name: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)
    return (slug[:max_len].rstrip("_")) or "articraft_asset"


def write_box_pointcloud(
    dimensions_xyz: tuple[float, float, float],
    output_path: Path,
    samples_per_edge: int = 12,
) -> Path:
    """Write a Z-up, bottom-at-z=0 surface pointcloud ``.npy`` matching target box dims."""
    w, d, h = (float(dimensions_xyz[0]), float(dimensions_xyz[1]), float(dimensions_xyz[2]))
    xs = np.linspace(-w / 2.0, w / 2.0, samples_per_edge)
    ys = np.linspace(-d / 2.0, d / 2.0, samples_per_edge)
    zs = np.linspace(0.0, h, samples_per_edge)

    pts: list[np.ndarray] = []
    # Top and bottom faces
    gx, gy = np.meshgrid(xs, ys)
    pts.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
    pts.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, h)]))
    # Front and back faces
    gx2, gz2 = np.meshgrid(xs, zs)
    pts.append(np.column_stack([gx2.ravel(), np.full(gx2.size, -d / 2.0), gz2.ravel()]))
    pts.append(np.column_stack([gx2.ravel(), np.full(gx2.size, d / 2.0), gz2.ravel()]))
    # Left and right faces
    gy3, gz3 = np.meshgrid(ys, zs)
    pts.append(np.column_stack([np.full(gy3.size, -w / 2.0), gy3.ravel(), gz3.ravel()]))
    pts.append(np.column_stack([np.full(gy3.size, w / 2.0), gy3.ravel(), gz3.ravel()]))

    cloud = np.vstack(pts).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, cloud)
    return output_path


def _quat_wxyz_to_mat(q: list[float]) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = arr / n
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _mat4_to_sdf_pose(T: np.ndarray) -> str:
    t = T[:3, 3]
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
    return (
        f"{float(t[0]):.6f} {float(t[1]):.6f} {float(t[2]):.6f} "
        f"{float(rpy[0]):.6f} {float(rpy[1]):.6f} {float(rpy[2]):.6f}"
    )


def _parse_floats(attr: str | None, default: list[float]) -> list[float]:
    if not attr:
        return list(default)
    vals = [float(x) for x in attr.strip().split()]
    return vals if len(vals) == len(default) else list(default)


def _export_colored_gltf(
    meshes_with_rgba: list[tuple[trimesh.Trimesh, list[float]]],
    output_gltf: Path,
    roughness: float = 0.55,
    metallic: float = 0.1,
) -> None:
    """Export one or more Z-up meshes as a Y-up PBR glTF scene preserving per-part RGBA."""
    scene = trimesh.Scene()
    for idx, (m_zup, rgba) in enumerate(meshes_with_rgba):
        m_yup = m_zup.copy()
        m_yup.apply_transform(ZUP_TO_YUP_4X4)
        base_rgba = [
            float(np.clip(rgba[0], 0.0, 1.0)),
            float(np.clip(rgba[1], 0.0, 1.0)),
            float(np.clip(rgba[2], 0.0, 1.0)),
            float(np.clip(rgba[3], 0.0, 1.0)) if len(rgba) >= 4 else 1.0,
        ]
        mat = trimesh.visual.material.PBRMaterial(
            name=f"mat_{idx}",
            baseColorFactor=base_rgba,
            metallicFactor=float(metallic),
            roughnessFactor=float(roughness),
        )
        m_yup.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m_yup, node_name=f"part_{idx}", geom_name=f"geom_{idx}")

    output_gltf.parent.mkdir(parents=True, exist_ok=True)
    exported = trimesh.exchange.gltf.export_gltf(scene, embed_buffers=True)
    output_gltf.write_bytes(exported["model.gltf"])


def _estimate_material_pbr_scalars(material_name: str) -> tuple[float, float]:
    low = (material_name or "").lower()
    if any(k in low for k in ("steel", "aluminum", "metal", "iron", "chrome")):
        return 0.30, 0.85
    if any(k in low for k in ("painted", "powder")):
        return 0.40, 0.25
    if any(k in low for k in ("glass",)):
        return 0.05, 0.0
    if any(k in low for k in ("ceramic", "plastic", "abs")):
        return 0.38, 0.0
    if any(k in low for k in ("wood", "oak", "walnut")):
        return 0.58, 0.0
    return 0.65, 0.05


def convert_articraft_mjcf_to_drake_sdf(
    mjcf_path: Path,
    output_dir: Path,
    asset_name: str,
    material_hint: str | None = None,
    rotate_front_180: bool = True,
    physx_max_vertices_per_hull: int = 64,
    source_run_dir: Path | None = None,
) -> ArticraftSdfResult:
    """Convert an Articraft compiled ``result/mjcf/model.xml`` into a canonical SceneSmith SDF."""
    mjcf_path = Path(mjcf_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir_rel = (compiler.get("meshdir") if compiler is not None else None) or "meshes"
    mesh_root = (mjcf_path.parent / meshdir_rel).resolve()

    # The USDZ exporter embeds triangle meshes in the XML. Older versions
    # reference external OBJs for visual and collision geometry.
    meshes: dict[str, trimesh.Trimesh] = {}
    colors: dict[str, list[float]] = {}
    manifest = mjcf_path.parent.parent / "model.json"
    if manifest.is_file():
        for body in json.loads(manifest.read_text()).get("rigid_bodies", []):
            for shape in body.get("shapes", []):
                if shape.get("color"):
                    colors[f"{body['name']}_{shape['name']}"] = shape["color"]

    asset_el = root.find("asset")
    if asset_el is not None:
        for mesh_el in asset_el.findall("mesh"):
            mname = mesh_el.get("name") or Path(mesh_el.get("file", "")).stem
            mfile = mesh_el.get("file", "")
            if mesh_el.get("vertex") and mesh_el.get("face"):
                meshes[mname] = trimesh.Trimesh(
                    vertices=np.fromstring(mesh_el.attrib["vertex"], sep=" ").reshape(
                        -1, 3
                    ),
                    faces=np.fromstring(
                        mesh_el.attrib["face"], sep=" ", dtype=int
                    ).reshape(-1, 3),
                    process=False,
                )
            elif mfile:
                cand = (mesh_root / mfile).resolve()
                if not cand.exists():
                    cand = (mjcf_path.parent / mfile).resolve()
                if cand.exists():
                    meshes[mname] = trimesh.load(cand, force="mesh")

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"Articraft MJCF has no <worldbody>: {mjcf_path}")

    # Collect body hierarchy & world transforms in Articraft model frame.
    bodies: list[dict[str, Any]] = []

    def _walk_body(
        body_el: ET.Element,
        parent_name: str | None,
        T_parent: np.ndarray,
    ) -> None:
        bname = body_el.get("name") or f"link_{len(bodies)}"
        pos = _parse_floats(body_el.get("pos"), [0.0, 0.0, 0.0])
        quat = _parse_floats(body_el.get("quat"), [1.0, 0.0, 0.0, 0.0])
        T_rel = np.eye(4)
        T_rel[:3, :3] = _quat_wxyz_to_mat(quat)
        T_rel[:3, 3] = pos
        T_model = T_parent @ T_rel

        # Parse joints connecting parent -> this body (ignore freejoint).
        joints: list[dict[str, Any]] = []
        for j_el in body_el.findall("joint"):
            jtype = j_el.get("type", "hinge")
            if jtype == "free":
                continue
            jname = j_el.get("name") or f"{bname}_joint_{len(joints)}"
            jpos = _parse_floats(j_el.get("pos"), [0.0, 0.0, 0.0])
            jaxis = _parse_floats(j_el.get("axis"), [0.0, 0.0, 1.0])
            norm = float(np.linalg.norm(jaxis))
            if norm > 1e-8:
                jaxis = [float(v / norm) for v in jaxis]
            jrange_str = j_el.get("range")
            jrange = (
                [float(x) for x in jrange_str.strip().split()[:2]]
                if jrange_str
                else None
            )
            jdamp_str = j_el.get("damping")
            jdamping = float(jdamp_str.strip().split()[0]) if jdamp_str else 0.25
            joints.append(
                {
                    "name": jname,
                    "mj_type": jtype,
                    "sdf_type": "prismatic" if jtype == "slide" else "revolute",
                    "pos": jpos,
                    "axis": jaxis,
                    "range": jrange,
                    "damping": max(jdamping, 0.05),
                }
            )

        # Parse inertial element if present.
        inertial_el = body_el.find("inertial")
        inertial_data: dict[str, Any] | None = None
        if inertial_el is not None:
            mass = float(inertial_el.get("mass", "0.5"))
            ipos = _parse_floats(inertial_el.get("pos"), [0.0, 0.0, 0.0])
            iquat = _parse_floats(inertial_el.get("quat"), [1.0, 0.0, 0.0, 0.0])
            diag = _parse_floats(inertial_el.get("diaginertia"), [1e-3, 1e-3, 1e-3])
            inertial_data = {
                "mass": max(mass, 0.02),
                "pos": ipos,
                "quat": iquat,
                "diaginertia": diag,
            }

        visuals: list[dict[str, Any]] = []
        collisions: list[dict[str, Any]] = []
        for g_el in body_el.findall("geom"):
            gtype = g_el.get("type", "mesh")
            mesh_name = g_el.get("mesh")
            if gtype != "mesh" or not mesh_name or mesh_name not in meshes:
                continue
            group = int(g_el.get("group", "0"))
            contype = int(g_el.get("contype", "1"))
            conaffinity = int(g_el.get("conaffinity", "1"))
            gpos = _parse_floats(g_el.get("pos"), [0.0, 0.0, 0.0])
            gquat = _parse_floats(g_el.get("quat"), [1.0, 0.0, 0.0, 0.0])
            T_geom = np.eye(4)
            T_geom[:3, :3] = _quat_wxyz_to_mat(gquat)
            T_geom[:3, 3] = gpos
            rgba = _parse_floats(
                g_el.get("rgba"), colors.get(mesh_name, [0.7, 0.7, 0.7, 1.0])
            )
            fric = _parse_floats(g_el.get("friction"), [0.6, 0.005, 0.0001])

            entry = {
                "name": g_el.get("name") or mesh_name,
                "mesh": meshes[mesh_name],
                "T_geom": T_geom,
                "rgba": rgba,
                "friction": fric[0],
            }
            is_visual = (group == 2) or (contype == 0 and conaffinity == 0)
            if is_visual:
                visuals.append(entry)
            else:
                collisions.append(entry)

        bodies.append(
            {
                "name": bname,
                "parent": parent_name,
                "T_model": T_model,
                "joints": joints,
                "inertial": inertial_data,
                "visuals": visuals or collisions,
                "collisions": collisions,
            }
        )

        for child_el in body_el.findall("body"):
            _walk_body(child_el, bname, T_model)

    for top_body in worldbody.findall("body"):
        _walk_body(top_body, None, np.eye(4))

    if not bodies:
        raise ValueError(f"No <body> elements found in Articraft MJCF: {mjcf_path}")

    # Compute canonicalization transform: optional Rz(pi), then XY-center & bottom at z=0.
    R_rot = RZ_PI_4X4 if rotate_front_180 else np.eye(4)
    all_pts_rot: list[np.ndarray] = []
    for b in bodies:
        src_list = b["visuals"] or b["collisions"]
        for g in src_list:
            m = g["mesh"]
            if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0:
                T_total = R_rot @ b["T_model"] @ g["T_geom"]
                v_world = trimesh.transform_points(m.vertices, T_total)
                all_pts_rot.append(v_world)

    if not all_pts_rot:
        raise ValueError(f"No valid mesh geometry found in Articraft MJCF: {mjcf_path}")

    pts_concat = np.vstack(all_pts_rot)
    pmin = pts_concat.min(axis=0)
    pmax = pts_concat.max(axis=0)
    cx = 0.5 * (pmin[0] + pmax[0])
    cy = 0.5 * (pmin[1] + pmax[1])
    zmin = pmin[2]

    T_shift = np.eye(4)
    T_shift[:3, 3] = [-cx, -cy, -zmin]
    T_canon = T_shift @ R_rot

    bbox_min = (pmin - np.array([cx, cy, zmin])).tolist()
    bbox_max = (pmax - np.array([cx, cy, zmin])).tolist()

    resolved_material = material_hint or infer_material_from_name(asset_name, default="wood")
    roughness_val, metallic_val = _estimate_material_pbr_scalars(resolved_material)

    # Build SDFormat 1.7 XML.
    sdf_root = ET.Element("sdf", version="1.7")
    model_el = ET.SubElement(sdf_root, "model", name=asset_name)

    combined_visuals_model: list[tuple[trimesh.Trimesh, list[float]]] = []
    exported_joints: list[dict[str, Any]] = []
    link_names: list[str] = []
    total_mass = 0.0

    # Keep authored shapes separate and preserve local frames. A single convex
    # hull of a concave shape would fill apertures and wheel forks.
    shapes = [
        shape
        for body in bodies
        for shape in (body["collisions"] or body["visuals"])
    ]
    decomposed = decompose_parts(
        [shape["mesh"] for shape in shapes],
        max_vertices=physx_max_vertices_per_hull,
        multipart=any(len(b["collisions"] or b["visuals"]) > 1 for b in bodies),
    )
    for shape, pieces in zip(shapes, decomposed, strict=True):
        shape["pieces"] = pieces

    for b in bodies:
        lname = b["name"]
        link_names.append(lname)
        T_link_canon = T_canon @ b["T_model"]
        link_el = ET.SubElement(model_el, "link", name=lname)
        ET.SubElement(link_el, "pose").text = _mat4_to_sdf_pose(T_link_canon)

        # Export per-link visual glTF(s) and collect combined visual.
        link_vis_meshes: list[tuple[trimesh.Trimesh, list[float]]] = []
        for g in b["visuals"]:
            m = g["mesh"]
            if not isinstance(m, trimesh.Trimesh) or len(m.vertices) == 0:
                continue
            m_local = m.copy()
            m_local.apply_transform(g["T_geom"])
            link_vis_meshes.append((m_local, g["rgba"]))
            m_model = m_local.copy()
            m_model.apply_transform(T_link_canon)
            combined_visuals_model.append((m_model, g["rgba"]))

        if link_vis_meshes:
            vis_gltf_name = f"{lname}_visual.gltf"
            _export_colored_gltf(
                link_vis_meshes,
                out_dir / vis_gltf_name,
                roughness=roughness_val,
                metallic=metallic_val,
            )
            vis_el = ET.SubElement(link_el, "visual", name=f"{lname}_visual")
            geom_el = ET.SubElement(vis_el, "geometry")
            mesh_el = ET.SubElement(geom_el, "mesh")
            ET.SubElement(mesh_el, "uri").text = vis_gltf_name

        # Transform each CoACD patch from shape coordinates into link coordinates.
        coll_meshes_local: list[trimesh.Trimesh] = []
        raw_coll_sources = b["collisions"] or b["visuals"]
        for cidx, g in enumerate(raw_coll_sources):
            for pidx, piece in enumerate(g["pieces"]):
                piece.apply_transform(g["T_geom"])
                coll_meshes_local.append(piece)
                c_filename = f"{lname}_collision_{cidx}_{pidx}.obj"
                piece.export(out_dir / c_filename, digits=14)
                col_el = ET.SubElement(link_el, "collision", name=f"{lname}_col_{cidx}_{pidx}")
                cgeom = ET.SubElement(col_el, "geometry")
                cmesh = ET.SubElement(cgeom, "mesh")
                ET.SubElement(cmesh, "uri").text = c_filename
                ET.SubElement(cmesh, "{drake.mit.edu}declare_convex")
                add_surface_contact_properties(col_el, resolved_material)

        # Author explicit positive-definite <inertial> in link frame.
        inert = b["inertial"]
        if inert is not None:
            mass = float(inert["mass"])
            ipos = inert["pos"]
            R_i = _quat_wxyz_to_mat(inert["quat"])
            diag = np.maximum(np.asarray(inert["diaginertia"], dtype=float), 1e-5)
            I_body = R_i @ np.diag(diag) @ R_i.T
        else:
            # Estimate mass/inertia from collision volume if Articraft omitted it.
            all_v = (
                np.vstack([m.vertices for m in coll_meshes_local])
                if coll_meshes_local
                else np.zeros((1, 3))
            )
            ext = np.maximum(np.ptp(all_v, axis=0), 0.02)
            ipos = (0.5 * (all_v.min(axis=0) + all_v.max(axis=0))).tolist()
            mass = max(0.2, float(np.prod(ext)) * 120.0)
            I_body = np.diag(
                [
                    mass * (ext[1] ** 2 + ext[2] ** 2) / 12.0,
                    mass * (ext[0] ** 2 + ext[2] ** 2) / 12.0,
                    mass * (ext[0] ** 2 + ext[1] ** 2) / 12.0,
                ]
            )
        I_valid = ensure_valid_inertia(I_body)
        # Apply minimum eigenvalue floor for MuJoCo/PhysX stability.
        eigvals, eigvecs = np.linalg.eigh(I_valid)
        eigvals = np.maximum(eigvals, max(1e-5, 0.005 * mass * 0.01))
        I_valid = ensure_valid_inertia(eigvecs @ np.diag(eigvals) @ eigvecs.T)
        total_mass += mass

        inert_el = ET.SubElement(link_el, "inertial")
        ET.SubElement(inert_el, "pose").text = (
            f"{ipos[0]:.6f} {ipos[1]:.6f} {ipos[2]:.6f} 0 0 0"
        )
        ET.SubElement(inert_el, "mass").text = f"{mass:.6f}"
        i_el = ET.SubElement(inert_el, "inertia")
        ET.SubElement(i_el, "ixx").text = f"{float(I_valid[0, 0]):.8f}"
        ET.SubElement(i_el, "ixy").text = f"{float(I_valid[0, 1]):.8f}"
        ET.SubElement(i_el, "ixz").text = f"{float(I_valid[0, 2]):.8f}"
        ET.SubElement(i_el, "iyy").text = f"{float(I_valid[1, 1]):.8f}"
        ET.SubElement(i_el, "iyz").text = f"{float(I_valid[1, 2]):.8f}"
        ET.SubElement(i_el, "izz").text = f"{float(I_valid[2, 2]):.8f}"

        # Author kinematic joints connecting parent -> link.
        if b["parent"] is not None:
            if not b["joints"]:
                j_el = ET.SubElement(
                    model_el, "joint", name=f"{b['parent']}_to_{lname}_fixed", type="fixed"
                )
                ET.SubElement(j_el, "parent").text = b["parent"]
                ET.SubElement(j_el, "child").text = lname
            else:
                for j in b["joints"]:
                    j_el = ET.SubElement(
                        model_el, "joint", name=j["name"], type=j["sdf_type"]
                    )
                    ET.SubElement(j_el, "parent").text = b["parent"]
                    ET.SubElement(j_el, "child").text = lname
                    jp = j["pos"]
                    ET.SubElement(j_el, "pose").text = (
                        f"{jp[0]:.6f} {jp[1]:.6f} {jp[2]:.6f} 0 0 0"
                    )
                    axis_el = ET.SubElement(j_el, "axis")
                    ja = j["axis"]
                    ET.SubElement(axis_el, "xyz").text = (
                        f"{ja[0]:.6f} {ja[1]:.6f} {ja[2]:.6f}"
                    )
                    if j["range"] is not None:
                        lim_el = ET.SubElement(axis_el, "limit")
                        ET.SubElement(lim_el, "lower").text = f"{j['range'][0]:.6f}"
                        ET.SubElement(lim_el, "upper").text = f"{j['range'][1]:.6f}"
                        ET.SubElement(lim_el, "effort").text = "25.0"
                        ET.SubElement(lim_el, "velocity").text = "2.5"
                    dyn_el = ET.SubElement(axis_el, "dynamics")
                    ET.SubElement(dyn_el, "damping").text = f"{j['damping']:.4f}"
                    ET.SubElement(dyn_el, "friction").text = "0.08"

                    exported_joints.append(
                        {
                            "name": j["name"],
                            "type": j["sdf_type"],
                            "parent": b["parent"],
                            "child": lname,
                            "axis": ja,
                            "range": j["range"],
                            "damping": j["damping"],
                        }
                    )

    sdf_path = out_dir / f"{asset_name}.sdf"
    ET.indent(sdf_root, space="  ")
    ET.ElementTree(sdf_root).write(sdf_path, encoding="utf-8", xml_declaration=True)

    # Enable Drake self-collision filtering across links of the articulated model.
    if len(link_names) > 1:
        add_self_collision_filter(sdf_path)

    # Export combined rest-pose visual glTF for support-surface extraction & bounding boxes.
    combined_gltf_path = out_dir / f"{asset_name}_combined.gltf"
    _export_colored_gltf(
        combined_visuals_model,
        combined_gltf_path,
        roughness=roughness_val,
        metallic=metallic_val,
    )

    # Write companion physics & Articraft metadata.
    contact = get_contact_properties(resolved_material)
    (out_dir / "physics_metadata.json").write_text(
        json.dumps(
            {
                "material": resolved_material,
                "mass_kg": round(total_mass, 4),
                "collision_method": "coacd",
                "num_collision_pieces": sum(map(len, decomposed)),
                "is_articulated": len(exported_joints) > 0,
                "contact": {
                    "static_friction": contact.static_friction,
                    "dynamic_friction": contact.dynamic_friction,
                    "restitution": contact.restitution,
                    "torsional_friction": contact.torsional_friction,
                    "rolling_friction": contact.rolling_friction,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "articraft_metadata.json").write_text(
        json.dumps(
            {
                "asset_name": asset_name,
                "source_mjcf": str(mjcf_path),
                "source_run_dir": str(source_run_dir) if source_run_dir else None,
                "bbox_min": [round(float(v), 5) for v in bbox_min],
                "bbox_max": [round(float(v), 5) for v in bbox_max],
                "links": link_names,
                "joints": exported_joints,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    console_logger.info(
        f"Converted Articraft MJCF -> SceneSmith SDF: {sdf_path} "
        f"(links={len(link_names)}, joints={len(exported_joints)}, mass={total_mass:.2f}kg)"
    )
    return ArticraftSdfResult(
        asset_name=asset_name,
        sdf_path=sdf_path,
        combined_gltf_path=combined_gltf_path,
        sdf_dir=out_dir,
        bbox_min=[float(v) for v in bbox_min],
        bbox_max=[float(v) for v in bbox_max],
        joints=exported_joints,
        links=link_names,
        source_run_dir=source_run_dir,
        from_cache=False,
    )


def _has_mjcf_exporter(root: Path) -> bool:
    return any(
        (package / "mjcf.py").is_file() or (package / "mjcf").is_dir()
        for package in (root / "src" / "articraft", root / "articraft")
    )


def _articraft_env() -> dict[str, str]:
    # SceneSmith parallelizes asset requests. Avoid nested joblib workers
    # inside each Articraft process unless the caller explicitly enables them.
    return {"JOBLIB_MULTIPROCESSING": "0", **os.environ}


def _mounted_stage(source: Path, target: Path) -> str | None:
    """Move a single fixed root anchor to SceneSmith's mounting transform."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(source))
    anchors = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        first = joint.GetBody0Rel().GetTargets()
        second = joint.GetBody1Rel().GetTargets()
        if first and second:
            continue
        bodies = first + second
        if not prim.IsA(UsdPhysics.FixedJoint) or len(bodies) != 1:
            raise ValueError(f"Unsupported world joint {prim.GetPath()}")
        anchors.append((prim, bodies[0].name))
    if not anchors:
        return None
    if len(anchors) != 1:
        raise ValueError("A SceneSmith mount can replace only one fixed root anchor")
    prim, body = anchors[0]
    stage.SetEditTarget(stage.GetSessionLayer())
    prim.SetActive(False)
    if not stage.Export(str(target)):
        raise RuntimeError(f"Could not export mounted stage {target}")
    return body


def _export_mjcf(run_dir: Path, py: Path, cfg: ArticraftConfig) -> Path:
    """Run the matching exporter in Articraft's own Python environment."""
    result = run_dir / "result"
    mjcf = result / "mjcf" / "model.xml"
    mounted_body = None
    if mjcf.is_file():
        return mjcf
    root = resolve_articraft_dir(cfg.articraft_dir)
    if _has_mjcf_exporter(root):
        code = (
            "from articraft.mjcf import write_asset; "
            "write_asset(path, base='fixed', frame='object')"
        )
        path = run_dir
    else:
        manifest = json.loads((result / "model.json").read_text())
        path = result / manifest["files"]["usdz"]
        if cfg.mounted:
            mounted_path = result / "mounted.usdc"
            mounted_body = _mounted_stage(path, mounted_path)
            if mounted_body:
                path = mounted_path
                mjcf = result / "mjcf_mounted" / "model.xml"
        code = (
            "from articraft.simulate import write_mjcf; "
            "write_mjcf(path, Path(sys.argv[2]))"
        )
    proc = subprocess.run(
        [
            str(py),
            "-c",
            "import sys; from pathlib import Path; path = Path(sys.argv[1]); " + code,
            str(path),
            str(mjcf.parent),
        ],
        cwd=root,
        env=_articraft_env(),
        capture_output=True,
        text=True,
        timeout=cfg.timeout_s,
    )
    if proc.returncode or not mjcf.is_file():
        raise RuntimeError(
            f"Articraft MJCF export failed for {path}: {proc.stderr[-2000:]}"
        )
    if mounted_body:
        base = ET.parse(mjcf).find("worldbody/body")
        if base is None or base.get("name") != mounted_body:
            raise ValueError(
                f"World anchor on {mounted_body} does not match the exported root"
            )
    return mjcf


def compile_articraft_script(
    script_path: Path,
    asset_name: str,
    output_dir: Path,
    config: ArticraftConfig | None = None,
    material_hint: str | None = None,
) -> ArticraftSdfResult:
    """Compile an Articraft SDK ``main.py`` directly (no LLM call) and convert to SDF."""
    cfg = config or ArticraftConfig()
    py = resolve_articraft_python(cfg.articraft_dir)
    if py is None:
        raise RuntimeError(
            f"Articraft Python venv not found under {resolve_articraft_dir(cfg.articraft_dir)}"
        )

    with tempfile.TemporaryDirectory(prefix="articraft-compile-") as tmp:
        run_dir = Path(tmp) / "run"
        ws_dir = run_dir / "workspace"
        ws_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(script_path, ws_dir / "main.py")

        compile_code = (
            "from pathlib import Path; "
            "from articraft.compiler.worker import compile_run; "
            f"rd = Path({str(run_dir)!r}); "
            "res = compile_run(rd, physics_enabled=True); "
            "print(res)"
        )
        proc = subprocess.run(
            [str(py), "-c", compile_code],
            env=_articraft_env(),
            cwd=str(resolve_articraft_dir(cfg.articraft_dir)),
            capture_output=True,
            text=True,
            timeout=cfg.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Articraft SDK compile failed ({proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if not (run_dir / "result").is_dir():
            raise RuntimeError(
                f"Articraft compilation returned no asset: {proc.stdout[-2000:]}"
            )

        return convert_articraft_mjcf_to_drake_sdf(
            mjcf_path=_export_mjcf(run_dir, py, cfg),
            output_dir=output_dir,
            asset_name=asset_name,
            material_hint=material_hint,
            rotate_front_180=cfg.rotate_front_180,
            physx_max_vertices_per_hull=cfg.physx_max_vertices_per_hull,
        )


def generate_articraft_asset(
    prompt: str,
    asset_name: str,
    desired_dimensions: tuple[float, float, float] | list[float] | None = None,
    output_dir: Path | None = None,
    config: ArticraftConfig | None = None,
    material_hint: str | None = None,
    force_regenerate: bool = False,
) -> ArticraftSdfResult:
    """Generate an articulated 3D asset via Articraft CLI, cache it, and convert to SDF."""
    cfg = config or ArticraftConfig()
    slug = _sanitize_slug(asset_name)
    cache_root = Path(cfg.cache_dir)
    if not cache_root.is_absolute():
        cache_root = REPO_ROOT / cache_root

    dim_key = (
        tuple(round(float(x), 3) for x in desired_dimensions)
        if desired_dimensions is not None
        else None
    )
    key_str = json.dumps(
        {
            "prompt": prompt.strip(),
            "dims": dim_key,
            "provider": cfg.provider,
            "model": cfg.model,
        },
        sort_keys=True,
    )
    cache_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:10]
    cached_sdf_dir = cache_root / f"{slug}_{cache_hash}"
    # Unanchored assets can also be mounted. Never use a package whose
    # world constraint was transferred to SceneSmith as a free object.
    if cfg.mounted and not (cached_sdf_dir / "articraft_metadata.json").is_file():
        cached_sdf_dir = cache_root / f"{slug}_{cache_hash}_mounted"
    cached_meta = cached_sdf_dir / "articraft_metadata.json"

    if not force_regenerate and cached_meta.exists():
        meta = json.loads(cached_meta.read_text(encoding="utf-8"))
        sdf_file = cached_sdf_dir / f"{slug}.sdf"
        combined_file = cached_sdf_dir / f"{slug}_combined.gltf"
        if combined_file.is_file() and has_movable_joint(sdf_file):
            dest_dir = Path(output_dir).resolve() if output_dir else cached_sdf_dir
            if dest_dir != cached_sdf_dir:
                shutil.copytree(cached_sdf_dir, dest_dir, dirs_exist_ok=True)
            prepare_collisions(
                dest_dir / sdf_file.name, max_vertices=cfg.physx_max_vertices_per_hull
            )
            console_logger.info(f"Articraft cache HIT for '{slug}': {cached_sdf_dir}")
            return ArticraftSdfResult(
                asset_name=slug,
                sdf_path=dest_dir / f"{slug}.sdf",
                combined_gltf_path=dest_dir / f"{slug}_combined.gltf",
                sdf_dir=dest_dir,
                bbox_min=meta["bbox_min"],
                bbox_max=meta["bbox_max"],
                joints=meta.get("joints", []),
                links=meta.get("links", []),
                source_run_dir=(
                    Path(meta["source_run_dir"]) if meta.get("source_run_dir") else None
                ),
                from_cache=True,
            )

    py = resolve_articraft_python(cfg.articraft_dir)
    if py is None:
        raise RuntimeError(
            f"Articraft Python venv not found under {resolve_articraft_dir(cfg.articraft_dir)}"
        )

    articraft_root = resolve_articraft_dir(cfg.articraft_dir)
    native_mjcf = _has_mjcf_exporter(articraft_root)
    runs_parent = cache_root / "_runs"
    runs_parent.mkdir(parents=True, exist_ok=True)
    # Isolate requests so concurrent CLI runs cannot pick up each other's output.
    runs_root = Path(tempfile.mkdtemp(prefix=f"{slug}_", dir=runs_parent))
    if cfg.provider == "codex":
        if native_mjcf or cfg.use_textures:
            raise ValueError("Codex requires the Articraft USDZ agent without textures")
        if not cfg.model:
            raise ValueError("Set the Articraft Codex model to the scene model")
        cmd = [
            str(py),
            "-m",
            "scenesmith.agent_utils.articraft_codex",
            "--timeout",
            str(cfg.timeout_s),
        ]
    else:
        cmd = [str(py), "-m", "articraft.app", "generate", "--no-tui", "--physics"]
        if native_mjcf:
            cmd.append("--mjcf")
        if cfg.provider:
            cmd.extend(["--provider", cfg.provider])
        if cfg.use_textures:
            cmd.append("--textures")
    cmd.extend(["--effort", cfg.effort, "--output-dir", str(runs_root)])
    if cfg.model:
        cmd.extend(["--model", cfg.model])

    if dim_key is not None and not native_mjcf:
        prompt += (
            f"\nTarget dimensions along X, Y, Z in meters: {dim_key}. "
            "Use Z up and front facing -Y."
        )
        prompt += (
            " Model the base as the root body without any joint to WORLD. "
            "SceneSmith controls the root pose and whether it is mounted."
        )
    elif desired_dimensions is not None and len(desired_dimensions) == 3:
        pc_path = runs_root / f"{slug}_{cache_hash}_box.npy"
        write_box_pointcloud(
            (
                float(desired_dimensions[0]),
                float(desired_dimensions[1]),
                float(desired_dimensions[2]),
            ),
            pc_path,
        )
        cmd.extend(
            [
                "--pointcloud",
                str(pc_path),
                "--front",
                "0,-1,0",
                "--back-seen",
                "--tolerance",
                "0.08",
            ]
        )

    cmd.extend(["--", prompt])
    console_logger.info(
        f"Running Articraft generation for '{slug}' "
        f"(provider={cfg.provider}, model={cfg.model}, dims={dim_key})..."
    )

    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT if cfg.provider == "codex" else articraft_root,
        env=_articraft_env(),
        capture_output=True,
        text=True,
        timeout=cfg.timeout_s,
        check=False,
    )
    combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Articraft generation failed for '{slug}' (exit {proc.returncode}):\n"
            f"{combined_out[-2500:]}"
        )

    # Articraft versions differ in whether they print the run path.
    run_dir: Path | None = None
    m = re.search(r"^run:[ \t]*(.+)$", combined_out, re.MULTILINE)
    if m:
        cand = Path(m.group(1).strip())
        if not cand.is_absolute():
            cand = (articraft_root / cand).resolve()
        if cand.is_relative_to(runs_root) and (cand / "result").is_dir():
            run_dir = cand
    if run_dir is None:
        results = list(runs_root.glob("*/result"))
        if len(results) == 1:
            run_dir = results[0].parent
        elif (runs_root / "result").is_dir():
            run_dir = runs_root
    if run_dir is None:
        raise RuntimeError(
            f"Articraft succeeded for '{slug}' but could not locate run directory:\n"
            f"{combined_out[-1000:]}"
        )

    result = convert_articraft_mjcf_to_drake_sdf(
        mjcf_path=_export_mjcf(run_dir, py, cfg),
        output_dir=cached_sdf_dir,
        asset_name=slug,
        material_hint=material_hint,
        rotate_front_180=cfg.rotate_front_180,
        physx_max_vertices_per_hull=cfg.physx_max_vertices_per_hull,
        source_run_dir=run_dir,
    )

    if not has_movable_joint(result.sdf_path):
        raise ValueError(f"Articraft returned no movable joints for '{slug}'")

    if output_dir is not None and Path(output_dir).resolve() != cached_sdf_dir:
        dest_dir = Path(output_dir).resolve()
        shutil.copytree(cached_sdf_dir, dest_dir, dirs_exist_ok=True)
        result = ArticraftSdfResult(
            asset_name=slug,
            sdf_path=dest_dir / f"{slug}.sdf",
            combined_gltf_path=dest_dir / f"{slug}_combined.gltf",
            sdf_dir=dest_dir,
            bbox_min=result.bbox_min,
            bbox_max=result.bbox_max,
            joints=result.joints,
            links=result.links,
            source_run_dir=run_dir,
            from_cache=False,
        )
    return result


def mutate_sdf_latent_parameters(
    source_sdf_path: Path,
    dest_sdf_dir: Path,
    *,
    mass_kg: float | None = None,
    mass_scale: float | None = None,
    com_offset_xyz: tuple[float, float, float] | None = None,
    friction_mu: float | None = None,
    friction_mu2: float | None = None,
    joint_overrides: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Clone an SDF directory with mutated latent physics/joint params & identical visuals.

    ``joint_overrides`` maps a joint name (or ``"*"`` wildcard) to a dict with
    optional keys: ``type`` (``"revolute"|"prismatic"|"fixed"``), ``axis``,
    ``lower``, ``upper``, ``damping``, ``friction``, ``pose``.
    """
    src_sdf = Path(source_sdf_path).resolve()
    src_dir = src_sdf.parent
    dst_dir = Path(dest_sdf_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy all companion mesh/texture/metadata files without touching visual meshes.
    for item in src_dir.iterdir():
        dst_item = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst_item)

    dst_sdf = dst_dir / src_sdf.name
    content = dst_sdf.read_text(encoding="utf-8")
    has_drake_ns = "drake:" in content and "xmlns:drake" not in content
    if has_drake_ns:
        content = content.replace(
            '<sdf version="1.7">',
            '<sdf version="1.7" xmlns:drake="http://drake.mit.edu">',
            1,
        )
    root = ET.fromstring(content)

    # Compute current total mass if mass_kg override requested.
    links = root.findall(".//link")
    if mass_kg is not None and mass_kg > 0:
        cur_total = 0.0
        for link in links:
            m_el = link.find("./inertial/mass")
            if m_el is not None and m_el.text:
                cur_total += float(m_el.text.strip())
        if cur_total > 1e-9:
            mass_scale = float(mass_kg) / cur_total

    if mass_scale is not None and mass_scale > 0:
        for link in links:
            inert = link.find("inertial")
            if inert is None:
                continue
            m_el = inert.find("mass")
            if m_el is not None and m_el.text:
                new_m = max(0.01, float(m_el.text.strip()) * mass_scale)
                m_el.text = f"{new_m:.6f}"
            i_el = inert.find("inertia")
            if i_el is not None:
                for tag in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                    t_el = i_el.find(tag)
                    if t_el is not None and t_el.text:
                        val = float(t_el.text.strip()) * mass_scale
                        if tag in ("ixx", "iyy", "izz"):
                            val = max(val, 1e-5)
                        t_el.text = f"{val:.8f}"

    if com_offset_xyz is not None:
        ox, oy, oz = (float(com_offset_xyz[0]), float(com_offset_xyz[1]), float(com_offset_xyz[2]))
        for link in links:
            inert = link.find("inertial")
            if inert is None:
                continue
            p_el = inert.find("pose")
            if p_el is None:
                p_el = ET.SubElement(inert, "pose")
                p_el.text = f"{ox:.6f} {oy:.6f} {oz:.6f} 0 0 0"
            else:
                vals = [float(x) for x in (p_el.text or "0 0 0 0 0 0").strip().split()]
                while len(vals) < 6:
                    vals.append(0.0)
                p_el.text = (
                    f"{vals[0] + ox:.6f} {vals[1] + oy:.6f} {vals[2] + oz:.6f} "
                    f"{vals[3]:.6f} {vals[4]:.6f} {vals[5]:.6f}"
                )

    if friction_mu is not None:
        mu1 = float(friction_mu)
        mu2 = float(friction_mu2) if friction_mu2 is not None else mu1
        for col in root.findall(".//collision"):
            surf = col.find("surface")
            if surf is None:
                surf = ET.SubElement(col, "surface")
            fric = surf.find("friction")
            if fric is None:
                fric = ET.SubElement(surf, "friction")
            ode = fric.find("ode")
            if ode is None:
                ode = ET.SubElement(fric, "ode")
            for tag, val in (("mu", mu1), ("mu2", mu2)):
                el = ode.find(tag)
                if el is None:
                    el = ET.SubElement(ode, tag)
                el.text = f"{val:.4f}"

    if joint_overrides:
        for joint in root.findall(".//joint"):
            jname = joint.get("name", "")
            ov = joint_overrides.get(jname) or joint_overrides.get("*")
            if not ov:
                continue
            if "type" in ov:
                joint.set("type", str(ov["type"]))
            if "pose" in ov:
                p_el = joint.find("pose")
                if p_el is None:
                    p_el = ET.SubElement(joint, "pose")
                pv = ov["pose"]
                p_el.text = " ".join(f"{float(v):.6f}" for v in pv)
            axis_el = joint.find("axis")
            if axis_el is None and joint.get("type") != "fixed":
                axis_el = ET.SubElement(joint, "axis")
            if axis_el is not None:
                if "axis" in ov:
                    xyz_el = axis_el.find("xyz")
                    if xyz_el is None:
                        xyz_el = ET.SubElement(axis_el, "xyz")
                    av = ov["axis"]
                    xyz_el.text = f"{float(av[0]):.6f} {float(av[1]):.6f} {float(av[2]):.6f}"
                    if ov.get("expressed_in"):
                        xyz_el.set("expressed_in", str(ov["expressed_in"]))
                if "lower" in ov or "upper" in ov:
                    lim_el = axis_el.find("limit")
                    if lim_el is None:
                        lim_el = ET.SubElement(axis_el, "limit")
                    if "lower" in ov:
                        lo_el = lim_el.find("lower")
                        if lo_el is None:
                            lo_el = ET.SubElement(lim_el, "lower")
                        lo_el.text = f"{float(ov['lower']):.6f}"
                    if "upper" in ov:
                        hi_el = lim_el.find("upper")
                        if hi_el is None:
                            hi_el = ET.SubElement(lim_el, "upper")
                        hi_el.text = f"{float(ov['upper']):.6f}"
                if "damping" in ov or "friction" in ov:
                    dyn_el = axis_el.find("dynamics")
                    if dyn_el is None:
                        dyn_el = ET.SubElement(axis_el, "dynamics")
                    if "damping" in ov:
                        d_el = dyn_el.find("damping")
                        if d_el is None:
                            d_el = ET.SubElement(dyn_el, "damping")
                        d_el.text = f"{float(ov['damping']):.4f}"
                    if "friction" in ov:
                        f_el = dyn_el.find("friction")
                        if f_el is None:
                            f_el = ET.SubElement(dyn_el, "friction")
                        f_el.text = f"{float(ov['friction']):.4f}"

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(dst_sdf, encoding="utf-8", xml_declaration=True)

    # Keep companion physics_metadata.json in sync.
    meta_path = dst_dir / "physics_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if mass_kg is not None:
            meta["mass_kg"] = round(float(mass_kg), 4)
        elif mass_scale is not None and meta.get("mass_kg") is not None:
            meta["mass_kg"] = round(float(meta["mass_kg"]) * mass_scale, 4)
        if friction_mu is not None:
            meta.setdefault("contact", {})
            meta["contact"]["static_friction"] = round(float(friction_mu), 4)
            meta["contact"]["dynamic_friction"] = round(
                float(friction_mu2 if friction_mu2 is not None else friction_mu), 4
            )
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return dst_sdf
