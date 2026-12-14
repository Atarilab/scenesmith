"""Upgrade legacy and retrieved SDF assets from their original link geometry."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import xml.etree.ElementTree as ET

from pathlib import Path

import numpy as np
import trimesh

from scenesmith.agent_utils.convex_decomposition import decompose_parts

logger = logging.getLogger(__name__)

_Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def load_parts(path: Path) -> list[trimesh.Trimesh]:
    """Keep authored shape boundaries, including repeated glTF node instances."""
    scene = trimesh.load_scene(path)
    parts = []
    for mesh in scene.dump():
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            if path.suffix.lower() in (".gltf", ".glb"):
                mesh.apply_transform(_Y_UP_TO_Z_UP)
            parts.append(mesh)
    if not parts:
        raise ValueError(f"No triangle geometry found in {path}")
    return parts


def _resolve_mesh(uri: str, parent: Path) -> Path:
    if uri.startswith("package://"):
        package, _, relative = uri.removeprefix("package://").partition("/")
        for base in (parent, *parent.parents):
            for candidate in (base / relative, base / package / relative):
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(uri)
    return parent / uri.removeprefix("file://")


def _geometry_sources(link: ET.Element) -> list[ET.Element]:
    """Recover original surfaces instead of decomposing a set of old proxy hulls."""
    collisions = link.findall("collision")
    meshes = [el for el in collisions if el.find("geometry/mesh") is not None]
    if len(meshes) != len(collisions):
        # Keep analytic colliders (e.g. architecture) and their authored layout.
        return meshes
    visuals = [v for v in link.findall("visual") if v.find("geometry/mesh") is not None]
    return visuals or meshes


def prepare_collisions(
    sdf_path: Path,
    *,
    model: ET.Element | None = None,
    export_dir: Path | None = None,
    max_vertices: int = 64,
) -> None:
    """Materialize CoACD colliders on a SceneSmith-owned copy or an export tree.

    With an export directory, only the caller's in-memory tree is edited. This
    permits read-only inputs, including legacy scenes, DMD files and standalone SDFs.
    """
    if (model is None) != (export_dir is None):
        raise ValueError("An export requires both model and export_dir")
    meta_path = sdf_path.parent / "physics_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if model is None:
        tree = ET.parse(sdf_path)
        model = tree.find(".//model")
    if model is None:
        raise ValueError(f"No model in {sdf_path}")
    existing = model.findall(".//collision/geometry/mesh/uri")
    if (
        meta.get("collision_method") == "coacd"
        and meta.get("num_collision_pieces") == len(existing)
        and existing
        and all(_resolve_mesh(el.text, sdf_path.parent).is_file() for el in existing)
    ):
        return

    sources = []
    meshes = []
    for link in model.findall(".//link"):
        old = [
            c for c in link.findall("collision") if c.find("geometry/mesh") is not None
        ]
        for src in _geometry_sources(link):
            uri = src.findtext("geometry/mesh/uri")
            if not uri:
                raise ValueError(f"Missing mesh URI in {sdf_path}")
            parts = load_parts(_resolve_mesh(uri, sdf_path.parent))
            # Retain collision-specific contact properties. Geometry pose/scale
            # must follow the actual source, including per-visual transforms.
            template = src if src.tag == "collision" else (old[0] if old else None)
            sources.append((link, src, template, len(parts)))
            meshes.extend(parts)
        for col in old:
            link.remove(col)
    if not meshes:
        return
    outputs = iter(
        decompose_parts(
            meshes,
            max_vertices=max_vertices,
            multipart=any(n > 1 for _, _, _, n in sources),
        )
    )
    destination = (export_dir or sdf_path.parent).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    for link, src, template, count in sources:
        for _ in range(count):
            for piece in next(outputs):
                encoded = piece.export(file_type="obj", digits=14).encode()
                digest = hashlib.sha256(encoded).hexdigest()[:20]
                path = destination / f"coacd_{digest}.obj"
                if not path.exists():
                    path.write_bytes(encoded)
                collision = ET.SubElement(link, "collision", name=f"coacd_{total}")
                pose = src.find("pose")
                if pose is not None:
                    collision.append(copy.deepcopy(pose))
                geom = ET.SubElement(collision, "geometry")
                mesh = ET.SubElement(geom, "mesh")
                ET.SubElement(mesh, "uri").text = str(path) if export_dir else path.name
                scale = src.find("geometry/mesh/scale")
                if scale is not None:
                    mesh.append(copy.deepcopy(scale))
                ET.SubElement(mesh, "{drake.mit.edu}declare_convex")
                if template is not None:
                    for child in template:
                        if child.tag not in ("pose", "geometry"):
                            collision.append(copy.deepcopy(child))
                total += 1
    logger.info("CoACD prepared %d convex pieces for %s", total, sdf_path)
    if export_dir is None:
        # Drake recognizes its SDF extensions by prefix (not ElementTree's ns0).
        ET.register_namespace("drake", "drake.mit.edu")
        ET.indent(tree, space="  ")
        tree.write(sdf_path, encoding="utf-8", xml_declaration=True)
        meta.update(collision_method="coacd", num_collision_pieces=total)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
