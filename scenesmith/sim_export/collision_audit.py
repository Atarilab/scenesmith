"""Verify the actual on-disk collision meshes used by a SceneSmith MJCF."""

import json
import xml.etree.ElementTree as ET

from collections import Counter
from pathlib import Path

import trimesh

from scenesmith.sim_export.geom_groups import COACD, PRIMITIVE


def audit_collisions(scene_xml: Path) -> dict:
    """Check mesh hulls and count analytic colliders, including legacy group 3."""
    tree = ET.parse(scene_xml)
    compiler = tree.find("compiler")
    mesh_dir = scene_xml.parent / (
        compiler.get("meshdir", "") if compiler is not None else ""
    )
    files = {m.get("name"): m.get("file") for m in tree.findall("asset/mesh")}
    verified = set()
    primitives = Counter()
    hulls = Counter()
    max_vertices = 0
    for body in tree.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("group") not in (str(COACD), str(PRIMITIVE)):
                continue
            mesh_name = geom.get("mesh")
            if not mesh_name:
                primitives[geom.get("type", "sphere")] += 1
                continue
            hulls[body.get("name")] += 1
            path = mesh_dir / files[mesh_name]
            if path in verified:
                continue
            mesh = trimesh.load(path, force="mesh")
            if not mesh.is_volume or not mesh.is_convex:
                raise ValueError(f"Expected a closed convex collision mesh at {path}")
            verified.add(path)
            max_vertices = max(max_vertices, len(mesh.vertices))

    report = {
        "method": "coacd" if verified else None,
        "distinct_convex_meshes": len(verified),
        "mesh_instances": sum(hulls.values()),
        "max_vertices_per_mesh": max_vertices,
        "primitives": dict(primitives),
        "mesh_instances_per_link": dict(hulls),
    }
    scene_xml.with_name("collision_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report
