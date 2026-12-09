"""Structural & PhysX-schema validator for Isaac Lab / Isaac Sim USD scenes.

Performs comprehensive static verification without requiring Isaac Sim locally:
- Stage metadata: ``upAxis == "Z"``, ``metersPerUnit == 1.0``, valid ``PhysicsScene``.
- Zero nested ``UsdPhysics.RigidBodyAPI`` prims.
- Zero invalid joint body targets (non-RigidBody) or ancestor-descendant joints.
- Valid positive mass & triangle-inequality-valid inertia on every dynamic body.
- PhysX-compatible collision approximation & vertex count limits (<= 64 recommended,
  <= 255 hard PhysX convex hull limit) on active dynamic collision meshes.
- Physics material binding coverage on colliders.
- Zero missing external texture/asset paths referenced in USD layers.
"""

from __future__ import annotations

import json
import logging

from pathlib import Path
from typing import Any

import numpy as np

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

console_logger = logging.getLogger(__name__)


def _is_active(prim: Usd.Prim) -> bool:
    cur = prim
    while cur and cur.IsValid():
        if not cur.IsActive():
            return False
        cur = cur.GetParent()
    return True


def find_usd_stage_path(usd_dir: Path) -> Path:
    if usd_dir.is_file():
        return usd_dir
    scene_files = sorted(usd_dir.glob("scene_*.usda"))
    if scene_files:
        return scene_files[0]
    generic = sorted(
        p
        for p in usd_dir.glob("*.usda")
        if p.parent == usd_dir and p.name != "scene_for_usd.xml"
    )
    if generic:
        return generic[0]
    physics_path = usd_dir / "Payload" / "Physics.usda"
    if physics_path.exists():
        return physics_path
    raise FileNotFoundError(f"No USD stage found in {usd_dir}")


def _has_rigid_body_ancestor(prim: Usd.Prim, rigid_set: set[Sdf.Path]) -> bool:
    cur = prim.GetPath()
    while cur and cur != cur.GetParentPath():
        if cur in rigid_set:
            return True
        cur = cur.GetParentPath()
    return False


def validate_usd_for_isaac_lab(
    usd_dir: Path,
    output_report_path: Path | None = None,
    max_physx_hull_vertices: int = 255,
) -> dict[str, Any]:
    """Validate an exported USD scene directory for Isaac Lab / PhysX readiness."""
    stage_path = find_usd_stage_path(usd_dir)
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise RuntimeError(f"Could not open USD stage: {stage_path}")

    errors: list[str] = []
    warnings_list: list[str] = []

    # 1. Stage metadata checks.
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if up_axis != "Z":
        errors.append(f"Expected upAxis='Z', got '{up_axis}'")
    if not np.isclose(meters_per_unit, 1.0, atol=1e-4):
        errors.append(f"Expected metersPerUnit=1.0, got {meters_per_unit}")

    # 2. PhysicsScene check.
    physics_scenes = [
        p.GetPath() for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)
    ]
    if not physics_scenes:
        errors.append("Missing UsdPhysics.Scene prim")

    # 3. Rigid body hierarchy & mass/inertia checks.
    rigid_paths = [
        p.GetPath()
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and _is_active(p)
    ]
    rigid_set = set(rigid_paths)
    nested_rigid_bodies: list[str] = []
    invalid_mass_bodies: list[str] = []

    for rpath in rigid_paths:
        anc = rpath.GetParentPath()
        while anc and anc != anc.GetParentPath():
            if anc in rigid_set:
                nested_rigid_bodies.append(str(rpath))
                break
            anc = anc.GetParentPath()

        prim = stage.GetPrimAtPath(rpath)
        if prim.HasAPI(UsdPhysics.MassAPI):
            m_attr = prim.GetAttribute("physics:mass")
            m_val = float(m_attr.Get()) if (m_attr and m_attr.HasValue()) else 0.0
            if not np.isfinite(m_val) or m_val <= 0.0:
                invalid_mass_bodies.append(f"{rpath} (mass={m_val})")
            i_attr = prim.GetAttribute("physics:diagonalInertia")
            if i_attr and i_attr.HasValue():
                diag = np.sort(np.array(list(i_attr.Get()), dtype=float))
                if (
                    not np.isfinite(diag).all()
                    or np.any(diag <= 0.0)
                    or diag[0] + diag[1] + 1e-7 < diag[2]
                ):
                    invalid_mass_bodies.append(
                        f"{rpath} (invalid diagonalInertia={diag.tolist()})"
                    )

    if nested_rigid_bodies:
        errors.append(
            f"{len(nested_rigid_bodies)} nested RigidBodyAPI prim(s): "
            f"{nested_rigid_bodies[:5]}"
        )
    if invalid_mass_bodies:
        errors.append(
            f"{len(invalid_mass_bodies)} body/bodies with invalid mass/inertia: "
            f"{invalid_mass_bodies[:5]}"
        )

    # 4. Joint integrity checks.
    joints_total = 0
    invalid_joint_targets: list[str] = []
    ancestor_descendant_joints: list[str] = []
    articulation_roots = 0

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots += 1
        if not prim.IsA(UsdPhysics.Joint) or not _is_active(prim):
            continue
        joints_total += 1
        joint = UsdPhysics.Joint(prim)
        body_targets: list[Sdf.Path] = []
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            if not rel:
                continue
            tlist = rel.GetTargets()
            if tlist:
                body_targets.append(tlist[0])

        for target in body_targets:
            tprim = stage.GetPrimAtPath(target)
            if (
                not tprim
                or not tprim.IsValid()
                or not tprim.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                invalid_joint_targets.append(f"{prim.GetPath()} -> {target}")

        if len(body_targets) == 2:
            pa, pb = str(body_targets[0]), str(body_targets[1])
            if pa.startswith(pb + "/") or pb.startswith(pa + "/"):
                ancestor_descendant_joints.append(str(prim.GetPath()))

    if invalid_joint_targets:
        errors.append(
            f"{len(invalid_joint_targets)} joint(s) target non-RigidBody prims: "
            f"{invalid_joint_targets[:5]}"
        )
    if ancestor_descendant_joints:
        errors.append(
            f"{len(ancestor_descendant_joints)} ancestor-descendant joint(s): "
            f"{ancestor_descendant_joints[:5]}"
        )

    # 5. Collider checks (approximation, vertex cap, physics material binding).
    active_colliders = 0
    colliders_with_phys_mat = 0
    oversized_dynamic_hulls: list[str] = []
    bad_dynamic_approx: list[str] = []

    for prim in stage.Traverse():
        if not _is_active(prim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        active_colliders += 1

        binding = UsdShade.MaterialBindingAPI(prim)
        bound_mat, _ = binding.ComputeBoundMaterial("physics")
        if bound_mat and bound_mat.GetPrim().IsValid():
            colliders_with_phys_mat += 1

        is_dyn = _has_rigid_body_ancestor(prim, rigid_set)
        if prim.GetTypeName() == "Mesh" and is_dyn:
            mesh_col = UsdPhysics.MeshCollisionAPI(prim)
            approx = (
                str(mesh_col.GetApproximationAttr().Get())
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                and mesh_col.GetApproximationAttr().HasValue()
                else "none"
            )
            if approx == "none":
                bad_dynamic_approx.append(str(prim.GetPath()))
            pts_attr = UsdGeom.Mesh(prim).GetPointsAttr()
            if pts_attr and pts_attr.HasValue():
                nverts = len(pts_attr.Get())
                if nverts > max_physx_hull_vertices:
                    oversized_dynamic_hulls.append(f"{prim.GetPath()} ({nverts} verts)")
                elif nverts > 64:
                    warnings_list.append(
                        f"Dynamic hull {prim.GetPath()} has {nverts} verts (>64 recommended)"
                    )

    if bad_dynamic_approx:
        errors.append(
            f"{len(bad_dynamic_approx)} dynamic mesh collider(s) use 'none' (triangle mesh) "
            f"approximation (unsupported in PhysX): {bad_dynamic_approx[:5]}"
        )
    if oversized_dynamic_hulls:
        errors.append(
            f"{len(oversized_dynamic_hulls)} dynamic mesh collider(s) exceed "
            f"{max_physx_hull_vertices} vertices: {oversized_dynamic_hulls[:5]}"
        )
    if active_colliders == 0:
        errors.append("USD stage contains zero active CollisionAPI prims")

    # 6. Verify external asset/texture references resolve on disk.
    missing_assets: list[str] = []
    for layer in stage.GetUsedLayers():
        layer_dir = Path(layer.realPath).parent if layer.realPath else usd_dir
        for asset_ref in layer.GetExternalReferences():
            resolved = (layer_dir / asset_ref).resolve()
            if not resolved.exists():
                missing_assets.append(f"{layer.identifier} -> {asset_ref}")
    # Also inspect UsdUVTexture file inputs across Materials layers.
    for prim in stage.TraverseAll():
        if prim.GetTypeName() == "Shader":
            sh = UsdShade.Shader(prim)
            if sh.GetIdAttr().Get() == "UsdUVTexture":
                f_in = sh.GetInput("file")
                if f_in and f_in.GetAttr().HasValue():
                    asset_val = f_in.Get()
                    raw_path = getattr(asset_val, "path", "")
                    resolved_path = getattr(asset_val, "resolvedPath", "")
                    if raw_path:
                        check = (
                            Path(resolved_path)
                            if resolved_path
                            else (stage_path.parent / raw_path)
                        )
                        if not check.exists():
                            # Try relative to Payload/ dir where MaterialsLibrary lives.
                            alt = (usd_dir / "Payload" / raw_path).resolve()
                            if not alt.exists():
                                missing_assets.append(f"{prim.GetPath()} -> {raw_path}")

    if missing_assets:
        errors.append(
            f"{len(missing_assets)} missing external USD asset/texture reference(s): "
            f"{missing_assets[:5]}"
        )

    passed = len(errors) == 0
    report = {
        "passed": passed,
        "usd_stage": str(stage_path),
        "up_axis": up_axis,
        "meters_per_unit": meters_per_unit,
        "physics_scene_count": len(physics_scenes),
        "rigid_body_count": len(rigid_paths),
        "articulation_root_count": articulation_roots,
        "joint_count": joints_total,
        "active_collider_count": active_colliders,
        "colliders_with_physics_material": colliders_with_phys_mat,
        "nested_rigid_bodies": len(nested_rigid_bodies),
        "invalid_joint_targets": len(invalid_joint_targets),
        "ancestor_descendant_joints": len(ancestor_descendant_joints),
        "missing_asset_references": len(missing_assets),
        "warnings": warnings_list[:20],
        "errors": errors,
    }

    report_path = output_report_path or (usd_dir / "usd_validation_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
