"""Repair and enrich OpenUSD scenes for NVIDIA Isaac Sim & Isaac Lab (PhysX).

Extends the original ``fix_usd_isaac_sim.py`` physics repair logic with:
1. Stage metadata enforcement (``upAxis=Z``, ``metersPerUnit=1.0``) and
   ``/World/PhysicsScene`` (``UsdPhysics.Scene`` + ``PhysxSceneAPI`` TGS/CCD).
2. Full per-material ``UsdPhysics.MaterialAPI`` + ``PhysxMaterialAPI``
   (static friction, dynamic friction, restitution) authored from
   ``mujoco_body_map.json`` / ``materials.yaml`` and bound to collision prims.
3. ``PhysxCollisionAPI`` (``contactOffset``, ``restOffset``),
   ``PhysxRigidBodyAPI`` (damping, sleep threshold, solver iterations), and
   ``PhysxArticulationAPI`` (32 position iterations, self-collision disabled).
4. Guaranteed valid positive-definite ``MassAPI`` (triangle-inequality checked)
   on dynamic/articulated bodies and verified PhysX-compatible collision
   approximations (``convexHull`` on dynamic CoACD pieces, static colliders on
   walls/floors/welded furniture).
5. Semantic custom attributes (``scenesmith:objectId``, ``scenesmith:objectType``,
   ``scenesmith:mobility``, ``scenesmith:material``, ``scenesmith:roomId``) for
   clean Isaac Lab asset querying.

Uses pure OpenUSD (``pxr.Usd``, ``pxr.UsdPhysics``, ``pxr.UsdShade``, ``pxr.Sdf``)
so it runs without requiring NVIDIA Omniverse locally, while authoring exact
PhysX schema tokens recognized natively by Isaac Sim / Isaac Lab.
"""

from __future__ import annotations

import json
import logging

from pathlib import Path
from typing import Any

import numpy as np

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scenesmith.agent_utils.materials import get_contact_properties

console_logger = logging.getLogger(__name__)


def _apply_schema_token(prim: Usd.Prim, schema_name: str) -> None:
    """Safely add a PhysX applied API schema token idempotently without PhysxSchema."""
    if not prim or not prim.IsValid():
        return
    list_op = prim.GetMetadata("apiSchemas")
    existing: set[str] = set(prim.GetAppliedSchemas())
    if list_op is not None:
        for attr_name in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
            existing.update(getattr(list_op, attr_name, []) or [])
    if schema_name not in existing:
        prim.AddAppliedSchema(schema_name)


def _set_attr(
    prim: Usd.Prim,
    name: str,
    value_type: Sdf.ValueTypeName,
    value: Any,
) -> None:
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, value_type)
    attr.Set(value)


def remove_rigid_body_api(prim: Usd.Prim) -> bool:
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        return True
    return False


def remove_mass_api(prim: Usd.Prim) -> None:
    if not prim.HasAPI(UsdPhysics.MassAPI):
        return
    prim.RemoveAPI(UsdPhysics.MassAPI)
    for prop_name in [
        "physics:mass",
        "physics:centerOfMass",
        "physics:diagonalInertia",
        "physics:principalAxes",
    ]:
        prop = prim.GetProperty(prop_name)
        if prop:
            prim.RemoveProperty(prop_name)


def copy_mass_to_prim(source: Usd.Prim, target: Usd.Prim) -> None:
    if not source.HasAPI(UsdPhysics.MassAPI):
        return
    UsdPhysics.MassAPI.Apply(target)
    for prop_name in [
        "physics:mass",
        "physics:centerOfMass",
        "physics:diagonalInertia",
        "physics:principalAxes",
    ]:
        src_attr = source.GetAttribute(prop_name)
        if src_attr and src_attr.HasValue():
            tgt_attr = target.GetAttribute(prop_name)
            if not tgt_attr:
                tgt_attr = target.CreateAttribute(prop_name, src_attr.GetTypeName())
            tgt_attr.Set(src_attr.Get())


def _sanitize_prim_mass_and_inertia(prim: Usd.Prim) -> None:
    """Guarantee positive mass and triangle-inequality-valid diagonal inertia."""
    if not prim.HasAPI(UsdPhysics.MassAPI):
        return
    mass_attr = prim.GetAttribute("physics:mass")
    mass_val = float(mass_attr.Get()) if (mass_attr and mass_attr.HasValue()) else 1.0
    if not np.isfinite(mass_val) or mass_val <= 0.0:
        mass_val = 0.1
        _set_attr(prim, "physics:mass", Sdf.ValueTypeNames.Float, mass_val)

    inertia_attr = prim.GetAttribute("physics:diagonalInertia")
    if inertia_attr and inertia_attr.HasValue():
        diag = np.array(list(inertia_attr.Get()), dtype=float)
        if not np.isfinite(diag).all() or np.any(diag <= 1e-6):
            diag = np.maximum(np.where(np.isfinite(diag), diag, 1e-4), 1e-5)
        order = np.argsort(diag)
        s = diag[order].copy()
        if s[0] + s[1] < s[2]:
            deficit = (s[2] + 1e-6) - (s[0] + s[1])
            s[0] += deficit * 0.5
            s[1] += deficit * 0.5
            diag[order] = s
        inertia_attr.Set(Gf.Vec3f(float(diag[0]), float(diag[1]), float(diag[2])))


def find_fixed_joints_with_body0(
    root_prim: Usd.Prim, body0_path: Sdf.Path
) -> list[Sdf.Path]:
    joint_paths = []
    for descendant in Usd.PrimRange(root_prim):
        if descendant.GetTypeName() == "PhysicsFixedJoint":
            body0_rel = descendant.GetRelationship("physics:body0")
            if body0_rel:
                targets = body0_rel.GetTargets()
                if targets and targets[0] == body0_path:
                    joint_paths.append(descendant.GetPath())
    return joint_paths


def delete_prims(stage: Usd.Stage, paths: list[Sdf.Path]) -> int:
    count = 0
    for path in paths:
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
            count += 1
    return count


def _reparent_rigid_body_children(
    stage: Usd.Stage,
    source_parent_prim: Usd.Prim,
    new_parent_prim: Usd.Prim,
    all_layers: list[Sdf.Layer],
) -> int:
    new_parent_path = new_parent_prim.GetPath()
    prims_to_move = [
        child.GetPath()
        for child in source_parent_prim.GetChildren()
        if child.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if not prims_to_move:
        return 0

    path_mapping = {
        str(old_path): str(new_parent_path.AppendChild(old_path.name))
        for old_path in prims_to_move
    }

    for layer in all_layers:
        edit = Sdf.BatchNamespaceEdit()
        has_edits = False
        for old_path in prims_to_move:
            if layer.GetPrimAtPath(old_path):
                edit.Add(old_path, new_parent_path.AppendChild(old_path.name))
                has_edits = True
        if has_edits and not layer.Apply(edit):
            console_logger.warning(f"Failed to reparent in layer {layer.identifier}")

    for descendant in Usd.PrimRange(new_parent_prim):
        for rel in descendant.GetRelationships():
            targets = rel.GetTargets()
            new_targets = []
            changed = False
            for target in targets:
                target_str = str(target)
                for old_str, new_str in path_mapping.items():
                    if target_str == old_str or target_str.startswith(old_str + "/"):
                        target_str = new_str + target_str[len(old_str) :]
                        changed = True
                        break
                new_targets.append(Sdf.Path(target_str))
            if changed:
                rel.SetTargets(new_targets)
    return len(prims_to_move)


def _has_articulated_joint_descendants(wrapper_prim: Usd.Prim) -> bool:
    for descendant in Usd.PrimRange(wrapper_prim):
        if (
            descendant.IsA(UsdPhysics.Joint)
            and descendant.GetTypeName() != "PhysicsFixedJoint"
        ):
            return True
    return False


def _collect_invalid_direct_joint_targets(
    stage: Usd.Stage, wrapper_prim: Usd.Prim
) -> list[Usd.Prim]:
    wrapper_path = wrapper_prim.GetPath()
    targets: dict[str, Usd.Prim] = {}
    for descendant in Usd.PrimRange(wrapper_prim):
        if not descendant.IsA(UsdPhysics.Joint):
            continue
        rel = UsdPhysics.Joint(descendant).GetBody0Rel()
        if not rel:
            continue
        for target in rel.GetTargets():
            if target.GetParentPath() != wrapper_path:
                continue
            target_prim = stage.GetPrimAtPath(target)
            if (
                target_prim
                and target_prim.IsValid()
                and not target_prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                targets[str(target)] = target_prim
    return list(targets.values())


def _collect_articulation_base_prims(
    stage: Usd.Stage, wrapper_prim: Usd.Prim
) -> list[Usd.Prim]:
    wrapper_path = wrapper_prim.GetPath()
    bases: dict[str, Usd.Prim] = {}
    for descendant in Usd.PrimRange(wrapper_prim):
        if not descendant.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(descendant)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            if not rel:
                continue
            for target in rel.GetTargets():
                path = target
                while path and path != wrapper_path:
                    prim = stage.GetPrimAtPath(path)
                    if (
                        prim
                        and prim.IsValid()
                        and prim.GetPath().GetParentPath() == wrapper_path
                        and prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    ):
                        bases[str(path)] = prim
                        break
                    path = path.GetParentPath()
    if not bases:
        for child in wrapper_prim.GetChildren():
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                bases[str(child.GetPath())] = child
    return list(bases.values())


def _promote_base_rigid_body(wrapper_prim: Usd.Prim, base_prim: Usd.Prim) -> None:
    if not base_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(base_prim)
    if wrapper_prim.HasAPI(UsdPhysics.MassAPI):
        copy_mass_to_prim(source=wrapper_prim, target=base_prim)
        remove_mass_api(wrapper_prim)
    remove_rigid_body_api(wrapper_prim)


def _find_internal_fixed_joints(
    wrapper_prim: Usd.Prim, wrapper_path: Sdf.Path, base_paths: set[Sdf.Path]
) -> list[Sdf.Path]:
    joint_paths: list[Sdf.Path] = []
    for descendant in Usd.PrimRange(wrapper_prim):
        if descendant.GetTypeName() != "PhysicsFixedJoint":
            continue
        targets: set[Sdf.Path] = set()
        for rel_name in ("physics:body0", "physics:body1"):
            rel = descendant.GetRelationship(rel_name)
            if rel:
                targets.update(rel.GetTargets())
        if wrapper_path in targets and base_paths.intersection(targets):
            joint_paths.append(descendant.GetPath())
    return joint_paths


def _clear_wrapper_target_from_fixed_joint(
    stage: Usd.Stage, joint_path: Sdf.Path, wrapper_path: Sdf.Path
) -> None:
    joint_prim = stage.GetPrimAtPath(joint_path)
    if not joint_prim:
        return
    for rel_name in ("physics:body0", "physics:body1"):
        rel = joint_prim.GetRelationship(rel_name)
        if not rel:
            continue
        targets = rel.GetTargets()
        if wrapper_path in targets:
            remaining = [t for t in targets if t != wrapper_path]
            if remaining:
                rel.SetTargets(remaining)
            else:
                rel.ClearTargets(True)


def _find_nearest_rigid_body_ancestor(
    stage: Usd.Stage, target_path: Sdf.Path, stop_path: Sdf.Path
) -> Sdf.Path | None:
    path = target_path
    while str(path).startswith(str(stop_path)):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return path
        if path == stop_path:
            break
        path = path.GetParentPath()
    return None


def _flatten_nested_articulated_links(
    stage: Usd.Stage, wrapper_prim: Usd.Prim, all_layers: list[Sdf.Layer]
) -> int:
    total_moved = 0
    while True:
        moved_this_pass = 0
        wrapper_prim = stage.GetPrimAtPath(wrapper_prim.GetPath())
        for child in list(wrapper_prim.GetChildren()):
            if not child.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            moved_this_pass += _reparent_rigid_body_children(
                stage=stage,
                source_parent_prim=child,
                new_parent_prim=wrapper_prim,
                all_layers=all_layers,
            )
        if not moved_this_pass:
            break
        total_moved += moved_this_pass
    return total_moved


def _add_self_collision_filter(stage: Usd.Stage, wrapper_prim: Usd.Prim) -> None:
    rigid_bodies = [
        desc.GetPath()
        for desc in Usd.PrimRange(wrapper_prim)
        if desc.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(rigid_bodies) < 2:
        return
    group_path = wrapper_prim.GetPath().AppendChild("selfCollisionFilter")
    group = UsdPhysics.CollisionGroup.Define(stage, group_path)
    includes_rel = group.GetCollidersCollectionAPI().CreateIncludesRel()
    for body_path in rigid_bodies:
        includes_rel.AddTarget(body_path)
    group.GetFilteredGroupsRel().AddTarget(group_path)


def _has_dynamic_mass_or_rigid_body_authoring(wrapper_prim: Usd.Prim) -> bool:
    if wrapper_prim.HasAPI(UsdPhysics.RigidBodyAPI) or wrapper_prim.HasAPI(
        UsdPhysics.MassAPI
    ):
        return True
    for child in wrapper_prim.GetChildren():
        if child.HasAPI(UsdPhysics.RigidBodyAPI) or child.HasAPI(UsdPhysics.MassAPI):
            return True
    return False


def classify_object(wrapper_prim: Usd.Prim, root_path: Sdf.Path) -> str:
    if _has_articulated_joint_descendants(wrapper_prim):
        return "articulated"
    if wrapper_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        return "articulated"
    if find_fixed_joints_with_body0(wrapper_prim, root_path):
        return "static"
    if _has_dynamic_mass_or_rigid_body_authoring(wrapper_prim):
        return "dynamic"
    return "static"


def _apply_physx_rigid_body_settings(
    prim: Usd.Prim,
    pos_iters: int = 16,
    vel_iters: int = 4,
) -> None:
    _apply_schema_token(prim, "PhysxRigidBodyAPI")
    _set_attr(prim, "physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float, 0.05)
    _set_attr(prim, "physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, 0.05)
    _set_attr(
        prim, "physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int, pos_iters
    )
    _set_attr(
        prim, "physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, vel_iters
    )
    _set_attr(prim, "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float, 0.005)
    _set_attr(
        prim, "physxRigidBody:stabilizationThreshold", Sdf.ValueTypeNames.Float, 0.001
    )


def _apply_physx_collider_settings(
    wrapper_prim: Usd.Prim,
    physics_material: UsdShade.Material | None,
    is_dynamic: bool,
) -> int:
    """Configure PhysX collision offsets, approximation, and physics material binding."""
    configured = 0
    for desc in Usd.PrimRange(wrapper_prim):
        if not desc.HasAPI(UsdPhysics.CollisionAPI):
            continue
        _apply_schema_token(desc, "PhysxCollisionAPI")
        _set_attr(desc, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, 0.002)
        _set_attr(desc, "physxCollision:restOffset", Sdf.ValueTypeNames.Float, 0.0)
        if desc.GetTypeName() == "Mesh":
            if not desc.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(desc)
            mesh_col = UsdPhysics.MeshCollisionAPI(desc)
            approx_attr = mesh_col.GetApproximationAttr()
            if is_dynamic:
                # CoACD pieces are already convex; PhysX requires convexHull on dynamic bodies.
                approx_attr.Set(UsdPhysics.Tokens.convexHull)
            elif not approx_attr.HasAuthoredValue():
                approx_attr.Set(UsdPhysics.Tokens.convexHull)
        if physics_material is not None:
            binding = UsdShade.MaterialBindingAPI.Apply(desc)
            binding.Bind(
                physics_material,
                UsdShade.Tokens.weakerThanDescendants,
                "physics",
            )
        configured += 1
    return configured


def _ensure_physics_scene(stage: Usd.Stage, root_path: Sdf.Path) -> None:
    """Author or upgrade the stage's single PhysX-tuned UsdPhysics.Scene prim."""
    existing = [
        prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)
    ]
    if existing:
        phys_scene = UsdPhysics.Scene(existing[0])
    else:
        scene_path = root_path.AppendChild("PhysicsScene")
        phys_scene = UsdPhysics.Scene.Define(stage, scene_path)

    phys_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr().Set(9.81)

    scene_prim = phys_scene.GetPrim()
    _apply_schema_token(scene_prim, "PhysxSceneAPI")
    _set_attr(scene_prim, "physxScene:enableCCD", Sdf.ValueTypeNames.Bool, True)
    _set_attr(
        scene_prim, "physxScene:enableStabilization", Sdf.ValueTypeNames.Bool, True
    )
    _set_attr(
        scene_prim, "physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool, True
    )
    _set_attr(scene_prim, "physxScene:solverType", Sdf.ValueTypeNames.Token, "TGS")
    _set_attr(scene_prim, "physxScene:broadphaseType", Sdf.ValueTypeNames.Token, "GPU")
    _set_attr(scene_prim, "physxScene:bounceThreshold", Sdf.ValueTypeNames.Float, 0.2)


def _get_or_create_physics_material(
    stage: Usd.Stage,
    materials_scope_path: Sdf.Path,
    material_name: str,
    cache: dict[str, UsdShade.Material],
) -> UsdShade.Material:
    """Create a UsdPhysics.MaterialAPI + PhysxMaterialAPI material prim."""
    key = (material_name or "wood").lower().replace(" ", "_")
    if key in cache:
        return cache[key]

    props = get_contact_properties(key)
    safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in props.name)
    if not safe_name or safe_name[0].isdigit():
        safe_name = f"mat_{safe_name}"
    mat_path = materials_scope_path.AppendChild(f"phys_{safe_name}")
    usd_mat = UsdShade.Material.Define(stage, mat_path)
    prim = usd_mat.GetPrim()

    phys_api = UsdPhysics.MaterialAPI.Apply(prim)
    phys_api.CreateStaticFrictionAttr().Set(float(props.static_friction))
    phys_api.CreateDynamicFrictionAttr().Set(float(props.dynamic_friction))
    phys_api.CreateRestitutionAttr().Set(float(props.restitution))

    _apply_schema_token(prim, "PhysxMaterialAPI")
    _set_attr(
        prim, "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, "average"
    )
    _set_attr(
        prim, "physxMaterial:restitutionCombineMode", Sdf.ValueTypeNames.Token, "min"
    )

    cache[key] = usd_mat
    return usd_mat


def _tag_semantic_metadata(
    wrapper_prim: Usd.Prim,
    category: str,
    body_meta: dict[str, Any] | None,
) -> None:
    _set_attr(wrapper_prim, "scenesmith:mobility", Sdf.ValueTypeNames.String, category)
    if not body_meta:
        return
    if body_meta.get("object_id"):
        _set_attr(
            wrapper_prim,
            "scenesmith:objectId",
            Sdf.ValueTypeNames.String,
            str(body_meta["object_id"]),
        )
    if body_meta.get("object_type"):
        _set_attr(
            wrapper_prim,
            "scenesmith:objectType",
            Sdf.ValueTypeNames.String,
            str(body_meta["object_type"]),
        )
    if body_meta.get("material"):
        _set_attr(
            wrapper_prim,
            "scenesmith:material",
            Sdf.ValueTypeNames.String,
            str(body_meta["material"]),
        )
    if body_meta.get("room_id") is not None:
        _set_attr(
            wrapper_prim,
            "scenesmith:roomId",
            Sdf.ValueTypeNames.String,
            str(body_meta["room_id"]),
        )


def fix_static_object(
    stage: Usd.Stage,
    wrapper_prim: Usd.Prim,
    root_path: Sdf.Path,
    physics_material: UsdShade.Material | None = None,
) -> None:
    wrapper_path = wrapper_prim.GetPath()
    remove_rigid_body_api(wrapper_prim)
    for descendant in Usd.PrimRange(wrapper_prim):
        if descendant.GetPath() == wrapper_path:
            continue
        remove_rigid_body_api(descendant)
        remove_mass_api(descendant)

    delete_prims(stage, find_fixed_joints_with_body0(wrapper_prim, root_path))
    delete_prims(stage, find_fixed_joints_with_body0(wrapper_prim, wrapper_path))
    _apply_physx_collider_settings(
        wrapper_prim, physics_material=physics_material, is_dynamic=False
    )


def fix_dynamic_object(
    stage: Usd.Stage,
    wrapper_prim: Usd.Prim,
    physics_material: UsdShade.Material | None = None,
) -> None:
    wrapper_path = wrapper_prim.GetPath()
    base_link = next(
        (c for c in wrapper_prim.GetChildren() if c.HasAPI(UsdPhysics.MassAPI)), None
    )
    if base_link is not None:
        copy_mass_to_prim(source=base_link, target=wrapper_prim)
        remove_mass_api(base_link)
        remove_rigid_body_api(base_link)

    delete_prims(stage, find_fixed_joints_with_body0(wrapper_prim, wrapper_path))

    if not wrapper_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(wrapper_prim)
    _sanitize_prim_mass_and_inertia(wrapper_prim)
    _apply_physx_rigid_body_settings(wrapper_prim, pos_iters=16, vel_iters=4)
    _apply_physx_collider_settings(
        wrapper_prim, physics_material=physics_material, is_dynamic=True
    )


def fix_articulated_object(
    stage: Usd.Stage,
    wrapper_prim: Usd.Prim,
    root_path: Sdf.Path,
    all_layers: list[Sdf.Layer],
    physics_material: UsdShade.Material | None = None,
) -> None:
    wrapper_path = wrapper_prim.GetPath()
    root_joints = find_fixed_joints_with_body0(wrapper_prim, root_path)
    is_welded = len(root_joints) > 0

    for base_prim in _collect_invalid_direct_joint_targets(stage, wrapper_prim):
        _promote_base_rigid_body(wrapper_prim, base_prim)

    _flatten_nested_articulated_links(
        stage=stage, wrapper_prim=wrapper_prim, all_layers=all_layers
    )

    base_paths = {
        prim.GetPath() for prim in _collect_articulation_base_prims(stage, wrapper_prim)
    }
    wrapper_to_base_joints = _find_internal_fixed_joints(
        wrapper_prim=wrapper_prim, wrapper_path=wrapper_path, base_paths=base_paths
    )
    if is_welded:
        for joint_path in wrapper_to_base_joints:
            _clear_wrapper_target_from_fixed_joint(stage, joint_path, wrapper_path)
    else:
        delete_prims(stage, wrapper_to_base_joints)

    delete_prims(stage, root_joints)
    if base_paths:
        remove_rigid_body_api(wrapper_prim)

    for descendant in Usd.PrimRange(wrapper_prim):
        if not descendant.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(descendant)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            if not rel:
                continue
            targets = rel.GetTargets()
            if not targets:
                continue
            target_path = targets[0]
            target_prim = stage.GetPrimAtPath(target_path)
            if (
                target_prim
                and target_prim.IsValid()
                and target_prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                continue
            replacement = _find_nearest_rigid_body_ancestor(
                stage, target_path, stop_path=wrapper_path
            )
            if replacement and replacement != target_path:
                rel.SetTargets([replacement])

    if not wrapper_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        UsdPhysics.ArticulationRootAPI.Apply(wrapper_prim)
    _apply_schema_token(wrapper_prim, "PhysxArticulationAPI")
    _set_attr(
        wrapper_prim,
        "physxArticulation:solverPositionIterationCount",
        Sdf.ValueTypeNames.Int,
        32,
    )
    _set_attr(
        wrapper_prim,
        "physxArticulation:solverVelocityIterationCount",
        Sdf.ValueTypeNames.Int,
        4,
    )
    _set_attr(
        wrapper_prim,
        "physxArticulation:enabledSelfCollisions",
        Sdf.ValueTypeNames.Bool,
        False,
    )

    for descendant in Usd.PrimRange(wrapper_prim):
        if descendant.HasAPI(UsdPhysics.RigidBodyAPI):
            _sanitize_prim_mass_and_inertia(descendant)
            _apply_physx_rigid_body_settings(descendant, pos_iters=24, vel_iters=4)

    _add_self_collision_filter(stage, wrapper_prim)
    _apply_physx_collider_settings(
        wrapper_prim, physics_material=physics_material, is_dynamic=True
    )


def _find_composed_scene_path(physics_usda_path: Path) -> Path | None:
    usd_dir = physics_usda_path.parent.parent
    scene_files = sorted(usd_dir.glob("scene_*.usda"))
    if scene_files:
        return scene_files[0]
    generic = sorted(
        p
        for p in usd_dir.glob("*.usda")
        if p.parent == usd_dir and p.name != "scene_for_usd.xml"
    )
    return generic[0] if generic else None


def _retag_articulated_collision_meshes(
    wrapper_prim: Usd.Prim, approximation: str
) -> dict[str, int]:
    deactivated = 0
    visual_tagged = 0
    for desc in Usd.PrimRange(wrapper_prim):
        if desc.GetTypeName() != "Mesh":
            continue
        name_lower = desc.GetName().lower()
        if "collision" in name_lower:
            if desc.IsActive():
                desc.SetActive(False)
                deactivated += 1
            continue
        if "visual" not in name_lower:
            continue
        if not desc.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(desc)
        if not desc.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(desc)
        UsdPhysics.MeshCollisionAPI(desc).GetApproximationAttr().Set(approximation)
        visual_tagged += 1
    return {"collision_deactivated": deactivated, "visual_tagged": visual_tagged}


def _collect_articulated_wrapper_paths_from_joints(
    scene_stage: Usd.Stage,
) -> set[Sdf.Path]:
    root_prim = scene_stage.GetDefaultPrim()
    if not root_prim:
        return set()
    geometry_path = root_prim.GetPath().AppendChild("Geometry")
    wrapper_paths: set[Sdf.Path] = set()
    for prim in scene_stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or prim.GetTypeName() == "PhysicsFixedJoint":
            continue
        path = prim.GetPath()
        while path and path != geometry_path:
            if path.GetParentPath() == geometry_path:
                wrapper_paths.add(path)
                break
            path = path.GetParentPath()
    return wrapper_paths


def _apply_articulated_collision_mode(
    physics_usda_path: Path, collision_mode: str
) -> dict[str, int]:
    if collision_mode == "preserve":
        return {"wrappers": 0, "collision_deactivated": 0, "visual_tagged": 0}
    if collision_mode == "convex-hull":
        approximation = str(UsdPhysics.Tokens.convexHull)
    elif collision_mode == "convex-decomposition":
        approximation = str(UsdPhysics.Tokens.convexDecomposition)
    else:
        raise ValueError(f"Unsupported articulated collision mode: {collision_mode}")

    scene_path = _find_composed_scene_path(physics_usda_path)
    if scene_path is None:
        return {"wrappers": 0, "collision_deactivated": 0, "visual_tagged": 0}

    scene_stage = Usd.Stage.Open(str(scene_path))
    totals = {"wrappers": 0, "collision_deactivated": 0, "visual_tagged": 0}
    for wrapper_path in sorted(
        _collect_articulated_wrapper_paths_from_joints(scene_stage), key=str
    ):
        wrapper_prim = scene_stage.GetPrimAtPath(wrapper_path)
        if not wrapper_prim or not wrapper_prim.IsValid():
            continue
        counts = _retag_articulated_collision_meshes(wrapper_prim, approximation)
        totals["wrappers"] += 1
        totals["collision_deactivated"] += counts["collision_deactivated"]
        totals["visual_tagged"] += counts["visual_tagged"]
    scene_stage.GetRootLayer().Save()
    return totals


def _match_body_meta(
    wrapper_name: str, bodies_meta: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    if wrapper_name in bodies_meta:
        return bodies_meta[wrapper_name]
    sanitized = wrapper_name.replace("-", "_")
    for key, val in bodies_meta.items():
        if key.replace("-", "_") == sanitized:
            return val
    return None


def fix_physics_layer_for_isaac_lab(
    physics_usda_path: Path,
    articulated_collision_mode: str = "preserve",
    body_map_path: Path | None = None,
) -> dict[str, int]:
    """Repair and enrich ``Payload/Physics.usda`` + composed stage for Isaac Lab."""
    bodies_meta: dict[str, dict[str, Any]] = {}
    if body_map_path is None:
        candidate = physics_usda_path.parent.parent.parent / "mujoco_body_map.json"
        if candidate.exists():
            body_map_path = candidate
    if body_map_path and body_map_path.exists():
        try:
            bodies_meta = json.loads(
                body_map_path.read_text(encoding="utf-8")
            ).get("bodies", {})
        except Exception:
            bodies_meta = {}

    stage = Usd.Stage.Open(str(physics_usda_path))
    root_prim = stage.GetDefaultPrim()
    if not root_prim:
        raise RuntimeError(f"No default prim in {physics_usda_path}")
    root_path = root_prim.GetPath()

    # Enforce Z-up and 1 meter/unit stage metadata.
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Author physics material scope in Physics.usda.
    phys_mat_scope_path = root_path.AppendChild("PhysicsMaterials")
    UsdGeom.Scope.Define(stage, phys_mat_scope_path)
    phys_mat_cache: dict[str, UsdShade.Material] = {}

    geometry_path = root_path.AppendChild("Geometry")
    geometry_prim = stage.GetPrimAtPath(geometry_path)
    if not geometry_prim:
        raise RuntimeError(f"No Geometry scope found at {geometry_path}")

    payload_dir = physics_usda_path.parent
    all_layers: list[Sdf.Layer] = []
    for usda_file in sorted(payload_dir.glob("*.usda")):
        layer = Sdf.Layer.FindOrOpen(str(usda_file))
        if layer:
            all_layers.append(layer)

    counts: dict[str, int] = {"static": 0, "dynamic": 0, "articulated": 0}
    for wrapper_prim in geometry_prim.GetChildren():
        category = classify_object(wrapper_prim, root_path)
        counts[category] += 1

        bmeta = _match_body_meta(wrapper_prim.GetName(), bodies_meta)
        mat_name = (bmeta or {}).get("material") or (
            "wood_floor" if "room_geometry" in wrapper_prim.GetName().lower() else "wood"
        )
        phys_mat = _get_or_create_physics_material(
            stage, phys_mat_scope_path, mat_name, phys_mat_cache
        )

        if category == "static":
            fix_static_object(stage, wrapper_prim, root_path, physics_material=phys_mat)
        elif category == "dynamic":
            fix_dynamic_object(stage, wrapper_prim, physics_material=phys_mat)
        elif category == "articulated":
            fix_articulated_object(
                stage, wrapper_prim, root_path, all_layers, physics_material=phys_mat
            )

        _tag_semantic_metadata(wrapper_prim, category, bmeta)

    stage.GetRootLayer().Save()
    for layer in all_layers:
        if layer.dirty:
            layer.Save()

    # Ensure top-level composed stage carries Z-up, metersPerUnit=1.0, and
    # exactly one PhysX-configured UsdPhysics.Scene prim.
    composed_path = _find_composed_scene_path(physics_usda_path)
    if composed_path is not None and composed_path.exists():
        composed_stage = Usd.Stage.Open(str(composed_path))
        if composed_stage:
            UsdGeom.SetStageUpAxis(composed_stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(composed_stage, 1.0)
            composed_root = composed_stage.GetDefaultPrim()
            composed_root_path = (
                composed_root.GetPath() if composed_root else root_path
            )
            _ensure_physics_scene(composed_stage, composed_root_path)
            composed_stage.GetRootLayer().Save()
    else:
        _ensure_physics_scene(stage, root_path)
        stage.GetRootLayer().Save()

    collision_counts = _apply_articulated_collision_mode(
        physics_usda_path=physics_usda_path,
        collision_mode=articulated_collision_mode,
    )
    return {
        **counts,
        "physics_materials_authored": len(phys_mat_cache),
        "articulated_collision_wrappers": collision_counts["wrappers"],
        "articulated_collision_deactivated": collision_counts["collision_deactivated"],
        "articulated_visual_tagged": collision_counts["visual_tagged"],
    }
