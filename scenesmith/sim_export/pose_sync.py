"""Equilibrium pose sync-back across MuJoCo, Drake, Isaac Lab USD, and Blender.

Applies the equilibrium poses produced by ``mujoco_validator.py`` back onto:
1. ``combined_house/house_state_settled.json`` (so photoreal Blender assembly
   and robot-planning manifests match settled simulator states identically).
2. ``mujoco/scene.xml`` (baking body ``pos``/``quat`` directly to equilibrium
   and removing any pruned unstable manipulands so frame 0 has zero popping).
3. ``combined_house/house_settled.dmd.yaml`` (when ``HouseScene`` is loadable).
"""

from __future__ import annotations

import copy
import json
import logging
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any

import numpy as np

console_logger = logging.getLogger(__name__)


def _fmt_vec(vals: list[float]) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def bake_settled_poses_into_mjcf(
    scene_xml_path: Path,
    settled_poses_path: Path,
    remove_body_names: set[str] | None = None,
    output_xml_path: Path | None = None,
) -> Path:
    """Update top-level dynamic body ``pos``/``quat`` in an MJCF file to settled poses."""
    settled_data = json.loads(settled_poses_path.read_text(encoding="utf-8"))
    poses: dict[str, dict[str, Any]] = settled_data.get("poses", {})
    remove_set = remove_body_names or set()

    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        return scene_xml_path

    removed_count = 0
    updated_count = 0
    for body in list(worldbody.findall("body")):
        bname = body.get("name", "")
        if bname in remove_set:
            worldbody.remove(body)
            removed_count += 1
            continue
        if bname in poses:
            pose = poses[bname]
            body.set("pos", _fmt_vec(pose["translation"]))
            body.set("quat", _fmt_vec(pose["rotation_wxyz"]))
            updated_count += 1

    # Clean up any <contact><exclude> referencing removed bodies.
    if removed_count > 0:
        contact = root.find("contact")
        if contact is not None:
            for excl in list(contact.findall("exclude")):
                b1, b2 = excl.get("body1", ""), excl.get("body2", "")
                if any(b1.startswith(r) or b2.startswith(r) for r in remove_set):
                    contact.remove(excl)

    out_path = output_xml_path or scene_xml_path
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    console_logger.info(
        f"Baked {updated_count} settled poses into {out_path.name} "
        f"(removed {removed_count} unstable bodies)"
    )
    return out_path


def sync_settled_poses_to_house_state(
    scene_dir: Path,
    settled_poses_path: Path,
    remove_unstable_manipulands: bool = True,
) -> Path | None:
    """Write ``combined_house/house_state_settled.json`` with equilibrium transforms."""
    combined_dir = scene_dir / "combined_house"
    house_state_path = combined_dir / "house_state.json"
    if not house_state_path.exists():
        console_logger.info(
            "house_state.json not found; skipping house_state_settled.json sync"
        )
        return None

    settled_data = json.loads(settled_poses_path.read_text(encoding="utf-8"))
    poses: dict[str, dict[str, Any]] = settled_data.get("poses", {})
    unstable_ids = (
        set(settled_data.get("unstable_manipuland_ids", []))
        if remove_unstable_manipulands
        else set()
    )

    state = copy.deepcopy(json.loads(house_state_path.read_text(encoding="utf-8")))
    rooms_dict: dict[str, Any] = state.get("rooms", {})

    # Index settled poses by (room_id, object_id) and composite members.
    by_room_obj: dict[tuple[str, str], dict[str, Any]] = {}
    composite_members: dict[tuple[str, str, str], dict[str, Any]] = {}
    for pose in poses.values():
        rid = pose.get("room_id", "")
        oid = pose.get("object_id", "")
        parent_comp = pose.get("parent_composite_id")
        comp_role = pose.get("composite_role")
        if parent_comp and comp_role:
            composite_members[(rid, parent_comp, comp_role)] = pose
        else:
            by_room_obj[(rid, oid)] = pose

    def _to_room_local_transform(pose: dict[str, Any]) -> dict[str, Any]:
        room_offset = np.asarray(pose.get("room_offset", [0.0, 0.0, 0.0]), dtype=float)
        world_t = np.asarray(pose["translation"], dtype=float)
        local_t = world_t - room_offset
        return {
            "translation": [float(local_t[0]), float(local_t[1]), float(local_t[2])],
            "rotation_wxyz": [float(v) for v in pose["rotation_wxyz"]],
        }

    updated_objects = 0
    removed_objects = 0
    for room_id, room_data in rooms_dict.items():
        objects = room_data.get("objects", {})
        for oid in list(objects.keys()):
            if oid in unstable_ids:
                del objects[oid]
                removed_objects += 1
                continue

            obj_data = objects[oid]
            metadata = obj_data.get("metadata") or {}
            comp_type = metadata.get("composite_type")

            if comp_type in ("stack", "pile"):
                members = metadata.get("member_assets", [])
                kept_members = []
                for idx, member in enumerate(members):
                    member_uid = f"{oid}m{idx}"
                    if member_uid in unstable_ids:
                        removed_objects += 1
                        continue
                    pose = composite_members.get((room_id, oid, f"member:{idx}"))
                    if pose is not None:
                        member["transform"] = _to_room_local_transform(pose)
                        updated_objects += 1
                    kept_members.append(member)
                metadata["member_assets"] = kept_members
                if kept_members:
                    obj_data["transform"] = copy.deepcopy(kept_members[0]["transform"])
                else:
                    del objects[oid]
            elif comp_type == "filled_container":
                container = metadata.get("container_asset")
                if container:
                    cpose = composite_members.get((room_id, oid, "container"))
                    if cpose is not None:
                        container["transform"] = _to_room_local_transform(cpose)
                        obj_data["transform"] = copy.deepcopy(container["transform"])
                        updated_objects += 1
                fills = metadata.get("fill_assets", [])
                kept_fills = []
                for idx, fill in enumerate(fills):
                    member_uid = f"{oid}m{idx + (1 if container else 0)}"
                    if member_uid in unstable_ids:
                        removed_objects += 1
                        continue
                    fpose = composite_members.get((room_id, oid, f"fill:{idx}"))
                    if fpose is not None:
                        fill["transform"] = _to_room_local_transform(fpose)
                        updated_objects += 1
                    kept_fills.append(fill)
                metadata["fill_assets"] = kept_fills
            else:
                pose = by_room_obj.get((room_id, oid))
                if pose is not None:
                    obj_data["transform"] = _to_room_local_transform(pose)
                    updated_objects += 1

    settled_state_path = combined_dir / "house_state_settled.json"
    settled_state_path.write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    console_logger.info(
        f"Synced settled poses to {settled_state_path} "
        f"(updated={updated_objects}, removed={removed_objects})"
    )

    # Also regenerate settled Drake directives if Drake/HouseScene is available.
    try:
        from scenesmith.agent_utils.house import HouseScene

        house = HouseScene.from_state_dict(state, house_dir=scene_dir.resolve())
        for fname, weld_f in (
            ("house_settled.dmd.yaml", False),
            ("house_furniture_welded_settled.dmd.yaml", True),
        ):
            directive = house._generate_combined_directive(
                weld_furniture=weld_f, weld_composite_members=False
            )
            (combined_dir / fname).write_text(directive, encoding="utf-8")
    except Exception as exc:
        console_logger.debug(
            f"Could not emit settled Drake directive (non-fatal): {exc}"
        )

    return settled_state_path
