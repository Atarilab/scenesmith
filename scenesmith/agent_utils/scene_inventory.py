"""Plan and instantiate floor assets and opening-mounted mechanisms across rooms."""

from __future__ import annotations

import json
import math

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat
from shapely import affinity
from shapely.geometry import box

from scenesmith.agent_utils.asset_manager import AssetManager
from scenesmith.agent_utils.asset_router.dataclasses import AssetItem
from scenesmith.agent_utils.house import HouseLayout
from scenesmith.agent_utils.room import (
    ObjectType,
    RoomScene,
    copy_scene_object_with_new_pose,
)
from scenesmith.agent_utils.vlm_service import VLMService


class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    room: str
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,49}$")
    description: str = Field(min_length=1)


class FloorAsset(Asset):
    kind: Literal["rigid", "articulated"]
    movable: bool
    dimensions: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    poses: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]] = Field(min_length=1)


class OpeningAsset(Asset):
    opening_id: str
    depth: PositiveFloat


class Inventory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    floor: list[FloorAsset]
    openings: list[OpeningAsset]

    def check_layout(self, layout: HouseLayout) -> None:
        used = set()
        for asset in self.openings:
            opening = _opening(layout, asset)
            if opening.opening_id in used:
                raise ValueError(f"Mount only one asset in {opening.opening_id}")
            used.add(opening.opening_id)
        occupied = {}
        for asset in self.floor:
            geo = layout.get_room_geometry(asset.room)
            if geo is None:
                raise ValueError(f"Unknown room {asset.room}")
            w, d, h = asset.dimensions
            for x, y, yaw in asset.poses:
                footprint = _footprint(x, y, yaw, w, d)
                _check_placement(
                    geo, footprint, h, asset.name, occupied.setdefault(asset.room, [])
                )


def _opening(layout, asset):
    geo = layout.get_room_geometry(asset.room)
    if geo:
        for opening in geo.openings:
            if opening.opening_id == asset.opening_id and opening.opening_type in (
                "door",
                "window",
            ):
                return opening
    raise ValueError(f"Unknown door or window {asset.opening_id} in {asset.room}")


def _footprint(x, y, yaw, w, d):
    return affinity.rotate(
        box(x - w / 2, y - d / 2, x + w / 2, y + d / 2), yaw, origin=(x, y)
    )


def _fit_to_room(geo, x, y, yaw, w, d):
    """Keep the measured footprint inside the walls after uniform mesh scaling."""
    _, _, half_x, half_y = _footprint(0, 0, yaw, w, d).bounds
    limit_x = geo.length / 2 - geo.wall_thickness - half_x
    limit_y = geo.width / 2 - geo.wall_thickness - half_y
    if limit_x < 0 or limit_y < 0:
        raise ValueError("Measured asset is larger than the room")
    return max(-limit_x, min(limit_x, x)), max(-limit_y, min(limit_y, y))


def _check_placement(geo, footprint, height, name, occupied):
    # RoomGeometry.length runs along X, width along Y.
    x = geo.length / 2 - geo.wall_thickness
    y = geo.width / 2 - geo.wall_thickness
    if not box(-x, -y, x, y).buffer(1e-8).covers(footprint) or height > geo.wall_height:
        raise ValueError(f"{name} exceeds room bounds")
    for op in geo.openings:
        if op.opening_type == "door" and op.clearance_bbox_min is not None:
            clearance = box(*op.clearance_bbox_min[:2], *op.clearance_bbox_max[:2])
            if footprint.intersection(clearance).area > 1e-6:
                raise ValueError(f"{name} blocks {op.opening_id}")
    for other, shape in occupied:
        if footprint.intersection(shape).area > 1e-6:
            raise ValueError(f"{name} overlaps {other}")
    occupied.append((name, footprint))


def plan_inventory(
    layout: HouseLayout, prompt: str, source: str, cfg: dict
) -> Inventory:
    """Resolve the scene inventory once before dispatching room workers."""
    if source != "auto":
        plan = Inventory.model_validate_json(Path(source).read_text())
        plan.check_layout(layout)
        return plan

    rooms = {
        rid: dict(
            x_extent=g.length,
            y_extent=g.width,
            height=g.wall_height,
            wall_thickness=g.wall_thickness,
            openings=[o.to_dict() for o in g.openings],
        )
        for rid, g in layout.room_geometries.items()
    }
    context = {
        "request": prompt,
        "rooms": rooms,
        "doors": [d.to_dict() for d in layout.doors],
    }
    instructions = """Plan a simulation-ready inventory for the supplied architecture.
Return JSON matching the schema exactly. Meet the requested counts and room assignments.
Include only requested floor-supported objects and opening fixtures. Repeated copies
share a single entry with multiple poses. Describe a single isolated asset per entry.
Dimensions are width, depth, height in metres. Poses are [x, y, yaw_degrees] in the
room's local coordinates, origin at its center, east +X, north +Y, zero yaw faces +Y.
Keep each footprint at least one wall thickness inside the room extents on all sides.
Allow generous space around footprints for generated size variation. Avoid overlaps,
door clearances, swing arcs and through aisles. Set movable for portable objects and
rolling equipment even if articulated. Request all appropriate joints explicitly for
mechanisms, including independently rolling wheels. Keep rigid objects rigid.
For requested functional doors, use the existing opening_id on the swing side. Mount
each shared fixture exactly once. Keep other openings unobstructed. Describe a complete
assembly including a narrow frame, clear threshold, separate hinged leaf and moving
lever hardware when appropriate. Opening depth includes protruding hardware. The
system determines width, height, position and rotation from the opening."""
    service = VLMService(service_tier=cfg.get("service_tier"))
    messages = [
        {
            "role": "user",
            "content": instructions
            + "\n"
            + json.dumps(context)
            + "\n"
            + json.dumps(Inventory.model_json_schema()),
        }
    ]
    for attempt in range(3):
        response = service.create_completion(
            model=cfg["model"],
            messages=messages,
            reasoning_effort=cfg["reasoning_effort"]["asset_analysis"],
            verbosity="low",
            response_format={"type": "json_object"},
        )
        try:
            plan = Inventory.model_validate_json(response)
            plan.check_layout(layout)
            return plan
        except ValueError as exc:
            if attempt == 2:
                raise
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": f"Correct the plan and return full JSON. {exc}",
                    },
                ]
            )


def _place(scene, obj, x, y, yaw, base):
    # Asset origins can be offset, especially for mechanisms with several links.
    angle = math.radians(yaw)
    cx, cy, _ = (obj.bbox_min + obj.bbox_max) / 2
    new = copy_scene_object_with_new_pose(
        scene,
        obj,
        float(x - cx * math.cos(angle) + cy * math.sin(angle)),
        float(y - cx * math.sin(angle) - cy * math.cos(angle)),
        float(base - obj.bbox_min[2]),
        yaw=angle,
    )
    scene.add_object(new)
    return new


def populate_room(
    scene: RoomScene, layout: HouseLayout, plan: Inventory, manager: AssetManager
) -> None:
    """Use the standard router once per asset variant, then place independent copies."""
    for spec in plan.openings:
        if spec.room != scene.room_id:
            continue
        op = _opening(layout, spec)
        dims = [round(op.width - 0.01, 4), spec.depth, round(op.height - 0.01, 4)]
        item = AssetItem(
            spec.description, spec.name, dims, ObjectType.WALL_MOUNTED, ["articulated"]
        )
        obj = manager.generate_item(item)
        width, _, height = obj.bbox_max - obj.bbox_min
        if not (0 <= op.width - width <= 0.05 and 0 <= op.height - height <= 0.05):
            raise ValueError(
                f"{spec.name} size {width:.3f} x {height:.3f} does not fit {op.opening_id}"
            )
        yaw = {"south": 0, "east": 90, "north": 180, "west": -90}[op.wall_direction]
        mounted = _place(scene, obj, *op.center_world[:2], yaw, op.sill_height)
        mounted.metadata["opening_id"] = op.opening_id
    occupied = []
    for spec in plan.floor:
        if spec.room != scene.room_id:
            continue
        typ = ObjectType.MANIPULAND if spec.movable else ObjectType.FURNITURE
        strategy = "generated" if spec.kind == "rigid" else "articulated"
        obj = manager.generate_item(
            AssetItem(
                spec.description, spec.name, list(spec.dimensions), typ, [strategy]
            )
        )
        w, d, h = obj.bbox_max - obj.bbox_min
        for x, y, yaw in spec.poses:
            x, y = _fit_to_room(scene.room_geometry, x, y, yaw, w, d)
            _check_placement(
                scene.room_geometry, _footprint(x, y, yaw, w, d), h, spec.name, occupied
            )
            _place(scene, obj, x, y, yaw, 0.001 if spec.movable else 0.0)
