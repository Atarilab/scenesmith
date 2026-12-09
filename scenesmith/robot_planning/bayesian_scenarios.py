"""5 Agentic Bayesian World-Belief Scenarios built with Articraft + SceneSmith.

Generates 5 distinct multi-world benchmark scenarios designed to evaluate an
agentic Bayesian planner that holds and updates probabilistic beliefs over:
1. Causal wiring & hidden room state (``01_dark_breaker_utility``)
2. Reach-extension affordances, support stability, & ladder lock state (``02_high_shelf_pantry``)
3. Occluded object occupancy & per-joint jamming across drawers/cabinets (``03_workshop_drawer_search``)
4. Surface friction, stairs vs. ramp traversal, & cargo mass/cart selection (``04_mezzanine_stair_friction``)
5. Unknown door kinematic mechanism (pull/slide/push) + counterweight & CoM puzzle (``05_airlock_counterweight_lab``)

Every articulated asset is generated via Articraft (no ArtVIP/PartNet/HSSD).
Each scenario materializes 3 visually-identical latent worlds (``world_0..2``),
verifies every world in MuJoCo + Isaac Lab USD + Unitree G1 standing stability,
renders Cycles OptiX photoreal views, and emits ``bayesian_task.json`` +
``planning_manifest.json``.
"""

from __future__ import annotations

import json
import logging
import math
import time

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from scenesmith.agent_utils.articraft_bridge import ArticraftConfig, ArticraftSdfResult
from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
from scenesmith.photoreal_blender.scene_assembler import (
    run_photoreal_blender_subprocess,
)
from scenesmith.robot_planning.bayesian_assets import (
    acquire_articraft_hero_asset,
    build_compound_box_sdf,
    build_room_architecture_sdf,
    build_sloped_ramp_sdf,
    find_sdf_interior_pocket,
)
from scenesmith.robot_planning.bayesian_task import (
    BayesianScenarioTask,
    CausalRuleSpec,
    EpistemicActionSpec,
    LatentVariableSpec,
    LatentWorldSpec,
    ObjectMutationSpec,
    StandingPlatformSpec,
    materialize_latent_world,
)
from scenesmith.robot_planning.manifest import generate_planning_manifest
from scenesmith.sim_export.config import MuJoCoValidationConfig, SimExportConfig
from scenesmith.sim_export.g1_verification import (
    build_scene_with_g1,
    verify_g1_standing_in_mujoco,
)
from scenesmith.sim_export.runner import run_sim_export_subprocess

console_logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIALS_ROOT = REPO_ROOT / "data" / "materials"

ALL_SCENARIO_IDS = [
    "01_dark_breaker_utility",
    "02_high_shelf_pantry",
    "03_workshop_drawer_search",
    "04_mezzanine_stair_friction",
    "05_airlock_counterweight_lab",
]


def _yaw_quat_wxyz(yaw_rad: float) -> list[float]:
    h = 0.5 * float(yaw_rad)
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def _rot_z_vec(yaw_rad: float, xyz: tuple[float, float, float]) -> list[float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = xyz
    return [c * x - s * y, s * x + c * y, z]


def _mat_dir(name: str) -> Path | None:
    cand = MATERIALS_ROOT / name
    return cand if cand.exists() else None


def _scene_object_dict(
    object_id: str,
    name: str,
    description: str,
    object_type: str,
    translation: list[float],
    yaw_rad: float,
    sdf_path: Path,
    gltf_path: Path | None,
    bbox_min: list[float],
    bbox_max: list[float],
    material: str,
    mass_kg: float | None = None,
    is_articulated: bool = False,
    extra_metadata: dict[str, Any] | None = None,
    support_surfaces: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "material": material,
        "is_articulated": bool(is_articulated),
        "asset_source": "articraft" if is_articulated else "procedural_box",
    }
    if mass_kg is not None:
        meta["mass_kg"] = float(mass_kg)
    if extra_metadata:
        meta.update(extra_metadata)
    return {
        "object_id": object_id,
        "object_type": object_type,
        "name": name,
        "description": description,
        "transform": {
            "translation": [float(v) for v in translation],
            "rotation_wxyz": _yaw_quat_wxyz(yaw_rad),
        },
        "geometry_path": str(gltf_path.resolve()) if gltf_path else None,
        "sdf_path": str(sdf_path.resolve()),
        "image_path": None,
        "support_surfaces": support_surfaces or [],
        "placement_info": None,
        "metadata": meta,
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
        "immutable": object_type in ("wall", "floor"),
        "scale_factor": 1.0,
    }


def _make_support_surface(
    surface_id: str,
    center_local_xyz: list[float],
    size_xy: list[float],
) -> dict[str, Any]:
    hx, hy = size_xy[0] / 2.0, size_xy[1] / 2.0
    return {
        "surface_id": surface_id,
        "bounding_box_min": [-hx, -hy, 0.0],
        "bounding_box_max": [hx, hy, 0.0],
        "transform": {
            "translation": [float(v) for v in center_local_xyz],
            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
    }


def _write_base_house_files(
    base_scene_dir: Path,
    room_id: str,
    room_type: str,
    house_prompt: str,
    length_x: float,
    width_y: float,
    wall_height: float,
    floor_mat_name: str,
    wall_mat_name: str,
    objects: dict[str, dict[str, Any]],
    windows: list[dict[str, Any]] | None = None,
    partition_wall: dict[str, Any] | None = None,
) -> Path:
    """Create canonical SceneSmith base directory (`room_geometry`, `house_layout.json`, `house_state.json`)."""
    base_root = Path(base_scene_dir).resolve()
    base_root.mkdir(parents=True, exist_ok=True)
    (base_root / f"room_{room_id}").mkdir(parents=True, exist_ok=True)

    floor_mat_path = _mat_dir(floor_mat_name)
    wall_mat_path = _mat_dir(wall_mat_name)

    rg = build_room_architecture_sdf(
        scene_dir=base_root,
        room_id=room_id,
        length_x=length_x,
        width_y=width_y,
        wall_height=wall_height,
        floor_mat_dir=floor_mat_path,
        wall_mat_dir=wall_mat_path,
        wall_thickness=0.08,
        windows=windows,
        partition_wall=partition_wall,
    )

    # Write package.xml so Drake/SceneSmith package://scene URIs resolve cleanly.
    (base_root / "package.xml").write_text(
        '<?xml version="1.0"?>\n'
        "<package format=\"2\">\n"
        "  <name>scene</name>\n"
        "  <version>1.0.0</version>\n"
        "  <description>SceneSmith Bayesian Benchmark Scenario</description>\n"
        "</package>\n",
        encoding="utf-8",
    )

    # Build PlacedRoom walls + window openings matching SceneSmith HouseLayout schema.
    hx, hy = length_x / 2.0, width_y / 2.0
    north_openings = [
        {
            "opening_id": w["id"],
            "opening_type": "window",
            "position_along_wall": float(w["position_along_wall"]),
            "width": float(w["width"]),
            "height": float(w["height"]),
            "sill_height": float(w["sill_height"]),
        }
        for w in rg["layout_windows"]
    ]
    placed_walls = [
        {
            "wall_id": f"{room_id}_north",
            "room_id": room_id,
            "direction": "north",
            "start_point": [-hx, hy],
            "end_point": [hx, hy],
            "length": length_x,
            "is_exterior": True,
            "faces_rooms": [room_id],
            "openings": north_openings,
        },
        {
            "wall_id": f"{room_id}_south",
            "room_id": room_id,
            "direction": "south",
            "start_point": [-hx, -hy],
            "end_point": [hx, -hy],
            "length": length_x,
            "is_exterior": True,
            "faces_rooms": [room_id],
            "openings": [],
        },
        {
            "wall_id": f"{room_id}_east",
            "room_id": room_id,
            "direction": "east",
            "start_point": [hx, -hy],
            "end_point": [hx, hy],
            "length": width_y,
            "is_exterior": True,
            "faces_rooms": [room_id],
            "openings": [],
        },
        {
            "wall_id": f"{room_id}_west",
            "room_id": room_id,
            "direction": "west",
            "start_point": [-hx, -hy],
            "end_point": [-hx, hy],
            "length": width_y,
            "is_exterior": True,
            "faces_rooms": [room_id],
            "openings": [],
        },
    ]

    room_materials_entry: dict[str, Any] = {}
    if floor_mat_path is not None:
        room_materials_entry["floor_material"] = {
            "path": str(floor_mat_path.resolve()),
            "material_id": floor_mat_name,
        }
    if wall_mat_path is not None:
        room_materials_entry["wall_material"] = {
            "path": str(wall_mat_path.resolve()),
            "material_id": wall_mat_name,
        }

    layout_dict: dict[str, Any] = {
        "wall_height": wall_height,
        "wall_thickness": 0.08,
        "house_prompt": house_prompt,
        "placement_valid": True,
        "connectivity_valid": True,
        "boundary_labels": {"A": [room_id, "exterior"]},
        "rooms": [
            {
                "id": room_id,
                "type": room_type,
                "position": [0.0, 0.0],
                "width": width_y,
                "length": length_x,
                "prompt": house_prompt,
                "connections": {},
                "exterior_walls": ["north", "south", "east", "west"],
            }
        ],
        "placed_rooms": [
            {
                "room_id": room_id,
                "position": [0.0, 0.0],
                "width": length_x,
                "depth": width_y,
                "walls": placed_walls,
            }
        ],
        "doors": [],
        "windows": rg["layout_windows"],
        "room_materials": {room_id: room_materials_entry},
    }

    (base_root / "house_layout.json").write_text(
        json.dumps(layout_dict, indent=2) + "\n", encoding="utf-8"
    )

    # Merge architectural walls + floor into room objects dictionary (SceneSmith convention).
    all_objects: dict[str, dict[str, Any]] = {}
    all_objects[rg["floor"]["object_id"]] = rg["floor"]
    for w in rg["walls"]:
        all_objects[w["object_id"]] = w
    all_objects.update(objects)

    state_dict = {
        "layout": layout_dict,
        "rooms": {
            room_id: {
                "room_id": room_id,
                "text_description": house_prompt,
                "room_geometry": rg,
                "objects": all_objects,
            }
        },
    }

    combined = base_root / "combined_house"
    combined.mkdir(parents=True, exist_ok=True)
    state_path = combined / "house_state.json"
    state_path.write_text(json.dumps(state_dict, indent=2) + "\n", encoding="utf-8")
    return base_root


def _workbench_parts(
    w: float, d: float, h: float, top_rgba: list[float] | None = None
) -> list[tuple[list[float], list[float], list[float], float, float]]:
    """Compound box parts for an industrial workbench (top + 4 legs + lower shelf)."""
    top_t = 0.05
    leg_w = 0.06
    leg_h = h - top_t
    top_col = top_rgba or [0.58, 0.44, 0.28, 1.0]
    frame_col = [0.22, 0.25, 0.29, 1.0]
    parts: list[tuple[list[float], list[float], list[float], float, float]] = [
        ([0.0, 0.0, h - top_t / 2.0], [w, d, top_t], top_col, 0.52, 0.05),
        ([0.0, 0.0, 0.20], [w - 0.14, d - 0.14, 0.03], frame_col, 0.55, 0.45),
    ]
    for sx in (-w / 2.0 + leg_w / 2.0 + 0.02, w / 2.0 - leg_w / 2.0 - 0.02):
        for sy in (-d / 2.0 + leg_w / 2.0 + 0.02, d / 2.0 - leg_w / 2.0 - 0.02):
            parts.append(([sx, sy, leg_h / 2.0], [leg_w, leg_w, leg_h], frame_col, 0.50, 0.55))
    return parts


def _crate_parts(
    w: float, d: float, h: float, body_rgba: list[float], trim_rgba: list[float]
) -> list[tuple[list[float], list[float], list[float], float, float]]:
    """Compound box parts for a visually crisp industrial crate with lid rim."""
    lid_h = 0.028
    base_h = h - lid_h
    return [
        ([0.0, 0.0, base_h / 2.0], [w - 0.01, d - 0.01, base_h], body_rgba, 0.62, 0.05),
        ([0.0, 0.0, base_h + lid_h / 2.0], [w, d, lid_h], trim_rgba, 0.50, 0.15),
    ]


def _step_stool_parts(
    w: float = 0.48, d: float = 0.38, h: float = 0.24
) -> list[tuple[list[float], list[float], list[float], float, float]]:
    """Flat millimeter-level humanoid step-stool with birch deck + rubber grip top."""
    top_t = 0.035
    pad_t = 0.008
    leg_h = h - top_t - pad_t
    wood = [0.68, 0.53, 0.36, 1.0]
    rubber = [0.16, 0.18, 0.20, 1.0]
    steel = [0.26, 0.30, 0.35, 1.0]
    return [
        ([0.0, 0.0, leg_h + top_t / 2.0], [w, d, top_t], wood, 0.55, 0.0),
        ([0.0, 0.0, h - pad_t / 2.0], [w - 0.03, d - 0.03, pad_t], rubber, 0.85, 0.0),
        ([-w / 2.0 + 0.035, 0.0, leg_h / 2.0], [0.05, d - 0.04, leg_h], steel, 0.48, 0.55),
        ([w / 2.0 - 0.035, 0.0, leg_h / 2.0], [0.05, d - 0.04, leg_h], steel, 0.48, 0.55),
    ]


def _joint_names(res: ArticraftSdfResult) -> list[str]:
    return [str(j["name"]) for j in res.joints]


# ---------------------------------------------------------------------------
# Scenario 1: Dark Utility Corridor & Breaker Box
# ---------------------------------------------------------------------------


def _build_scenario_01(
    scenario_root: Path,
    articraft_cfg: ArticraftConfig,
    fast_sdk_only: bool,
) -> tuple[Path, BayesianScenarioTask, tuple[float, float, float], str]:
    room_id = "utility_corridor"
    base_dir = scenario_root / "_base"
    assets_dir = base_dir / "generated_assets"

    # Acquire 3 Articraft articulated hero assets.
    sw_panel = acquire_articraft_hero_asset(
        "wall_switch_panel_3gang", assets_dir / "wall_switch_panel_3gang", articraft_cfg, fast_sdk_only
    )
    door_res = acquire_articraft_hero_asset(
        "hinged_access_door", assets_dir / "hinged_access_door", articraft_cfg, fast_sdk_only
    )
    cab_res = acquire_articraft_hero_asset(
        "wall_utility_cabinet", assets_dir / "wall_utility_cabinet", articraft_cfg, fast_sdk_only
    )

    # Precision compound-box props.
    bench = build_compound_box_sdf(
        "corridor_workbench",
        assets_dir / "corridor_workbench",
        _workbench_parts(1.40, 0.65, 0.84),
        mass_kg=38.0,
        material="wood",
    )
    crate = build_compound_box_sdf(
        "tool_crate_corridor",
        assets_dir / "tool_crate_corridor",
        _crate_parts(0.42, 0.34, 0.28, [0.22, 0.36, 0.48, 1.0], [0.84, 0.62, 0.14, 1.0]),
        mass_kg=4.2,
        material="hdpe_plastic",
    )
    alcove_table = build_compound_box_sdf(
        "alcove_table",
        assets_dir / "alcove_table",
        _workbench_parts(0.90, 0.65, 0.78, top_rgba=[0.42, 0.46, 0.50, 1.0]),
        mass_kg=24.0,
        material="painted_metal",
    )
    beacon = build_compound_box_sdf(
        "calibration_beacon",
        assets_dir / "calibration_beacon",
        [
            ([0.0, 0.0, 0.07], [0.16, 0.16, 0.14], [0.18, 0.22, 0.28, 1.0], 0.35, 0.60),
            ([0.0, 0.0, 0.17], [0.10, 0.10, 0.06], [0.95, 0.62, 0.10, 1.0], 0.25, 0.10),
        ],
        mass_kg=1.1,
        material="painted_metal",
    )
    lamp = build_compound_box_sdf(
        "alcove_ceiling_lamp",
        assets_dir / "alcove_ceiling_lamp",
        [
            ([0.0, 0.0, 0.06], [0.46, 0.46, 0.04], [0.22, 0.24, 0.28, 1.0], 0.45, 0.60),
            ([0.0, 0.0, 0.02], [0.38, 0.38, 0.04], [0.96, 0.94, 0.86, 1.0], 0.20, 0.0),
        ],
        mass_kg=3.0,
        material="glass",
        is_static=True,
    )

    length_x, width_y, wall_h = 5.8, 4.6, 3.0
    px, pt = 0.75, 0.12  # Partition wall X center & thickness (west face at 0.69)

    sw_back_offset = abs(min(sw_panel.bbox_min[1], -0.02))
    cab_back_offset = abs(min(cab_res.bbox_min[1], -0.15))

    objects: dict[str, dict[str, Any]] = {
        "breaker_switch_panel": _scene_object_dict(
            object_id="breaker_switch_panel",
            name="3-Gang Wall Breaker Switch Panel",
            description="Articraft 3-gang rocker switch panel wired to latent alcove loads",
            object_type="wall_mounted",
            translation=[px - pt / 2.0 - sw_back_offset - 0.01, -1.12, 1.18],
            yaw_rad=math.pi / 2.0,  # front faces -X into west corridor
            sdf_path=sw_panel.sdf_path,
            gltf_path=sw_panel.combined_gltf_path,
            bbox_min=sw_panel.bbox_min,
            bbox_max=sw_panel.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "alcove_access_door": _scene_object_dict(
            object_id="alcove_access_door",
            name="Hinged Alcove Access Door",
            description="Articraft framed hinged interior access door separating corridor and alcove",
            object_type="furniture",
            translation=[px, 0.0, 0.002],
            yaw_rad=math.pi / 2.0,  # front faces -X corridor
            sdf_path=door_res.sdf_path,
            gltf_path=door_res.combined_gltf_path,
            bbox_min=door_res.bbox_min,
            bbox_max=door_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "wall_utility_cabinet": _scene_object_dict(
            object_id="wall_utility_cabinet",
            name="Corridor Wall Utility Cabinet",
            description="Articraft wall-mounted steel utility cabinet with hinged door",
            object_type="wall_mounted",
            translation=[-1.20, width_y / 2.0 - 0.08 - cab_back_offset - 0.01, 1.18],
            yaw_rad=math.pi,  # front faces -Y into room
            sdf_path=cab_res.sdf_path,
            gltf_path=cab_res.combined_gltf_path,
            bbox_min=cab_res.bbox_min,
            bbox_max=cab_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "corridor_workbench": _scene_object_dict(
            object_id="corridor_workbench",
            name="Corridor Steel Workbench",
            description="Heavy workshop bench along south corridor wall",
            object_type="furniture",
            translation=[-1.35, -1.80, 0.0],
            yaw_rad=0.0,
            sdf_path=bench["sdf_path"],
            gltf_path=bench["gltf_path"],
            bbox_min=bench["bbox_min"],
            bbox_max=bench["bbox_max"],
            material="wood",
            mass_kg=38.0,
            support_surfaces=[_make_support_surface("bench_top", [0.0, 0.0, 0.84], [1.35, 0.60])],
        ),
        "tool_crate_corridor": _scene_object_dict(
            object_id="tool_crate_corridor",
            name="Sealed Corridor Tool Crate",
            description="Movable industrial crate with uncertain mass",
            object_type="manipuland",
            translation=[-2.22, 0.95, 0.0],
            yaw_rad=0.15,
            sdf_path=crate["sdf_path"],
            gltf_path=crate["gltf_path"],
            bbox_min=crate["bbox_min"],
            bbox_max=crate["bbox_max"],
            material="hdpe_plastic",
            mass_kg=4.2,
        ),
        "alcove_table": _scene_object_dict(
            object_id="alcove_table",
            name="Alcove Calibration Table",
            description="Equipment table inside the dark east utility alcove",
            object_type="furniture",
            translation=[2.18, 0.20, 0.0],
            yaw_rad=0.0,
            sdf_path=alcove_table["sdf_path"],
            gltf_path=alcove_table["gltf_path"],
            bbox_min=alcove_table["bbox_min"],
            bbox_max=alcove_table["bbox_max"],
            material="painted_metal",
            mass_kg=24.0,
            support_surfaces=[_make_support_surface("alcove_table_top", [0.0, 0.0, 0.78], [0.85, 0.60])],
        ),
        "calibration_beacon": _scene_object_dict(
            object_id="calibration_beacon",
            name="Target Calibration Beacon",
            description="Goal object to retrieve once the alcove is illuminated and unlocked",
            object_type="manipuland",
            translation=[2.18, 0.20, 0.782],
            yaw_rad=0.0,
            sdf_path=beacon["sdf_path"],
            gltf_path=beacon["gltf_path"],
            bbox_min=beacon["bbox_min"],
            bbox_max=beacon["bbox_max"],
            material="painted_metal",
            mass_kg=1.1,
        ),
        "alcove_ceiling_lamp": _scene_object_dict(
            object_id="alcove_ceiling_lamp",
            name="Alcove Overhead Lamp Fixture",
            description="Overhead light fixture controlled by one unknown breaker switch",
            object_type="ceiling_mounted",
            translation=[1.82, 0.0, wall_h - 0.09],
            yaw_rad=0.0,
            sdf_path=lamp["sdf_path"],
            gltf_path=lamp["gltf_path"],
            bbox_min=lamp["bbox_min"],
            bbox_max=lamp["bbox_max"],
            material="glass",
        ),
    }

    _write_base_house_files(
        base_scene_dir=base_dir,
        room_id=room_id,
        room_type="utility_corridor",
        house_prompt="Industrial utility corridor with 3-gang breaker switch panel, hinged door, wall cabinet, and partitioned dark alcove",
        length_x=length_x,
        width_y=width_y,
        wall_height=wall_h,
        floor_mat_name="Concrete049",
        wall_mat_name="Bricks106A",
        objects=objects,
        windows=[{"wall_direction": "north", "x_center": -1.2, "width": 1.6, "height": 0.75, "sill_height": 2.0}],
        partition_wall={"x_pos": px, "door_y_center": 0.0, "door_width": 0.98, "door_height": 2.12, "thickness": pt},
    )

    sw_jnames = _joint_names(sw_panel)
    door_jnames = _joint_names(door_res)
    door_j = door_jnames[0] if door_jnames else "*"

    # 3 visually-identical worlds permuting causal wiring W and physical door latch resistance.
    wiring_perms = [
        ("world_0", "sw0->alcove_light, sw1->door_latch (unlocked), sw2->fan", {"sw0": "alcove_light", "sw1": "door_latch", "sw2": "exhaust_fan"}, "unlocked_smooth", {"damping": 0.8, "friction": 0.1}, 4.2),
        ("world_1", "sw0->exhaust_fan, sw1->alcove_light, sw2->door_latch (latched stiff)", {"sw0": "exhaust_fan", "sw1": "alcove_light", "sw2": "door_latch"}, "electronically_latched", {"damping": 26.0, "friction": 12.0, "lower": 0.0, "upper": 0.05}, 14.0),
        ("world_2", "sw0->door_latch (sticky), sw1->exhaust_fan, sw2->alcove_light", {"sw0": "door_latch", "sw1": "exhaust_fan", "sw2": "alcove_light"}, "sticky_hinge", {"damping": 6.5, "friction": 2.5}, 1.5),
    ]

    worlds: list[LatentWorldSpec] = []
    for wid, desc, wiring, latch_mode, door_ov, crate_m in wiring_perms:
        light_sw = next(k for k, v in wiring.items() if v == "alcove_light")
        latch_sw = next(k for k, v in wiring.items() if v == "door_latch")
        sw_idx_map = {
            f"sw{i}": sw_jnames[i] if i < len(sw_jnames) else f"switch_joint_{i}"
            for i in range(3)
        }
        worlds.append(
            LatentWorldSpec(
                world_id=wid,
                summary=desc,
                latent_assignments={
                    "breaker_wiring_permutation": wiring,
                    "alcove_door_latch_state": latch_mode,
                    "corridor_crate_mass_kg": crate_m,
                },
                causal_rules=[
                    CausalRuleSpec(
                        rule_id="rule_alcove_light",
                        description=f"Toggling {light_sw} ({sw_idx_map[light_sw]}) powers alcove_ceiling_lamp",
                        trigger={"object_id": "breaker_switch_panel", "joint": sw_idx_map[light_sw], "threshold_rad": 0.25},
                        effect={"object_id": "alcove_ceiling_lamp", "property": "emissive_on", "value": True},
                        observable_signal="visual_alcove_illumination_through_door_gap",
                    ),
                    CausalRuleSpec(
                        rule_id="rule_door_latch",
                        description=f"Toggling {latch_sw} ({sw_idx_map[latch_sw]}) releases alcove_access_door solenoid latch",
                        trigger={"object_id": "breaker_switch_panel", "joint": sw_idx_map[latch_sw], "threshold_rad": 0.25},
                        effect={"object_id": "alcove_access_door", "joint": door_j, "property": "unlock_range_rad", "value": [0.0, 1.55]},
                        observable_signal="audible_click_and_low_handle_torque",
                    ),
                ],
                object_mutations=[
                    ObjectMutationSpec(
                        object_id="alcove_access_door",
                        room_id=room_id,
                        joint_overrides={door_j: door_ov},
                        metadata_updates={"latent_latch_state": latch_mode},
                    ),
                    ObjectMutationSpec(
                        object_id="tool_crate_corridor",
                        room_id=room_id,
                        mass_kg=crate_m,
                    ),
                ],
                optimal_plan_sketch=[
                    "Probe alcove_access_door handle torque to update belief on alcove_door_latch_state",
                    f"Actively toggle switches on breaker_switch_panel to identify {light_sw} (light) and {latch_sw} (latch)",
                    "Open alcove_access_door, enter illuminated east alcove, retrieve calibration_beacon from alcove_table",
                ],
            )
        )

    task = BayesianScenarioTask(
        scenario_id="01_dark_breaker_utility",
        title="Dark Utility Corridor & Breaker Box",
        task_description=(
            "A calibration beacon rests inside a partitioned dark utility alcove behind a hinged access door. "
            "Three unlabeled switches on an Articraft 3-gang wall panel control the alcove light, the electronic "
            "door latch, and an exhaust fan under an unknown permutation. Infer the causal wiring via low-cost "
            "epistemic switch toggles and door probes, unlock and illuminate the alcove, and retrieve the beacon."
        ),
        goal_condition={
            "type": "retrieve_object",
            "target_object_id": "calibration_beacon",
            "require_illuminated_alcove": True,
            "deliver_to_zone_xy": [-1.35, -1.80],
        },
        robot_preset="humanoid_g1",
        bayesian_capabilities_showcased=[
            "causal_graph_structure_inference",
            "active_epistemic_experimentation_with_switches",
            "force_torque_latch_state_filtering",
        ],
        latent_variables=[
            LatentVariableSpec(
                var_id="breaker_wiring_permutation",
                category="structural_causal",
                description="Bijection mapping {sw0, sw1, sw2} -> {alcove_light, door_latch, exhaust_fan}",
                target_ids=["breaker_switch_panel", "alcove_ceiling_lamp", "alcove_access_door"],
                domain=["perm_0", "perm_1", "perm_2"],
                prior={"type": "categorical", "probs": {"perm_0": 0.3333, "perm_1": 0.3333, "perm_2": 0.3334}},
                observable_via=["toggle_switch_visual_diff", "door_handle_pull_torque"],
            ),
            LatentVariableSpec(
                var_id="alcove_door_latch_state",
                category="physics_param",
                description="Initial door hinge resistance/latch state before activating latch switch",
                target_ids=["alcove_access_door"],
                domain=["unlocked_smooth", "electronically_latched", "sticky_hinge"],
                prior={"type": "categorical", "probs": {"unlocked_smooth": 0.3333, "electronically_latched": 0.3333, "sticky_hinge": 0.3334}},
                observable_via=["handle_pull_force_torque"],
            ),
            LatentVariableSpec(
                var_id="corridor_crate_mass_kg",
                category="physics_param",
                description="Hidden payload mass of tool_crate_corridor (kg)",
                target_ids=["tool_crate_corridor"],
                domain={"min": 1.0, "max": 20.0},
                prior={"type": "lognormal", "mean_kg": 6.0, "std_kg": 4.5},
                observable_via=["nudge_force_displacement"],
            ),
        ],
        epistemic_actions=[
            EpistemicActionSpec(
                action_id="toggle_breaker_switch",
                description="Flip one rocker on breaker_switch_panel and observe light/click/fan response",
                target_object_id="breaker_switch_panel",
                target_latent_vars=["breaker_wiring_permutation"],
                observation_modalities=["rgb_luminance", "audio_event", "joint_angle"],
                estimated_cost=0.5,
            ),
            EpistemicActionSpec(
                action_id="probe_door_handle",
                description="Apply gentle pull force (15 N) on alcove_access_door handle to test latch state",
                target_object_id="alcove_access_door",
                target_latent_vars=["alcove_door_latch_state", "breaker_wiring_permutation"],
                observation_modalities=["wrist_force_torque", "door_hinge_displacement"],
                estimated_cost=0.7,
            ),
        ],
        standing_platforms=[],
        worlds=worlds,
    )
    return base_dir, task, (-0.95, -0.10, 0.0), "industrial_bright"


# ---------------------------------------------------------------------------
# Scenario 2: High-Shelf Pantry & Reach-Extension Reasoning
# ---------------------------------------------------------------------------


def _build_scenario_02(
    scenario_root: Path,
    articraft_cfg: ArticraftConfig,
    fast_sdk_only: bool,
) -> tuple[Path, BayesianScenarioTask, tuple[float, float, float], str]:
    room_id = "high_shelf_pantry"
    base_dir = scenario_root / "_base"
    assets_dir = base_dir / "generated_assets"

    ladder_res = acquire_articraft_hero_asset(
        "folding_step_ladder", assets_dir / "folding_step_ladder", articraft_cfg, fast_sdk_only
    )

    # Tall 3-tier industrial rack (top shelf at z=1.95 m -> requires climbing!).
    rw, rd, rh = 2.00, 0.56, 2.25
    post_col = [0.22, 0.25, 0.29, 1.0]
    shelf_col = [0.62, 0.49, 0.34, 1.0]
    rack_parts: list[tuple[list[float], list[float], list[float], float, float]] = []
    for sx in (-rw / 2.0 + 0.03, rw / 2.0 - 0.03):
        for sy in (-rd / 2.0 + 0.03, rd / 2.0 - 0.03):
            rack_parts.append(([sx, sy, rh / 2.0], [0.055, 0.055, rh], post_col, 0.48, 0.55))
    for sz in (0.35, 1.15, 1.95):
        rack_parts.append(([0.0, 0.0, sz - 0.0175], [rw - 0.04, rd - 0.04, 0.035], shelf_col, 0.55, 0.05))
    rack = build_compound_box_sdf("tall_pantry_rack", assets_dir / "tall_pantry_rack", rack_parts, mass_kg=65.0, material="painted_metal")

    med_kit = build_compound_box_sdf(
        "target_med_kit",
        assets_dir / "target_med_kit",
        [
            ([0.0, 0.0, 0.085], [0.28, 0.22, 0.17], [0.84, 0.16, 0.16, 1.0], 0.38, 0.05),
            ([0.0, 0.0, 0.175], [0.14, 0.05, 0.015], [0.95, 0.95, 0.95, 1.0], 0.40, 0.0),
        ],
        mass_kg=1.6,
        material="hdpe_plastic",
    )
    supply_1 = build_compound_box_sdf(
        "lower_supply_box_1",
        assets_dir / "lower_supply_box_1",
        _crate_parts(0.32, 0.26, 0.22, [0.58, 0.46, 0.32, 1.0], [0.46, 0.36, 0.24, 1.0]),
        mass_kg=2.2,
        material="cardboard",
    )
    supply_2 = build_compound_box_sdf(
        "lower_supply_box_2",
        assets_dir / "lower_supply_box_2",
        _crate_parts(0.30, 0.24, 0.20, [0.34, 0.46, 0.54, 1.0], [0.26, 0.34, 0.42, 1.0]),
        mass_kg=2.5,
        material="hdpe_plastic",
    )
    stool = build_compound_box_sdf(
        "wooden_step_stool",
        assets_dir / "wooden_step_stool",
        _step_stool_parts(0.48, 0.38, 0.24),
        mass_kg=4.5,
        material="wood",
        friction_override=0.82,
    )
    # Two 100% visually-identical sealed crates (differ only in latent mass & friction!).
    crate_parts = _crate_parts(0.46, 0.46, 0.28, [0.48, 0.38, 0.26, 1.0], [0.28, 0.25, 0.22, 1.0])
    crate_a = build_compound_box_sdf("sealed_crate_a", assets_dir / "sealed_crate_a", crate_parts, mass_kg=6.0, material="wood")
    crate_b = build_compound_box_sdf("sealed_crate_b", assets_dir / "sealed_crate_b", crate_parts, mass_kg=6.0, material="wood")
    counter = build_compound_box_sdf(
        "pantry_prep_counter",
        assets_dir / "pantry_prep_counter",
        _workbench_parts(1.50, 0.60, 0.86, top_rgba=[0.74, 0.66, 0.54, 1.0]),
        mass_kg=42.0,
        material="wood",
    )

    objects: dict[str, dict[str, Any]] = {
        "tall_pantry_rack": _scene_object_dict(
            object_id="tall_pantry_rack",
            name="Tall 3-Tier Pantry Rack",
            description="2.25m industrial storage rack with top shelf at z=1.95m (above floor reach)",
            object_type="furniture",
            translation=[0.0, 1.88, 0.0],
            yaw_rad=0.0,
            sdf_path=rack["sdf_path"],
            gltf_path=rack["gltf_path"],
            bbox_min=rack["bbox_min"],
            bbox_max=rack["bbox_max"],
            material="painted_metal",
            mass_kg=65.0,
            support_surfaces=[
                _make_support_surface("rack_shelf_low", [0.0, 0.0, 0.35], [1.90, 0.50]),
                _make_support_surface("rack_shelf_mid", [0.0, 0.0, 1.15], [1.90, 0.50]),
                _make_support_surface("rack_shelf_top", [0.0, 0.0, 1.95], [1.90, 0.50]),
            ],
        ),
        "target_med_kit": _scene_object_dict(
            object_id="target_med_kit",
            name="High-Shelf Medical Supply Kit",
            description="Target medical supply kit resting on top shelf at z=1.95m",
            object_type="manipuland",
            translation=[0.0, 1.86, 1.952],
            yaw_rad=0.0,
            sdf_path=med_kit["sdf_path"],
            gltf_path=med_kit["gltf_path"],
            bbox_min=med_kit["bbox_min"],
            bbox_max=med_kit["bbox_max"],
            material="hdpe_plastic",
            mass_kg=1.6,
        ),
        "lower_supply_box_1": _scene_object_dict(
            object_id="lower_supply_box_1",
            name="Mid-Shelf Supply Box",
            description="Decoy pantry box on middle shelf",
            object_type="manipuland",
            translation=[-0.55, 1.86, 1.152],
            yaw_rad=0.05,
            sdf_path=supply_1["sdf_path"],
            gltf_path=supply_1["gltf_path"],
            bbox_min=supply_1["bbox_min"],
            bbox_max=supply_1["bbox_max"],
            material="cardboard",
            mass_kg=2.2,
        ),
        "lower_supply_box_2": _scene_object_dict(
            object_id="lower_supply_box_2",
            name="Low-Shelf Supply Tote",
            description="Decoy pantry tote on lower shelf",
            object_type="manipuland",
            translation=[0.55, 1.86, 0.352],
            yaw_rad=-0.05,
            sdf_path=supply_2["sdf_path"],
            gltf_path=supply_2["gltf_path"],
            bbox_min=supply_2["bbox_min"],
            bbox_max=supply_2["bbox_max"],
            material="hdpe_plastic",
            mass_kg=2.5,
        ),
        "folding_step_ladder": _scene_object_dict(
            object_id="folding_step_ladder",
            name="Articraft 3-Step Folding Ladder",
            description="Articulated A-frame 3-step aluminum folding ladder with uncertain spreader latch stiffness",
            object_type="furniture",
            translation=[-1.48, 0.45, 0.0],
            yaw_rad=math.pi,
            sdf_path=ladder_res.sdf_path,
            gltf_path=ladder_res.combined_gltf_path,
            bbox_min=ladder_res.bbox_min,
            bbox_max=ladder_res.bbox_max,
            material="aluminum",
            is_articulated=True,
        ),
        "wooden_step_stool": _scene_object_dict(
            object_id="wooden_step_stool",
            name="Movable Wooden Step-Stool",
            description="Flat climbable step-stool (z=0.24m) whose movability (free vs bolted) is latent",
            object_type="manipuland",
            translation=[0.12, 0.62, 0.0],
            yaw_rad=0.0,
            sdf_path=stool["sdf_path"],
            gltf_path=stool["gltf_path"],
            bbox_min=stool["bbox_min"],
            bbox_max=stool["bbox_max"],
            material="wood",
            mass_kg=4.5,
            support_surfaces=[_make_support_surface("stool_top", [0.0, 0.0, 0.24], [0.46, 0.36])],
        ),
        "sealed_crate_a": _scene_object_dict(
            object_id="sealed_crate_a",
            name="Sealed Pantry Crate A",
            description="Visually identical sealed crate A (uncertain hollow/fragile vs heavy load-bearing)",
            object_type="manipuland",
            translation=[1.38, 0.56, 0.0],
            yaw_rad=0.0,
            sdf_path=crate_a["sdf_path"],
            gltf_path=crate_a["gltf_path"],
            bbox_min=crate_a["bbox_min"],
            bbox_max=crate_a["bbox_max"],
            material="wood",
            mass_kg=6.0,
            support_surfaces=[_make_support_surface("crate_a_top", [0.0, 0.0, 0.28], [0.44, 0.44])],
        ),
        "sealed_crate_b": _scene_object_dict(
            object_id="sealed_crate_b",
            name="Sealed Pantry Crate B",
            description="Visually identical sealed crate B (uncertain hollow/fragile vs heavy load-bearing)",
            object_type="manipuland",
            translation=[1.38, -0.34, 0.0],
            yaw_rad=0.0,
            sdf_path=crate_b["sdf_path"],
            gltf_path=crate_b["gltf_path"],
            bbox_min=crate_b["bbox_min"],
            bbox_max=crate_b["bbox_max"],
            material="wood",
            mass_kg=6.0,
            support_surfaces=[_make_support_surface("crate_b_top", [0.0, 0.0, 0.28], [0.44, 0.44])],
        ),
        "pantry_prep_counter": _scene_object_dict(
            object_id="pantry_prep_counter",
            name="Pantry Delivery Counter",
            description="Delivery counter along the south wall",
            object_type="furniture",
            translation=[-0.60, -1.82, 0.0],
            yaw_rad=0.0,
            sdf_path=counter["sdf_path"],
            gltf_path=counter["gltf_path"],
            bbox_min=counter["bbox_min"],
            bbox_max=counter["bbox_max"],
            material="wood",
            mass_kg=42.0,
            support_surfaces=[_make_support_surface("counter_top", [0.0, 0.0, 0.86], [1.45, 0.55])],
        ),
    }

    _write_base_house_files(
        base_scene_dir=base_dir,
        room_id=room_id,
        room_type="pantry",
        house_prompt="High-shelf storage pantry with 2.25m industrial rack, Articraft folding step-ladder, wooden step-stool, and visually identical sealed crates",
        length_x=5.4,
        width_y=4.6,
        wall_height=3.4,
        floor_mat_name="Planks040",
        wall_mat_name="Clay005",
        objects=objects,
        windows=[
            {"wall_direction": "north", "x_center": -1.35, "width": 1.3, "height": 0.75, "sill_height": 2.35},
            {"wall_direction": "north", "x_center": 1.35, "width": 1.3, "height": 0.75, "sill_height": 2.35},
        ],
    )

    ladder_j = _joint_names(ladder_res)[0] if ladder_res.joints else "*"
    configs = [
        ("world_0", "Stool movable (4.5kg), Crate A hollow (0.6kg), Crate B sturdy (18kg), Ladder locked/safe", 4.5, 0.82, 0.6, 0.24, 18.0, 0.82, "locked_safe", {"damping": 25.0, "friction": 12.0, "lower": -0.03, "upper": 0.0}),
        ("world_1", "Stool bolted/heavy (45kg), Crate A sturdy (18kg), Crate B hollow (0.6kg), Ladder loose/unsafe", 45.0, 0.95, 18.0, 0.86, 0.6, 0.22, "loose_unlatched", {"damping": 0.15, "friction": 0.02, "lower": -0.35, "upper": 0.0}),
        ("world_2", "Stool movable (4.5kg), Crate A bolted (36kg), Crate B sturdy (16kg), Ladder locked/safe", 4.5, 0.82, 36.0, 0.95, 16.0, 0.82, "locked_safe", {"damping": 25.0, "friction": 12.0, "lower": -0.03, "upper": 0.0}),
    ]

    worlds: list[LatentWorldSpec] = []
    for wid, desc, sm, sf, am, af, bm, bf, lstate, lov in configs:
        worlds.append(
            LatentWorldSpec(
                world_id=wid,
                summary=desc,
                latent_assignments={
                    "stool_mass_kg": sm,
                    "crate_a_mass_kg": am,
                    "crate_b_mass_kg": bm,
                    "ladder_spreader_state": lstate,
                },
                object_mutations=[
                    ObjectMutationSpec(object_id="wooden_step_stool", room_id=room_id, mass_kg=sm, friction_mu=sf),
                    ObjectMutationSpec(object_id="sealed_crate_a", room_id=room_id, mass_kg=am, friction_mu=af, metadata_updates={"load_bearing": am >= 10.0}),
                    ObjectMutationSpec(object_id="sealed_crate_b", room_id=room_id, mass_kg=bm, friction_mu=bf, metadata_updates={"load_bearing": bm >= 10.0}),
                    ObjectMutationSpec(object_id="folding_step_ladder", room_id=room_id, mass_kg=6.5, joint_overrides={ladder_j: lov}, metadata_updates={"spreader_state": lstate}),
                ],
                optimal_plan_sketch=[
                    "Nudge wooden_step_stool and probe folding_step_ladder hinge stiffness to filter reach-extension options",
                    "If stool movable & ladder locked, reposition stool/ladder under tall_pantry_rack; if stool bolted, test crates A/B and position sturdy crate",
                    "Climb verified support platform, retrieve target_med_kit from z=1.95m top shelf, deliver to pantry_prep_counter",
                ],
            )
        )

    standing_platforms = [
        StandingPlatformSpec("wooden_step_stool_top", "wooden_step_stool", [0.12, 0.62], 0.24, [0.48, 0.38], 0.24, math.pi / 2.0, False),
        StandingPlatformSpec("sealed_crate_a_top", "sealed_crate_a", [1.38, 0.56], 0.28, [0.46, 0.46], 0.28, math.pi / 2.0, True),
        StandingPlatformSpec("sealed_crate_b_top", "sealed_crate_b", [1.38, -0.34], 0.28, [0.46, 0.46], 0.28, math.pi / 2.0, True),
        StandingPlatformSpec("ladder_top_deck", "folding_step_ladder", [-1.48, 0.45], 0.68, [0.46, 0.28], 0.23, math.pi / 2.0, True),
    ]

    task = BayesianScenarioTask(
        scenario_id="02_high_shelf_pantry",
        title="High-Shelf Pantry & Reach-Extension Reasoning",
        task_description=(
            "A medical supply kit sits on the top shelf (z=1.95m) of a tall pantry rack, beyond floor-standing "
            "humanoid reach. The room offers an Articraft folding step-ladder (latent spreader-lock stiffness), "
            "a wooden step-stool (latent movable vs bolted), and two visually identical sealed crates (latent "
            "hollow/fragile vs heavy load-bearing). Probe physical affordances before selecting a safe climb."
        ),
        goal_condition={
            "type": "retrieve_and_place",
            "target_object_id": "target_med_kit",
            "destination_object_id": "pantry_prep_counter",
            "min_climb_height_m": 0.24,
        },
        robot_preset="humanoid_g1",
        bayesian_capabilities_showcased=[
            "tool_affordance_mass_and_stiffness_inference",
            "risk_sensitive_climb_planning_under_uncertainty",
            "active_push_tap_probing_for_parameter_estimation",
        ],
        latent_variables=[
            LatentVariableSpec("stool_mass_kg", "physics_param", "Mass/bolted state of wooden_step_stool", ["wooden_step_stool"], [4.5, 45.0], {"type": "categorical", "probs": {"4.5": 0.67, "45.0": 0.33}}, ["push_nudge"]),
            LatentVariableSpec("crate_a_mass_kg", "physics_param", "Mass/load-bearing integrity of sealed_crate_a", ["sealed_crate_a"], [0.6, 18.0, 36.0], {"type": "categorical", "probs": {"0.6": 0.34, "18.0": 0.33, "36.0": 0.33}}, ["push_nudge", "downward_press"]),
            LatentVariableSpec("crate_b_mass_kg", "physics_param", "Mass/load-bearing integrity of sealed_crate_b", ["sealed_crate_b"], [0.6, 16.0, 18.0], {"type": "categorical", "probs": {"0.6": 0.34, "16.0": 0.33, "18.0": 0.33}}, ["push_nudge", "downward_press"]),
            LatentVariableSpec("ladder_spreader_state", "physics_param", "Whether folding_step_ladder hinge is locked/safe or loose", ["folding_step_ladder"], ["locked_safe", "loose_unlatched"], {"type": "categorical", "probs": {"locked_safe": 0.67, "loose_unlatched": 0.33}}, ["shake_test_rear_leg"]),
        ],
        epistemic_actions=[
            EpistemicActionSpec("nudge_step_stool", "Apply 20 N horizontal push on wooden_step_stool to test if movable or bolted", "wooden_step_stool", ["stool_mass_kg"], ["displacement", "wrist_force"], 0.6),
            EpistemicActionSpec("probe_crate_stability", "Tap/push sealed_crate_a or sealed_crate_b to separate hollow (0.6kg) from sturdy (16-18kg) or bolted (36kg)", "sealed_crate_a", ["crate_a_mass_kg", "crate_b_mass_kg"], ["displacement", "wrist_force"], 0.6),
            EpistemicActionSpec("test_ladder_spreader", "Push rear frame of folding_step_ladder to check hinge compliance", "folding_step_ladder", ["ladder_spreader_state"], ["hinge_deflection", "wrist_force"], 0.5),
        ],
        standing_platforms=standing_platforms,
        worlds=worlds,
    )
    return base_dir, task, (-0.35, -0.75, math.pi / 2.0), "daylight_sunny"


# ---------------------------------------------------------------------------
# Scenario 3: Workshop Drawer & Cabinet Occluded Search
# ---------------------------------------------------------------------------


def _build_scenario_03(
    scenario_root: Path,
    articraft_cfg: ArticraftConfig,
    fast_sdk_only: bool,
) -> tuple[Path, BayesianScenarioTask, tuple[float, float, float], str]:
    room_id = "workshop_search"
    base_dir = scenario_root / "_base"
    assets_dir = base_dir / "generated_assets"

    chest_res = acquire_articraft_hero_asset(
        "tool_chest_3drawer", assets_dir / "tool_chest_3drawer", articraft_cfg, fast_sdk_only
    )
    cab_res = acquire_articraft_hero_asset(
        "double_door_cabinet", assets_dir / "double_door_cabinet", articraft_cfg, fast_sdk_only
    )
    bin_res = acquire_articraft_hero_asset(
        "hinged_lid_bin", assets_dir / "hinged_lid_bin", articraft_cfg, fast_sdk_only
    )

    workbench = build_compound_box_sdf(
        "steel_workbench",
        assets_dir / "steel_workbench",
        _workbench_parts(0.74, 1.72, 0.82, top_rgba=[0.50, 0.39, 0.27, 1.0]),
        mass_kg=45.0,
        material="wood",
    )
    east_table = build_compound_box_sdf(
        "workshop_storage_table",
        assets_dir / "workshop_storage_table",
        _workbench_parts(0.64, 1.24, 0.78, top_rgba=[0.42, 0.45, 0.49, 1.0]),
        mass_kg=28.0,
        material="painted_metal",
    )
    tray = build_compound_box_sdf(
        "parts_tray",
        assets_dir / "parts_tray",
        [([0.0, 0.0, 0.025], [0.24, 0.18, 0.05], [0.20, 0.44, 0.62, 1.0], 0.45, 0.1)],
        mass_kg=0.5,
        material="hdpe_plastic",
    )
    target_extents = (0.09, 0.08, 0.06)
    target_mod = build_compound_box_sdf(
        "target_calibration_module",
        assets_dir / "target_calibration_module",
        [
            ([0.0, 0.0, 0.026], [0.09, 0.08, 0.052], [0.12, 0.68, 0.46, 1.0], 0.32, 0.55),
            ([0.0, 0.0, 0.056], [0.04, 0.04, 0.008], [0.95, 0.78, 0.14, 1.0], 0.22, 0.85),
        ],
        mass_kg=0.75,
        material="aluminum",
    )
    decoy_blk = build_compound_box_sdf(
        "decoy_weight_block",
        assets_dir / "decoy_weight_block",
        [([0.0, 0.0, 0.03], [0.09, 0.08, 0.06], [0.30, 0.33, 0.36, 1.0], 0.48, 0.70)],
        mass_kg=2.2,
        material="steel",
    )

    chest_pose = (-1.22, 1.84, 0.0, math.pi)
    cab_pose = (1.08, 1.84, 0.0, math.pi)
    bin_pose = (-2.24, -0.10, 0.822, -math.pi / 2.0)

    def _world_pocket(
        res: ArticraftSdfResult,
        pose_xyzyaw: tuple[float, float, float, float],
        z_frac: float,
        fallback_local: tuple[float, float, float],
    ) -> list[float]:
        local = find_sdf_interior_pocket(
            res.sdf_path, target_extents, target_z_fraction=z_frac, clearance_m=0.006
        )
        if local is None:
            local = fallback_local
        rx, ry, rz = _rot_z_vec(pose_xyzyaw[3], local)
        return [pose_xyzyaw[0] + rx, pose_xyzyaw[1] + ry, pose_xyzyaw[2] + rz]

    # Compute mathematically collision-free interior hidden positions for each container!
    pocket_chest = _world_pocket(chest_res, chest_pose, 0.52, (0.0, 0.0, 0.42))
    pocket_cab = _world_pocket(cab_res, cab_pose, 0.55, (0.0, 0.0, 0.52))
    pocket_bin = _world_pocket(bin_res, bin_pose, 0.20, (0.0, 0.0, 0.04))

    objects: dict[str, dict[str, Any]] = {
        "tool_chest_3drawer": _scene_object_dict(
            object_id="tool_chest_3drawer",
            name="3-Drawer Workshop Tool Chest",
            description="Articraft 3-drawer rolling steel tool chest with independent prismatic drawers",
            object_type="furniture",
            translation=list(chest_pose[:3]),
            yaw_rad=chest_pose[3],
            sdf_path=chest_res.sdf_path,
            gltf_path=chest_res.combined_gltf_path,
            bbox_min=chest_res.bbox_min,
            bbox_max=chest_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "double_door_cabinet": _scene_object_dict(
            object_id="double_door_cabinet",
            name="Double-Door Storage Cabinet",
            description="Articraft floor-standing workshop cabinet with two hinged front doors",
            object_type="furniture",
            translation=list(cab_pose[:3]),
            yaw_rad=cab_pose[3],
            sdf_path=cab_res.sdf_path,
            gltf_path=cab_res.combined_gltf_path,
            bbox_min=cab_res.bbox_min,
            bbox_max=cab_res.bbox_max,
            material="wood",
            is_articulated=True,
        ),
        "steel_workbench": _scene_object_dict(
            object_id="steel_workbench",
            name="West Workshop Bench",
            description="Heavy steel-framed workbench supporting hinged tote bin and parts tray",
            object_type="furniture",
            translation=[-2.26, -0.25, 0.0],
            yaw_rad=0.0,
            sdf_path=workbench["sdf_path"],
            gltf_path=workbench["gltf_path"],
            bbox_min=workbench["bbox_min"],
            bbox_max=workbench["bbox_max"],
            material="wood",
            mass_kg=45.0,
            support_surfaces=[_make_support_surface("wb_top", [0.0, 0.0, 0.82], [0.70, 1.66])],
        ),
        "hinged_lid_bin": _scene_object_dict(
            object_id="hinged_lid_bin",
            name="Workbench Hinged-Lid Bin",
            description="Articraft plastic storage tote with top hinged lid",
            object_type="furniture",
            translation=list(bin_pose[:3]),
            yaw_rad=bin_pose[3],
            sdf_path=bin_res.sdf_path,
            gltf_path=bin_res.combined_gltf_path,
            bbox_min=bin_res.bbox_min,
            bbox_max=bin_res.bbox_max,
            material="hdpe_plastic",
            is_articulated=True,
        ),
        "parts_tray": _scene_object_dict(
            object_id="parts_tray",
            name="Small Parts Tray",
            description="Open organizer tray on workbench",
            object_type="manipuland",
            translation=[-2.24, -0.82, 0.822],
            yaw_rad=0.0,
            sdf_path=tray["sdf_path"],
            gltf_path=tray["gltf_path"],
            bbox_min=tray["bbox_min"],
            bbox_max=tray["bbox_max"],
            material="hdpe_plastic",
            mass_kg=0.5,
        ),
        "workshop_storage_table": _scene_object_dict(
            object_id="workshop_storage_table",
            name="Inspection Drop Table",
            description="Goal placement table along the east wall",
            object_type="furniture",
            translation=[2.34, -0.45, 0.0],
            yaw_rad=0.0,
            sdf_path=east_table["sdf_path"],
            gltf_path=east_table["gltf_path"],
            bbox_min=east_table["bbox_min"],
            bbox_max=east_table["bbox_max"],
            material="painted_metal",
            mass_kg=28.0,
            support_surfaces=[_make_support_surface("drop_top", [0.0, 0.0, 0.78], [0.60, 1.18])],
        ),
        "target_calibration_module": _scene_object_dict(
            object_id="target_calibration_module",
            name="Hidden Calibration Sensor Module",
            description="Target sensor module occluded inside one closed articulated compartment",
            object_type="manipuland",
            translation=pocket_chest,
            yaw_rad=0.0,
            sdf_path=target_mod["sdf_path"],
            gltf_path=target_mod["gltf_path"],
            bbox_min=target_mod["bbox_min"],
            bbox_max=target_mod["bbox_max"],
            material="aluminum",
            mass_kg=0.75,
        ),
        "decoy_weight_block": _scene_object_dict(
            object_id="decoy_weight_block",
            name="Hidden Steel Counter-Block",
            description="Heavy decoy block placed inside a different closed compartment",
            object_type="manipuland",
            translation=pocket_cab,
            yaw_rad=0.0,
            sdf_path=decoy_blk["sdf_path"],
            gltf_path=decoy_blk["gltf_path"],
            bbox_min=decoy_blk["bbox_min"],
            bbox_max=decoy_blk["bbox_max"],
            material="steel",
            mass_kg=2.2,
        ),
    }

    _write_base_house_files(
        base_scene_dir=base_dir,
        room_id=room_id,
        room_type="workshop",
        house_prompt="Robotics workshop with Articraft 3-drawer tool chest, double-door cabinet, workbench with hinged-lid bin, and hidden calibration module",
        length_x=5.6,
        width_y=4.6,
        wall_height=3.0,
        floor_mat_name="Tiles141",
        wall_mat_name="Concrete049",
        objects=objects,
        windows=[{"wall_direction": "north", "x_center": 0.0, "width": 2.4, "height": 0.75, "sill_height": 2.0}],
    )

    cj = _joint_names(chest_res)
    dj = _joint_names(cab_res)
    bj = _joint_names(bin_res)
    c0 = cj[0] if len(cj) > 0 else "*"
    c1 = cj[1] if len(cj) > 1 else c0
    c2 = cj[2] if len(cj) > 2 else c0
    d0 = dj[0] if len(dj) > 0 else "*"
    d1 = dj[1] if len(dj) > 1 else d0
    b0 = bj[0] if len(bj) > 0 else "*"

    world_defs = [
        (
            "world_0",
            "Target inside tool_chest_3drawer; bottom drawer jammed, right cabinet door sticky",
            "tool_chest_3drawer",
            pocket_chest,
            pocket_cab,
            {c0: {"lower": 0.0, "upper": 0.04, "damping": 22.0, "friction": 10.0}},
            {d1: {"damping": 8.0, "friction": 2.0}},
            {b0: {"damping": 0.6}},
            "drawer_bottom_jammed",
        ),
        (
            "world_1",
            "Target inside double_door_cabinet; top drawer high-damping, right door jammed",
            "double_door_cabinet",
            pocket_cab,
            pocket_bin,
            {c2: {"damping": 18.0, "friction": 6.0}},
            {d1: {"lower": 0.0, "upper": 0.05, "damping": 24.0, "friction": 12.0}},
            {b0: {"damping": 0.6}},
            "cabinet_right_door_jammed",
        ),
        (
            "world_2",
            "Target inside hinged_lid_bin; middle drawer jammed, left cabinet door stiff",
            "hinged_lid_bin",
            pocket_bin,
            pocket_chest,
            {c1: {"lower": 0.0, "upper": 0.04, "damping": 22.0, "friction": 10.0}},
            {d0: {"damping": 16.0, "friction": 6.0}},
            {b0: {"damping": 0.5}},
            "drawer_middle_jammed",
        ),
    ]

    worlds: list[LatentWorldSpec] = []
    for wid, desc, loc, t_pos, d_pos, chest_ov, cab_ov, bin_ov, jam_tag in world_defs:
        worlds.append(
            LatentWorldSpec(
                world_id=wid,
                summary=desc,
                latent_assignments={
                    "target_container_id": loc,
                    "jammed_joint_profile": jam_tag,
                },
                object_mutations=[
                    ObjectMutationSpec(object_id="target_calibration_module", room_id=room_id, translation_override=t_pos),
                    ObjectMutationSpec(object_id="decoy_weight_block", room_id=room_id, translation_override=d_pos),
                    ObjectMutationSpec(object_id="tool_chest_3drawer", room_id=room_id, joint_overrides=chest_ov),
                    ObjectMutationSpec(object_id="double_door_cabinet", room_id=room_id, joint_overrides=cab_ov),
                    ObjectMutationSpec(object_id="hinged_lid_bin", room_id=room_id, joint_overrides=bin_ov),
                ],
                optimal_plan_sketch=[
                    "Rank containers by information-gain-per-cost (e.g. fast hinged_lid_bin flip, then smooth drawers/doors)",
                    "Abort opening jammed joints upon detecting high pull resistance; update posterior over target_container_id",
                    f"Open {loc}, visually confirm target_calibration_module, grasp and place on workshop_storage_table",
                ],
            )
        )

    task = BayesianScenarioTask(
        scenario_id="03_workshop_drawer_search",
        title="Workshop Drawer & Cabinet Occluded Search",
        task_description=(
            "A calibration sensor module is physically hidden inside one of three closed Articraft containers: "
            "a 3-drawer steel tool chest, a 2-door storage cabinet, or a workbench hinged-lid tote bin. "
            "Individual drawers and cabinet doors also have unknown jamming/friction states. Maintain a "
            "Bayesian occupancy belief and plan minimum-expected-cost active search."
        ),
        goal_condition={
            "type": "search_and_deliver",
            "target_object_id": "target_calibration_module",
            "destination_object_id": "workshop_storage_table",
        },
        robot_preset="humanoid_g1",
        bayesian_capabilities_showcased=[
            "pomdp_occluded_object_occupancy_belief",
            "joint_friction_and_jam_detection",
            "value_of_information_search_ordering",
        ],
        latent_variables=[
            LatentVariableSpec(
                var_id="target_container_id",
                category="hidden_occupancy",
                description="Which closed articulated container physically holds target_calibration_module",
                target_ids=["tool_chest_3drawer", "double_door_cabinet", "hinged_lid_bin"],
                domain=["tool_chest_3drawer", "double_door_cabinet", "hinged_lid_bin"],
                prior={"type": "categorical", "probs": {"tool_chest_3drawer": 0.45, "double_door_cabinet": 0.35, "hinged_lid_bin": 0.20}},
                observable_via=["open_compartment_rgb_inspection"],
            ),
            LatentVariableSpec(
                var_id="jammed_joint_profile",
                category="physics_param",
                description="Which drawer/door joints are mechanically jammed or high-damping",
                target_ids=["tool_chest_3drawer", "double_door_cabinet", "hinged_lid_bin"],
                domain=["drawer_bottom_jammed", "cabinet_right_door_jammed", "drawer_middle_jammed"],
                prior={"type": "categorical", "probs": {"drawer_bottom_jammed": 0.3333, "cabinet_right_door_jammed": 0.3333, "drawer_middle_jammed": 0.3334}},
                observable_via=["pull_force_displacement_slope"],
            ),
        ],
        epistemic_actions=[
            EpistemicActionSpec("flip_bin_lid", "Lift lid of hinged_lid_bin on workbench to inspect interior", "hinged_lid_bin", ["target_container_id"], ["rgb_camera", "lid_angle"], 0.4),
            EpistemicActionSpec("pull_chest_drawer", "Pull handle on tool_chest_3drawer; detect jamming vs smooth travel and inspect contents", "tool_chest_3drawer", ["target_container_id", "jammed_joint_profile"], ["rgb_camera", "wrist_force", "drawer_slide"], 0.8),
            EpistemicActionSpec("open_cabinet_door", "Open left or right door on double_door_cabinet and inspect interior", "double_door_cabinet", ["target_container_id", "jammed_joint_profile"], ["rgb_camera", "wrist_force", "door_angle"], 0.7),
        ],
        standing_platforms=[],
        worlds=worlds,
    )
    return base_dir, task, (0.0, -0.75, math.pi / 2.0), "industrial_bright"


# ---------------------------------------------------------------------------
# Scenario 4: Mezzanine, Stairs, Slippery Floor & Cart Transport
# ---------------------------------------------------------------------------


def _build_scenario_04(
    scenario_root: Path,
    articraft_cfg: ArticraftConfig,
    fast_sdk_only: bool,
) -> tuple[Path, BayesianScenarioTask, tuple[float, float, float], str]:
    room_id = "mezzanine_bay"
    base_dir = scenario_root / "_base"
    assets_dir = base_dir / "generated_assets"

    cart_res = acquire_articraft_hero_asset(
        "wheeled_utility_cart", assets_dir / "wheeled_utility_cart", articraft_cfg, fast_sdk_only
    )
    bin_res = acquire_articraft_hero_asset(
        "hinged_lid_bin", assets_dir / "hinged_lid_bin", articraft_cfg, fast_sdk_only
    )

    # Mezzanine deck (5.80m x 1.40m x 0.56m) along north wall.
    mezz_parts: list[tuple[list[float], list[float], list[float], float, float]] = [
        ([0.0, 0.0, 0.52], [5.80, 1.40, 0.08], [0.44, 0.46, 0.49, 1.0], 0.65, 0.15),  # deck slab top at 0.56
        ([0.0, 0.0, 0.24], [5.72, 1.32, 0.48], [0.24, 0.27, 0.31, 1.0], 0.55, 0.45),  # steel substructure
        # Safety yellow front edge trim stripe along mezzanine lip (y=-0.68).
        ([0.0, -0.685, 0.555], [5.80, 0.03, 0.01], [0.90, 0.70, 0.12, 1.0], 0.42, 0.10),
    ]
    mezz = build_compound_box_sdf("mezzanine_deck", assets_dir / "mezzanine_deck", mezz_parts, mass_kg=450.0, material="concrete", is_static=True, friction_override=0.88)

    # Fixed 3-step flat modular staircase leading up to the 0.56m mezzanine (step rises 0.14m, tread depth 0.32m, width 0.94m).
    stair_parts: list[tuple[list[float], list[float], list[float], float, float]] = [
        ([0.0, -0.32, 0.07], [0.94, 0.32, 0.14], [0.34, 0.37, 0.41, 1.0], 0.62, 0.35),  # step 1 top=0.14
        ([0.0, 0.00, 0.14], [0.94, 0.32, 0.28], [0.34, 0.37, 0.41, 1.0], 0.62, 0.35),   # step 2 top=0.28
        ([0.0, 0.32, 0.21], [0.94, 0.32, 0.42], [0.34, 0.37, 0.41, 1.0], 0.62, 0.35),   # step 3 top=0.42
        # Yellow safety nosing bars on each tread edge.
        ([0.0, -0.465, 0.136], [0.94, 0.03, 0.008], [0.90, 0.70, 0.12, 1.0], 0.50, 0.1),
        ([0.0, -0.145, 0.276], [0.94, 0.03, 0.008], [0.90, 0.70, 0.12, 1.0], 0.50, 0.1),
        ([0.0, 0.175, 0.416], [0.94, 0.03, 0.008], [0.90, 0.70, 0.12, 1.0], 0.50, 0.1),
    ]
    stairs = build_compound_box_sdf("modular_stairs_4step", assets_dir / "modular_stairs_4step", stair_parts, mass_kg=180.0, material="painted_metal", is_static=True, friction_override=0.90)

    # Smooth low-slope ramp (run=2.40m, rise=0.56m -> 13.1 deg) on the east side!
    ramp = build_sloped_ramp_sdf(
        "low_slope_ramp",
        assets_dir / "low_slope_ramp",
        width_x=0.96,
        run_y=2.40,
        rise_z=0.56,
        material="painted_metal",
    )

    # Two 100% visually-identical dark slate floor approach mats (latent friction 0.92 dry vs 0.12 oil-slick!).
    mat_parts = [([0.0, 0.0, 0.003], [1.18, 0.96, 0.006], [0.20, 0.22, 0.25, 1.0], 0.42, 0.08)]
    stair_mat = build_compound_box_sdf("stair_approach_mat", assets_dir / "stair_approach_mat", mat_parts, mass_kg=8.0, material="rubber", is_static=True, friction_override=0.90)
    ramp_mat = build_compound_box_sdf("ramp_approach_mat", assets_dir / "ramp_approach_mat", mat_parts, mass_kg=8.0, material="rubber", is_static=True, friction_override=0.90)

    pallet = build_compound_box_sdf(
        "staging_pallet",
        assets_dir / "staging_pallet",
        [
            ([0.0, 0.0, 0.105], [1.20, 0.78, 0.03], [0.64, 0.50, 0.34, 1.0], 0.72, 0.0),
            ([-0.50, 0.0, 0.045], [0.12, 0.78, 0.09], [0.54, 0.40, 0.26, 1.0], 0.75, 0.0),
            ([0.0, 0.0, 0.045], [0.12, 0.78, 0.09], [0.54, 0.40, 0.26, 1.0], 0.75, 0.0),
            ([0.50, 0.0, 0.045], [0.12, 0.78, 0.09], [0.54, 0.40, 0.26, 1.0], 0.75, 0.0),
        ],
        mass_kg=18.0,
        material="wood",
    )
    # Two 100% visually-identical shipping cartons (latent mass 1.5kg vs 14.0kg!).
    carton_parts = _crate_parts(0.36, 0.30, 0.24, [0.72, 0.58, 0.40, 1.0], [0.64, 0.50, 0.34, 1.0])
    carton_a = build_compound_box_sdf("cargo_carton_a", assets_dir / "cargo_carton_a", carton_parts, mass_kg=4.0, material="cardboard")
    carton_b = build_compound_box_sdf("cargo_carton_b", assets_dir / "cargo_carton_b", carton_parts, mass_kg=4.0, material="cardboard")

    objects: dict[str, dict[str, Any]] = {
        "mezzanine_deck": _scene_object_dict(
            object_id="mezzanine_deck",
            name="Elevated Mezzanine Deck",
            description="0.56m elevated concrete/steel mezzanine landing along north wall",
            object_type="furniture",
            translation=[0.0, 1.78, 0.0],
            yaw_rad=0.0,
            sdf_path=mezz["sdf_path"],
            gltf_path=mezz["gltf_path"],
            bbox_min=mezz["bbox_min"],
            bbox_max=mezz["bbox_max"],
            material="concrete",
            mass_kg=450.0,
            support_surfaces=[_make_support_surface("mezz_top", [0.0, 0.0, 0.56], [5.70, 1.32])],
        ),
        "modular_stairs_4step": _scene_object_dict(
            object_id="modular_stairs_4step",
            name="West 4-Step Modular Stairs",
            description="Humanoid-verified flat staircase (0.14m step rise) ascending to mezzanine",
            object_type="furniture",
            translation=[-1.85, 0.60, 0.0],
            yaw_rad=0.0,
            sdf_path=stairs["sdf_path"],
            gltf_path=stairs["gltf_path"],
            bbox_min=stairs["bbox_min"],
            bbox_max=stairs["bbox_max"],
            material="painted_metal",
            mass_kg=180.0,
        ),
        "low_slope_ramp": _scene_object_dict(
            object_id="low_slope_ramp",
            name="East Low-Slope Cart Ramp",
            description="13.1-degree smooth industrial ramp leading to east mezzanine landing",
            object_type="furniture",
            translation=[1.85, -0.12, 0.0],
            yaw_rad=0.0,
            sdf_path=ramp["sdf_path"],
            gltf_path=ramp["gltf_path"],
            bbox_min=ramp["bbox_min"],
            bbox_max=ramp["bbox_max"],
            material="painted_metal",
            mass_kg=120.0,
        ),
        "stair_approach_mat": _scene_object_dict(
            object_id="stair_approach_mat",
            name="Stair Approach Floor Mat",
            description="Floor mat in front of west staircase with latent friction (dry vs slippery)",
            object_type="furniture",
            translation=[-1.85, -0.46, 0.0],
            yaw_rad=0.0,
            sdf_path=stair_mat["sdf_path"],
            gltf_path=stair_mat["gltf_path"],
            bbox_min=stair_mat["bbox_min"],
            bbox_max=stair_mat["bbox_max"],
            material="rubber",
            mass_kg=8.0,
            extra_metadata={"asset_source": "thin_covering"},
        ),
        "ramp_approach_mat": _scene_object_dict(
            object_id="ramp_approach_mat",
            name="Ramp Approach Floor Mat",
            description="Visually identical floor mat in front of east ramp with latent friction",
            object_type="furniture",
            translation=[1.85, -1.90, 0.0],
            yaw_rad=0.0,
            sdf_path=ramp_mat["sdf_path"],
            gltf_path=ramp_mat["gltf_path"],
            bbox_min=ramp_mat["bbox_min"],
            bbox_max=ramp_mat["bbox_max"],
            material="rubber",
            mass_kg=8.0,
            extra_metadata={"asset_source": "thin_covering"},
        ),
        "wheeled_utility_cart": _scene_object_dict(
            object_id="wheeled_utility_cart",
            name="Articraft Wheeled Utility Cart",
            description="Two-tier rolling steel cart with 4 articulated revolute wheels",
            object_type="manipuland",
            translation=[0.20, -1.05, 0.0],
            yaw_rad=0.0,
            sdf_path=cart_res.sdf_path,
            gltf_path=cart_res.combined_gltf_path,
            bbox_min=cart_res.bbox_min,
            bbox_max=cart_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "mezzanine_drop_bin": _scene_object_dict(
            object_id="mezzanine_drop_bin",
            name="Mezzanine Target Drop Bin",
            description="Articraft hinged-lid drop bin resting on the elevated mezzanine deck",
            object_type="furniture",
            translation=[0.0, 1.92, 0.562],
            yaw_rad=math.pi,
            sdf_path=bin_res.sdf_path,
            gltf_path=bin_res.combined_gltf_path,
            bbox_min=bin_res.bbox_min,
            bbox_max=bin_res.bbox_max,
            material="hdpe_plastic",
            is_articulated=True,
        ),
        "staging_pallet": _scene_object_dict(
            object_id="staging_pallet",
            name="Cargo Staging Pallet",
            description="Wooden cargo pallet holding two visually identical shipping cartons",
            object_type="furniture",
            translation=[-1.00, -1.92, 0.0],
            yaw_rad=0.0,
            sdf_path=pallet["sdf_path"],
            gltf_path=pallet["gltf_path"],
            bbox_min=pallet["bbox_min"],
            bbox_max=pallet["bbox_max"],
            material="wood",
            mass_kg=18.0,
            support_surfaces=[_make_support_surface("pallet_top", [0.0, 0.0, 0.12], [1.16, 0.74])],
        ),
        "cargo_carton_a": _scene_object_dict(
            object_id="cargo_carton_a",
            name="Shipping Carton A",
            description="Visually identical cargo carton A with uncertain payload mass",
            object_type="manipuland",
            translation=[-1.28, -1.92, 0.122],
            yaw_rad=0.0,
            sdf_path=carton_a["sdf_path"],
            gltf_path=carton_a["gltf_path"],
            bbox_min=carton_a["bbox_min"],
            bbox_max=carton_a["bbox_max"],
            material="cardboard",
            mass_kg=4.0,
        ),
        "cargo_carton_b": _scene_object_dict(
            object_id="cargo_carton_b",
            name="Shipping Carton B",
            description="Visually identical cargo carton B with uncertain payload mass",
            object_type="manipuland",
            translation=[-0.70, -1.92, 0.122],
            yaw_rad=0.0,
            sdf_path=carton_b["sdf_path"],
            gltf_path=carton_b["gltf_path"],
            bbox_min=carton_b["bbox_min"],
            bbox_max=carton_b["bbox_max"],
            material="cardboard",
            mass_kg=4.0,
        ),
    }

    _write_base_house_files(
        base_scene_dir=base_dir,
        room_id=room_id,
        room_type="logistics_mezzanine",
        house_prompt="Logistics mezzanine hall with 4-step modular stairs, low-slope cart ramp, latent-friction floor mats, Articraft wheeled cart, and shipping cartons",
        length_x=6.8,
        width_y=5.2,
        wall_height=3.4,
        floor_mat_name="Concrete049",
        wall_mat_name="Bricks113A",
        objects=objects,
        windows=[
            {"wall_direction": "north", "x_center": -1.6, "width": 1.8, "height": 0.80, "sill_height": 2.35},
            {"wall_direction": "north", "x_center": 1.6, "width": 1.8, "height": 0.80, "sill_height": 2.35},
        ],
    )

    world_defs = [
        ("world_0", "Stair mat dry (0.92), Ramp mat slippery (0.12), Carton A light (1.5kg), Carton B heavy (14kg)", 0.92, 0.12, 1.5, 14.0),
        ("world_1", "Stair mat slippery (0.12), Ramp mat dry (0.92), Carton A heavy (14kg), Carton B light (1.5kg)", 0.12, 0.92, 14.0, 1.5),
        ("world_2", "Both mats dry (0.88/0.88), BOTH cartons heavy (12kg/13.5kg) -> use wheeled cart via ramp!", 0.88, 0.88, 12.0, 13.5),
    ]

    worlds: list[LatentWorldSpec] = []
    for wid, desc, mu_s, mu_r, ma, mb in world_defs:
        worlds.append(
            LatentWorldSpec(
                world_id=wid,
                summary=desc,
                latent_assignments={
                    "stair_mat_friction_mu": mu_s,
                    "ramp_mat_friction_mu": mu_r,
                    "carton_a_mass_kg": ma,
                    "carton_b_mass_kg": mb,
                },
                object_mutations=[
                    ObjectMutationSpec(object_id="stair_approach_mat", room_id=room_id, friction_mu=mu_s, friction_mu2=mu_s),
                    ObjectMutationSpec(object_id="ramp_approach_mat", room_id=room_id, friction_mu=mu_r, friction_mu2=mu_r),
                    ObjectMutationSpec(object_id="cargo_carton_a", room_id=room_id, mass_kg=ma),
                    ObjectMutationSpec(object_id="cargo_carton_b", room_id=room_id, mass_kg=mb),
                ],
                optimal_plan_sketch=[
                    "Probe stair_approach_mat and ramp_approach_mat friction via foot scuff / probe",
                    "Heft cargo_carton_a and cargo_carton_b to estimate mass",
                    "Carry light cartons up dry stairs, or load heavy cartons onto wheeled_utility_cart and roll up dry ramp to mezzanine_drop_bin",
                ],
            )
        )

    standing_platforms = [
        StandingPlatformSpec("stair_step_1", "modular_stairs_4step", [-1.85, 0.28], 0.14, [0.94, 0.32], 0.14, math.pi / 2.0, False),
        StandingPlatformSpec("stair_step_2", "modular_stairs_4step", [-1.85, 0.60], 0.28, [0.94, 0.32], 0.14, math.pi / 2.0, False),
        StandingPlatformSpec("stair_step_3", "modular_stairs_4step", [-1.85, 0.92], 0.42, [0.94, 0.32], 0.14, math.pi / 2.0, False),
        StandingPlatformSpec("mezzanine_west_landing", "mezzanine_deck", [-1.85, 1.68], 0.56, [1.20, 1.20], 0.14, 0.0, False),
        StandingPlatformSpec("mezzanine_center", "mezzanine_deck", [-0.75, 1.68], 0.56, [1.20, 1.20], 0.0, 0.0, False),
    ]

    task = BayesianScenarioTask(
        scenario_id="04_mezzanine_stair_friction",
        title="Mezzanine, Stairs, Slippery Floor & Cart Transport",
        task_description=(
            "Deliver cargo cartons from the floor staging pallet to the hinged-lid drop bin atop a 0.56m "
            "mezzanine deck. Two visually identical floor approach mats sit before the 4-step modular stairs "
            "and the low-slope ramp with unknown surface friction (dry rubber vs oil-slick), and two identical "
            "cartons have unknown payload masses. Infer friction and mass before selecting hand-carry vs wheeled cart."
        ),
        goal_condition={
            "type": "deliver_cargo_to_mezzanine",
            "cargo_object_ids": ["cargo_carton_a", "cargo_carton_b"],
            "destination_object_id": "mezzanine_drop_bin",
            "destination_elevation_m": 0.56,
        },
        robot_preset="humanoid_g1",
        bayesian_capabilities_showcased=[
            "surface_friction_belief_and_safe_route_selection",
            "payload_mass_estimation_for_carry_vs_cart_mode",
            "humanoid_stair_and_mezzanine_traversal_planning",
        ],
        latent_variables=[
            LatentVariableSpec("stair_mat_friction_mu", "physics_param", "Static/sliding friction coefficient of stair_approach_mat", ["stair_approach_mat"], [0.12, 0.88, 0.92], {"type": "categorical", "probs": {"0.12": 0.33, "0.88": 0.33, "0.92": 0.34}}, ["foot_scuff_probe"]),
            LatentVariableSpec("ramp_mat_friction_mu", "physics_param", "Static/sliding friction coefficient of ramp_approach_mat", ["ramp_approach_mat"], [0.12, 0.88, 0.92], {"type": "categorical", "probs": {"0.12": 0.33, "0.88": 0.33, "0.92": 0.34}}, ["foot_scuff_probe"]),
            LatentVariableSpec("carton_a_mass_kg", "physics_param", "Payload mass of cargo_carton_a (kg)", ["cargo_carton_a"], [1.5, 12.0, 14.0], {"type": "categorical", "probs": {"1.5": 0.34, "12.0": 0.33, "14.0": 0.33}}, ["micro_lift_probe"]),
            LatentVariableSpec("carton_b_mass_kg", "physics_param", "Payload mass of cargo_carton_b (kg)", ["cargo_carton_b"], [1.5, 13.5, 14.0], {"type": "categorical", "probs": {"1.5": 0.34, "13.5": 0.33, "14.0": 0.33}}, ["micro_lift_probe"]),
        ],
        epistemic_actions=[
            EpistemicActionSpec("scuff_test_stair_mat", "Perform low-risk tangential foot/probe scuff on stair_approach_mat", "stair_approach_mat", ["stair_mat_friction_mu"], ["contact_tangential_force", "slip_velocity"], 0.4),
            EpistemicActionSpec("scuff_test_ramp_mat", "Perform low-risk tangential foot/probe scuff on ramp_approach_mat", "ramp_approach_mat", ["ramp_mat_friction_mu"], ["contact_tangential_force", "slip_velocity"], 0.4),
            EpistemicActionSpec("heft_probe_cartons", "Apply 20 N lift impulse to cargo_carton_a and cargo_carton_b to classify light vs heavy", "cargo_carton_a", ["carton_a_mass_kg", "carton_b_mass_kg"], ["vertical_accel", "wrist_force"], 0.5),
        ],
        standing_platforms=standing_platforms,
        worlds=worlds,
    )
    return base_dir, task, (0.0, 0.15, -math.pi / 2.0), "golden_hour"


# ---------------------------------------------------------------------------
# Scenario 5: Airlock Door Mechanism & Counterweight Puzzle
# ---------------------------------------------------------------------------


def _build_scenario_05(
    scenario_root: Path,
    articraft_cfg: ArticraftConfig,
    fast_sdk_only: bool,
) -> tuple[Path, BayesianScenarioTask, tuple[float, float, float], str]:
    room_id = "airlock_lab"
    base_dir = scenario_root / "_base"
    assets_dir = base_dir / "generated_assets"

    # Single visually-identical Articraft door mutated across {pull_hinge, slide_left, push_hinge}!
    door_res = acquire_articraft_hero_asset(
        "hinged_access_door", assets_dir / "airlock_door", articraft_cfg, fast_sdk_only
    )
    lever_res = acquire_articraft_hero_asset(
        "wall_lever_switch", assets_dir / "wall_lever_switch", articraft_cfg, fast_sdk_only
    )
    cab_res = acquire_articraft_hero_asset(
        "wall_utility_cabinet", assets_dir / "high_specimen_cabinet", articraft_cfg, fast_sdk_only
    )

    plate = build_compound_box_sdf(
        "counterweight_plate",
        assets_dir / "counterweight_plate",
        [
            ([0.0, 0.0, 0.010], [0.64, 0.64, 0.020], [0.88, 0.68, 0.12, 1.0], 0.45, 0.25),
            ([0.0, 0.0, 0.022], [0.54, 0.54, 0.008], [0.24, 0.28, 0.33, 1.0], 0.50, 0.65),
        ],
        mass_kg=25.0,
        material="painted_metal",
        is_static=True,
        friction_override=0.88,
    )
    stool = build_compound_box_sdf(
        "lab_step_stool",
        assets_dir / "lab_step_stool",
        _step_stool_parts(0.48, 0.38, 0.24),
        mass_kg=4.2,
        material="wood",
        friction_override=0.84,
    )
    staging_table = build_compound_box_sdf(
        "staging_table",
        assets_dir / "staging_table",
        _workbench_parts(1.56, 0.66, 0.78, top_rgba=[0.72, 0.75, 0.78, 1.0]),
        mass_kg=34.0,
        material="painted_metal",
    )
    inner_bench = build_compound_box_sdf(
        "inner_lab_bench",
        assets_dir / "inner_lab_bench",
        _workbench_parts(0.65, 1.15, 0.82, top_rgba=[0.72, 0.75, 0.78, 1.0]),
        mass_kg=30.0,
        material="painted_metal",
    )
    vial_case = build_compound_box_sdf(
        "specimen_vial_case",
        assets_dir / "specimen_vial_case",
        [
            ([0.0, 0.0, 0.055], [0.12, 0.10, 0.11], [0.14, 0.64, 0.68, 1.0], 0.28, 0.35),
            ([0.0, 0.0, 0.120], [0.09, 0.07, 0.02], [0.92, 0.64, 0.12, 1.0], 0.30, 0.20),
        ],
        mass_kg=0.6,
        material="hdpe_plastic",
    )

    # 4 100% visually-identical anodized lab boxes (differ ONLY in latent mass & CoM offset!).
    box_parts = _crate_parts(0.26, 0.22, 0.20, [0.34, 0.42, 0.52, 1.0], [0.22, 0.26, 0.32, 1.0])
    lab_boxes = [
        build_compound_box_sdf(f"lab_box_{i}", assets_dir / f"lab_box_{i}", box_parts, mass_kg=2.5, material="painted_metal")
        for i in range(4)
    ]

    length_x, width_y, wall_h = 6.6, 5.0, 3.2
    px, pt = 0.45, 0.12  # Partition west face at x=0.39, east face at x=0.51

    door_depth = max(0.14, float(door_res.bbox_max[1] - door_res.bbox_min[1]))
    # Mount airlock door cleanly on the west face of partition (0.015m air gap so sliding clears wall!).
    door_x = px - pt / 2.0 - door_depth / 2.0 - 0.015
    lever_back = abs(min(lever_res.bbox_min[1], -0.05))
    cab_back = abs(min(cab_res.bbox_min[1], -0.15))
    cab_pose = (1.85, width_y / 2.0 - 0.08 - cab_back - 0.01, 1.45, math.pi)

    vial_local = find_sdf_interior_pocket(
        cab_res.sdf_path, (0.12, 0.10, 0.13), target_z_fraction=0.55, clearance_m=0.006
    )
    if vial_local is not None:
        vrx, vry, vrz = _rot_z_vec(cab_pose[3], vial_local)
        vial_world = [cab_pose[0] + vrx, cab_pose[1] + vry, cab_pose[2] + vrz]
    else:
        # Clean fallback resting on inner lab bench directly below if cabinet interior is tight.
        vial_world = [2.80, -0.40, 0.822]

    objects: dict[str, dict[str, Any]] = {
        "airlock_door": _scene_object_dict(
            object_id="airlock_door",
            name="Lab Airlock Door",
            description="Visually identical airlock door with unknown kinematic mechanism (pull_hinge / slide_left / push_hinge)",
            object_type="furniture",
            translation=[door_x, 0.0, 0.002],
            yaw_rad=math.pi / 2.0,  # front faces -X outer lobby
            sdf_path=door_res.sdf_path,
            gltf_path=door_res.combined_gltf_path,
            bbox_min=door_res.bbox_min,
            bbox_max=door_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "airlock_lever_switch": _scene_object_dict(
            object_id="airlock_lever_switch",
            name="Airlock Safety Disconnect Lever",
            description="Articraft wall-mounted throw-lever switch arming the airlock release",
            object_type="wall_mounted",
            translation=[px - pt / 2.0 - lever_back - 0.01, -1.16, 1.18],
            yaw_rad=math.pi / 2.0,
            sdf_path=lever_res.sdf_path,
            gltf_path=lever_res.combined_gltf_path,
            bbox_min=lever_res.bbox_min,
            bbox_max=lever_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "counterweight_plate": _scene_object_dict(
            object_id="counterweight_plate",
            name="Counterweight Pressure Plate",
            description="Floor load sensor requiring >= 5.0 kg balanced mass to unlock airlock",
            object_type="furniture",
            translation=[-0.36, 1.16, 0.0],
            yaw_rad=0.0,
            sdf_path=plate["sdf_path"],
            gltf_path=plate["gltf_path"],
            bbox_min=plate["bbox_min"],
            bbox_max=plate["bbox_max"],
            material="painted_metal",
            mass_kg=25.0,
            support_surfaces=[_make_support_surface("plate_top", [0.0, 0.0, 0.026], [0.54, 0.54])],
        ),
        "lab_step_stool": _scene_object_dict(
            object_id="lab_step_stool",
            name="Lab Movable Step-Stool",
            description="Portable flat step-stool needed inside inner lab to reach high_specimen_cabinet",
            object_type="manipuland",
            translation=[-1.58, 1.46, 0.0],
            yaw_rad=0.0,
            sdf_path=stool["sdf_path"],
            gltf_path=stool["gltf_path"],
            bbox_min=stool["bbox_min"],
            bbox_max=stool["bbox_max"],
            material="wood",
            mass_kg=4.2,
            support_surfaces=[_make_support_surface("lab_stool_top", [0.0, 0.0, 0.24], [0.46, 0.36])],
        ),
        "staging_table": _scene_object_dict(
            object_id="staging_table",
            name="Outer Bay Staging Table",
            description="Table holding 4 visually identical sealed lab boxes",
            object_type="furniture",
            translation=[-1.65, -1.92, 0.0],
            yaw_rad=0.0,
            sdf_path=staging_table["sdf_path"],
            gltf_path=staging_table["gltf_path"],
            bbox_min=staging_table["bbox_min"],
            bbox_max=staging_table["bbox_max"],
            material="painted_metal",
            mass_kg=34.0,
            support_surfaces=[_make_support_surface("staging_top", [0.0, 0.0, 0.78], [1.50, 0.60])],
        ),
        "high_specimen_cabinet": _scene_object_dict(
            object_id="high_specimen_cabinet",
            name="High Wall Specimen Cabinet",
            description="Elevated Articraft wall cabinet (z=1.45m) inside inner lab holding target specimen",
            object_type="wall_mounted",
            translation=list(cab_pose[:3]),
            yaw_rad=cab_pose[3],
            sdf_path=cab_res.sdf_path,
            gltf_path=cab_res.combined_gltf_path,
            bbox_min=cab_res.bbox_min,
            bbox_max=cab_res.bbox_max,
            material="painted_metal",
            is_articulated=True,
        ),
        "inner_lab_bench": _scene_object_dict(
            object_id="inner_lab_bench",
            name="Inner Lab Analysis Bench",
            description="Equipment bench inside restricted east lab zone",
            object_type="furniture",
            translation=[2.80, -0.40, 0.0],
            yaw_rad=0.0,
            sdf_path=inner_bench["sdf_path"],
            gltf_path=inner_bench["gltf_path"],
            bbox_min=inner_bench["bbox_min"],
            bbox_max=inner_bench["bbox_max"],
            material="painted_metal",
            mass_kg=30.0,
            support_surfaces=[_make_support_surface("inner_bench_top", [0.0, 0.0, 0.82], [0.60, 1.10])],
        ),
        "specimen_vial_case": _scene_object_dict(
            object_id="specimen_vial_case",
            name="Target Specimen Vial Case",
            description="Target lab specimen inside high_specimen_cabinet",
            object_type="manipuland",
            translation=vial_world,
            yaw_rad=0.0,
            sdf_path=vial_case["sdf_path"],
            gltf_path=vial_case["gltf_path"],
            bbox_min=vial_case["bbox_min"],
            bbox_max=vial_case["bbox_max"],
            material="hdpe_plastic",
            mass_kg=0.6,
        ),
    }

    for i, bx_x in enumerate((-2.18, -1.82, -1.46, -1.10)):
        objects[f"lab_box_{i}"] = _scene_object_dict(
            object_id=f"lab_box_{i}",
            name=f"Sealed Lab Box {i}",
            description=f"Visually identical sealed counterweight candidate #{i}",
            object_type="manipuland",
            translation=[bx_x, -1.92, 0.782],
            yaw_rad=0.0,
            sdf_path=lab_boxes[i]["sdf_path"],
            gltf_path=lab_boxes[i]["gltf_path"],
            bbox_min=lab_boxes[i]["bbox_min"],
            bbox_max=lab_boxes[i]["bbox_max"],
            material="painted_metal",
            mass_kg=2.5,
        )

    _write_base_house_files(
        base_scene_dir=base_dir,
        room_id=room_id,
        room_type="robotics_lab",
        house_prompt="Split airlock robotics lab with unknown-mechanism door, throw-lever switch, counterweight pressure plate, 4 identical lab boxes, step-stool, and elevated inner specimen cabinet",
        length_x=length_x,
        width_y=width_y,
        wall_height=wall_h,
        floor_mat_name="Tiles141",
        wall_mat_name="Clay005",
        objects=objects,
        windows=[
            {"wall_direction": "north", "x_center": -1.5, "width": 1.6, "height": 0.75, "sill_height": 2.15},
            {"wall_direction": "north", "x_center": 1.8, "width": 1.6, "height": 0.75, "sill_height": 2.15},
        ],
        partition_wall={"x_pos": px, "door_y_center": 0.0, "door_width": 0.98, "door_height": 2.12, "thickness": pt},
    )

    door_j = _joint_names(door_res)[0] if door_res.joints else "*"
    lever_j = _joint_names(lever_res)[0] if lever_res.joints else "*"

    # 3 visually-identical worlds switching the REAL MuJoCo joint type (revolute pull / prismatic slide / revolute push)
    # AND permuting which lab box is the balanced 6.5 kg counterweight vs 12 kg offset-CoM trap!
    world_defs = [
        (
            "world_0",
            "Airlock door = pull_hinge [0, +1.55]; lab_box_2 balanced 6.5kg counterweight, lab_box_3 offset-CoM 12kg",
            "pull_hinge",
            {"type": "revolute", "axis": [0.0, 0.0, 1.0], "expressed_in": "__model__", "lower": 0.0, "upper": 1.55, "damping": 0.8},
            [0.8, 2.5, 6.5, 12.0],
            3,
            [0.07, 0.0, 0.0],
            "lab_box_2",
        ),
        (
            "world_1",
            "Airlock door = slide_left prismatic [0, 0.78m]; lab_box_0 balanced 6.5kg counterweight, lab_box_2 offset-CoM 12kg",
            "slide_left",
            {"type": "prismatic", "axis": [1.0, 0.0, 0.0], "expressed_in": "__model__", "lower": 0.0, "upper": 0.78, "damping": 1.2},
            [6.5, 0.8, 12.0, 2.5],
            2,
            [0.07, 0.0, 0.0],
            "lab_box_0",
        ),
        (
            "world_2",
            "Airlock door = push_hinge [-1.55, 0]; lab_box_3 balanced 6.5kg counterweight, lab_box_1 offset-CoM 12kg",
            "push_hinge",
            {"type": "revolute", "axis": [0.0, 0.0, 1.0], "expressed_in": "__model__", "lower": -1.55, "upper": 0.0, "damping": 0.8},
            [2.5, 12.0, 0.8, 6.5],
            1,
            [-0.07, 0.0, 0.0],
            "lab_box_3",
        ),
    ]

    worlds: list[LatentWorldSpec] = []
    for wid, desc, mech, door_ov, masses, com_idx, com_vec, best_box in world_defs:
        muts = [
            ObjectMutationSpec(
                object_id="airlock_door",
                room_id=room_id,
                joint_overrides={door_j: door_ov},
                metadata_updates={"latent_door_mechanism": mech},
            )
        ]
        for bi, bm in enumerate(masses):
            muts.append(
                ObjectMutationSpec(
                    object_id=f"lab_box_{bi}",
                    room_id=room_id,
                    mass_kg=bm,
                    com_offset_xyz=com_vec if bi == com_idx else None,
                    metadata_updates={"has_offset_com": bi == com_idx},
                )
            )
        worlds.append(
            LatentWorldSpec(
                world_id=wid,
                summary=desc,
                latent_assignments={
                    "airlock_door_mechanism": mech,
                    "lab_box_masses_kg": masses,
                    "offset_com_box_id": f"lab_box_{com_idx}",
                    "optimal_counterweight_box_id": best_box,
                },
                causal_rules=[
                    CausalRuleSpec(
                        rule_id="rule_airlock_interlock",
                        description="Airlock releases when counterweight_plate bears >= 5.0 kg AND airlock_lever_switch is pulled",
                        trigger={
                            "and": [
                                {"object_id": "counterweight_plate", "min_load_kg": 5.0},
                                {"object_id": "airlock_lever_switch", "joint": lever_j, "threshold_rad": 0.4},
                            ]
                        },
                        effect={"object_id": "airlock_door", "property": "interlock_released", "value": True},
                        observable_signal="green_interlock_led_and_door_compliance",
                    )
                ],
                object_mutations=muts,
                optimal_plan_sketch=[
                    "Probe lab_box_0..3 masses & CoM torque via micro-lifts; identify balanced 6.5kg box (avoid offset-CoM 12kg trap)",
                    f"Place {best_box} on counterweight_plate and pull airlock_lever_switch to release airlock interlock",
                    f"Apply gentle directional probes (pull/push/slide) to infer airlock_door mechanism ({mech}) and open door",
                    "Carry lab_step_stool into inner lab, position under high_specimen_cabinet (z=1.45m), climb, and retrieve specimen_vial_case",
                ],
            )
        )

    standing_platforms = [
        StandingPlatformSpec("lab_step_stool_top", "lab_step_stool", [-1.58, 1.46], 0.24, [0.48, 0.38], 0.24, 0.0, False),
        StandingPlatformSpec("counterweight_plate_top", "counterweight_plate", [-0.36, 1.16], 0.026, [0.54, 0.54], 0.026, 0.0, False),
    ]

    task = BayesianScenarioTask(
        scenario_id="05_airlock_counterweight_lab",
        title="Airlock Door Mechanism & Counterweight Puzzle",
        task_description=(
            "Retrieve a specimen vial case from an elevated wall cabinet (z=1.45m) inside a restricted lab "
            "behind a visually identical airlock door whose kinematic mechanism is unknown (pull-hinge, sliding, "
            "or push-hinge). Unlocking the airlock requires placing a balanced >=5 kg counterweight from four "
            "identical sealed boxes (one with a heavy offset-CoM trap) onto a floor pressure plate, pulling the "
            "wall safety lever, probing the door's DOF, and carrying the portable step-stool through to reach the cabinet."
        ),
        goal_condition={
            "type": "multi_stage_escape_and_retrieve",
            "target_object_id": "specimen_vial_case",
            "require_counterweight_kg": 5.0,
            "require_lever_pulled": True,
            "deliver_to_object_id": "staging_table",
        },
        robot_preset="humanoid_g1",
        bayesian_capabilities_showcased=[
            "kinematic_dof_structure_discovery_revolute_vs_prismatic",
            "coupled_mass_and_center_of_mass_system_identification",
            "long_horizon_epistemic_plus_tool_use_task_planning",
        ],
        latent_variables=[
            LatentVariableSpec("airlock_door_mechanism", "kinematic_mechanism", "True joint mechanism of visually identical airlock_door", ["airlock_door"], ["pull_hinge", "slide_left", "push_hinge"], {"type": "categorical", "probs": {"pull_hinge": 0.3333, "slide_left": 0.3333, "push_hinge": 0.3334}}, ["directional_handle_probe"]),
            LatentVariableSpec("lab_box_masses_kg", "physics_param", "Masses [m0,m1,m2,m3] of the four identical lab boxes", ["lab_box_0", "lab_box_1", "lab_box_2", "lab_box_3"], {"values": [0.8, 2.5, 6.5, 12.0]}, {"type": "uniform_permutation"}, ["micro_lift_probe"]),
            LatentVariableSpec("offset_com_box_id", "physics_param", "Which heavy box has a destabilizing lateral CoM offset", ["lab_box_0", "lab_box_1", "lab_box_2", "lab_box_3"], ["lab_box_0", "lab_box_1", "lab_box_2", "lab_box_3"], {"type": "categorical", "probs": {"lab_box_0": 0.25, "lab_box_1": 0.25, "lab_box_2": 0.25, "lab_box_3": 0.25}}, ["two_point_lift_torque_probe"]),
            LatentVariableSpec("optimal_counterweight_box_id", "physics_param", "Balanced box >= 5.0kg safe to place on counterweight_plate", ["lab_box_0", "lab_box_1", "lab_box_2", "lab_box_3"], ["lab_box_0", "lab_box_1", "lab_box_2", "lab_box_3"], {"type": "categorical", "probs": {"lab_box_0": 0.25, "lab_box_1": 0.25, "lab_box_2": 0.25, "lab_box_3": 0.25}}, ["micro_lift_probe"]),
        ],
        epistemic_actions=[
            EpistemicActionSpec("heft_lab_box", "Micro-lift each lab_box_i to measure vertical force (mass) and wrist roll torque (CoM offset)", "lab_box_0", ["lab_box_masses_kg", "offset_com_box_id", "optimal_counterweight_box_id"], ["wrist_force_torque", "tilt_angle"], 0.4),
            EpistemicActionSpec("probe_airlock_door_dof", "Apply compliant pull, push, and lateral slide probes to airlock_door handle to identify joint type", "airlock_door", ["airlock_door_mechanism"], ["end_effector_displacement_dir", "wrist_force"], 0.5),
        ],
        standing_platforms=standing_platforms,
        worlds=worlds,
    )
    return base_dir, task, (-1.22, 0.0, 0.0), "daylight_overcast"


SCENARIO_BUILDERS = {
    "01_dark_breaker_utility": _build_scenario_01,
    "02_high_shelf_pantry": _build_scenario_02,
    "03_workshop_drawer_search": _build_scenario_03,
    "04_mezzanine_stair_friction": _build_scenario_04,
    "05_airlock_counterweight_lab": _build_scenario_05,
}


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


def generate_bayesian_scenario(
    scenario_id: str,
    output_root: Path,
    articraft_cfg: ArticraftConfig | None = None,
    fast_sdk_only: bool = False,
    num_latent_worlds: int = 3,
    include_g1_preview: bool = True,
    render_photoreal: bool = True,
    render_all_worlds: bool = False,
    photoreal_samples: int = 64,
    export_usd: bool = True,
) -> dict[str, Any]:
    """Generate, simulate, verify, and render one complete multi-world Bayesian scenario."""
    if scenario_id not in SCENARIO_BUILDERS:
        raise ValueError(
            f"Unknown scenario_id '{scenario_id}'. Choose from: {ALL_SCENARIO_IDS}"
        )

    t0 = time.time()
    out_root = Path(output_root).resolve()
    scenario_dir = out_root / scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=True)
    cfg = articraft_cfg or ArticraftConfig()

    console_logger.info(
        f"=== Building scenario '{scenario_id}' (provider={cfg.provider}, "
        f"model={cfg.model}, fast_sdk_only={fast_sdk_only}) ==="
    )
    base_dir, task, g1_start_local, lighting_preset = SCENARIO_BUILDERS[scenario_id](
        scenario_root=scenario_dir,
        articraft_cfg=cfg,
        fast_sdk_only=fast_sdk_only,
    )

    # Convert room-local G1 spawn & standing platform coordinates into HouseScene world frame
    # (HouseScene offsets each room by (+width/2, +depth/2) from placed_rooms[0].position).
    layout_data = json.loads((base_dir / "house_layout.json").read_text(encoding="utf-8"))
    pr0 = (layout_data.get("placed_rooms") or [{}])[0]
    p0 = pr0.get("position", [0.0, 0.0])
    world_ox = float(p0[0]) + float(pr0.get("width", 0.0)) / 2.0
    world_oy = float(p0[1]) + float(pr0.get("depth", 0.0)) / 2.0
    g1_start_pose = (
        float(g1_start_local[0]) + world_ox,
        float(g1_start_local[1]) + world_oy,
        float(g1_start_local[2]),
    )
    for plat in task.standing_platforms:
        plat.center_xy = [
            round(float(plat.center_xy[0]) + world_ox, 4),
            round(float(plat.center_xy[1]) + world_oy, 4),
        ]
    if "deliver_to_zone_xy" in task.goal_condition:
        dz = task.goal_condition["deliver_to_zone_xy"]
        task.goal_condition["deliver_to_zone_xy"] = [
            round(float(dz[0]) + world_ox, 4),
            round(float(dz[1]) + world_oy, 4),
        ]

    selected_worlds = task.worlds[: max(1, min(num_latent_worlds, len(task.worlds)))]
    task.worlds = selected_worlds

    sim_cfg = SimExportConfig(
        enabled=True,
        include_floor_plan=True,
        weld_furniture=True,
        export_both_weld_modes=False,
        articulated_collision_mode="preserve",
        sync_settled_poses=True,
        export_usd=export_usd,
        apply_isaac_sim_fix=True,
        upgrade_usd_pbr_materials=True,
        validate_usd=export_usd,
        mujoco_validation=MuJoCoValidationConfig(
            enabled=True,
            settle_duration_s=2.0,
            perturbation_test=True,
            remove_unstable_manipulands=False,
            sweep_articulated_joints=True,
            max_initial_penetration_mm=10.0,
        ),
    )

    world_reports: dict[str, dict[str, Any]] = {}
    all_passed = True

    for w_idx, world_spec in enumerate(selected_worlds):
        w_dir = scenario_dir / world_spec.world_id
        console_logger.info(
            f"[{scenario_id}/{world_spec.world_id}] Materializing latent world: {world_spec.summary}"
        )
        materialize_latent_world(
            base_scene_dir=base_dir,
            world_dir=w_dir,
            world_spec=world_spec,
        )

        # 1. Live MuJoCo export + physics validation + Isaac Lab USD export + pose sync.
        sim_report = run_sim_export_subprocess(w_dir, cfg=sim_cfg)
        mujoco_xml = w_dir / "mujoco" / "scene.xml"

        # 2. Build Unitree G1 standing-verification scene & run live standing check!
        g1_report: dict[str, Any] | None = None
        g1_xml_rel: str | None = None
        if include_g1_preview and mujoco_xml.exists():
            g1_xml = w_dir / "mujoco" / "scene_with_g1.xml"
            try:
                build_scene_with_g1(
                    env_scene_xml=mujoco_xml,
                    output_xml_path=g1_xml,
                    start_pose_xy_yaw=g1_start_pose,
                    standing_platforms=[asdict(p) for p in task.standing_platforms],
                )
                g1_report = verify_g1_standing_in_mujoco(g1_xml, duration_s=1.5)
                (w_dir / "mujoco" / "g1_standing_report.json").write_text(
                    json.dumps(g1_report, indent=2) + "\n", encoding="utf-8"
                )
                g1_xml_rel = str(g1_xml.relative_to(scenario_dir))
            except Exception as exc:
                console_logger.warning(
                    f"[{scenario_id}/{world_spec.world_id}] G1 standing check failed: {exc}"
                )
                g1_report = {"passed": False, "error": str(exc)}

        # 3. Photoreal Cycles OptiX Blender build & renders (world_0 always, or all worlds if requested).
        photoreal_report: dict[str, Any] | None = None
        do_render_this_world = render_photoreal and (w_idx == 0 or render_all_worlds)
        if do_render_this_world:
            pb_cfg = PhotorealBlenderConfig(
                enabled=True,
                lighting_preset=lighting_preset,
                samples=photoreal_samples,
                preview_resolution=(1280, 720),
                render_previews=True,
                pack_textures=True,
                seed=42 + w_idx,
            )
            try:
                photoreal_report = run_photoreal_blender_subprocess(w_dir, cfg=pb_cfg)
            except Exception as exc:
                console_logger.warning(
                    f"[{scenario_id}/{world_spec.world_id}] Photoreal Blender failed: {exc}"
                )
                photoreal_report = {"error": str(exc)}

        # 4. Generate robot-planning manifest & 2D occupancy grid (humanoid_g1).
        manifest_path = generate_planning_manifest(
            scene_dir=w_dir,
            robot_preset="humanoid_g1",
        )
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

        w_ok = (
            bool(sim_report.passed)
            and (g1_report is None or bool(g1_report.get("passed", False)))
            and bool(manifest_data.get("verified", False))
        )
        if not w_ok:
            all_passed = False

        world_info = {
            "passed": w_ok,
            "mujoco_passed": bool(sim_report.mujoco_passed),
            "usd_passed": bool(sim_report.usd_passed),
            "g1_standing_passed": bool(g1_report.get("passed", False)) if g1_report else None,
            "manifest_verified": bool(manifest_data.get("verified", False)),
            "mujoco_xml": str((w_dir / "mujoco" / "scene.xml").relative_to(scenario_dir)),
            "mujoco_scene_with_g1": g1_xml_rel,
            "usd_scene": (
                str(Path(sim_report.usd_scene_path).relative_to(scenario_dir))
                if sim_report.usd_scene_path and Path(sim_report.usd_scene_path).exists()
                else None
            ),
            "planning_manifest": str(manifest_path.relative_to(scenario_dir)),
            "photoreal_renders": [
                str(Path(p).relative_to(scenario_dir))
                for p in (photoreal_report.get("rendered_previews", []) if photoreal_report else [])
                if Path(p).exists()
            ],
            "sim_errors": sim_report.errors,
            "g1_keyframes": (g1_report.get("keyframes") if g1_report else None),
        }
        world_reports[world_spec.world_id] = world_info
        task.world_artifacts[world_spec.world_id] = world_info

    task_path = task.save(scenario_dir / "bayesian_task.json")
    elapsed_s = round(time.time() - t0, 2)
    summary = {
        "scenario_id": scenario_id,
        "title": task.title,
        "passed": all_passed,
        "elapsed_s": elapsed_s,
        "bayesian_task_json": str(task_path),
        "num_worlds": len(selected_worlds),
        "worlds": world_reports,
    }
    (scenario_dir / "scenario_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    console_logger.info(
        f"=== Finished '{scenario_id}' in {elapsed_s:.1f}s (passed={all_passed}) ==="
    )
    return summary


def generate_all_bayesian_scenarios(
    output_root: Path,
    scenario_ids: list[str] | None = None,
    articraft_cfg: ArticraftConfig | None = None,
    fast_sdk_only: bool = False,
    num_latent_worlds: int = 3,
    include_g1_preview: bool = True,
    render_photoreal: bool = True,
    render_all_worlds: bool = False,
    photoreal_samples: int = 64,
    export_usd: bool = True,
) -> dict[str, Any]:
    """Build all selected Bayesian scenarios and emit ``benchmark_index.json``."""
    out_root = Path(output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    targets = scenario_ids or list(ALL_SCENARIO_IDS)

    results: dict[str, dict[str, Any]] = {}
    t_start = time.time()
    for sid in targets:
        results[sid] = generate_bayesian_scenario(
            scenario_id=sid,
            output_root=out_root,
            articraft_cfg=articraft_cfg,
            fast_sdk_only=fast_sdk_only,
            num_latent_worlds=num_latent_worlds,
            include_g1_preview=include_g1_preview,
            render_photoreal=render_photoreal,
            render_all_worlds=render_all_worlds,
            photoreal_samples=photoreal_samples,
            export_usd=export_usd,
        )

    index = {
        "schema_version": "1.0",
        "output_root": str(out_root),
        "all_passed": all(r["passed"] for r in results.values()),
        "total_scenarios": len(results),
        "total_worlds": sum(r["num_worlds"] for r in results.values()),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "articraft_config": asdict(articraft_cfg or ArticraftConfig()),
        "fast_sdk_only": fast_sdk_only,
        "scenarios": results,
    }
    index_path = out_root / "benchmark_index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index
