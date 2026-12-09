#!/usr/bin/env python3
"""Generate a clean, physics-verified '4 Floor Boxes + Cart + Ramp -> Upper Floor' scene.

Builds a spacious sunlit logistics bay where a robot must move 4 boxes starting
on the lower floor up a gentle 10.6-degree ramp onto an elevated upper floor
(z = 0.56 m), aided by an Articraft 4-wheeled rolling utility cart.

Exports & verifies:
- Environment-only ``mujoco/scene.xml`` + live MuJoCo physics settling & joint sweep
- Unitree G1 preview & standing verification ``mujoco/scene_with_g1.xml``
  (verified on lower floor, upper floor ramp landing, and upper drop zone)
- Isaac Lab PhysX-repaired OpenUSD ``mujoco/usd/scene_*.usda`` + loader snippet
- Cycles OptiX + AgX photoreal Blender scene ``photoreal/house_photoreal.blend`` + renders
- ``planning_manifest.json``, ``occupancy_grid.npy``, and ``task_spec.json``
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys

from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scenesmith.agent_utils.articraft_bridge import (
    ArticraftConfig,
    mutate_sdf_latent_parameters,
)
from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
from scenesmith.photoreal_blender.scene_assembler import (
    run_photoreal_blender_subprocess,
)
from scenesmith.robot_planning.bayesian_assets import (
    acquire_articraft_hero_asset,
    build_compound_box_sdf,
    build_sloped_ramp_sdf,
)
from scenesmith.robot_planning.bayesian_scenarios import (
    _crate_parts,
    _make_support_surface,
    _scene_object_dict,
    _write_base_house_files,
)
from scenesmith.robot_planning.bayesian_task import StandingPlatformSpec
from scenesmith.robot_planning.manifest import generate_planning_manifest
from scenesmith.sim_export.config import MuJoCoValidationConfig, SimExportConfig
from scenesmith.sim_export.g1_verification import (
    build_scene_with_g1,
    verify_g1_standing_in_mujoco,
)
from scenesmith.sim_export.runner import run_sim_export_subprocess

console_logger = logging.getLogger(__name__)


def _guardrail_parts(length_y: float, z_base: float = 0.0) -> list[tuple[list[float], list[float], list[float], float, float]]:
    """Industrial yellow safety guardrail spanning length_y along Y (height 0.92m)."""
    rail_h = 0.92
    yellow = [0.92, 0.72, 0.12, 1.0]
    steel = [0.22, 0.25, 0.29, 1.0]
    parts: list[tuple[list[float], list[float], list[float], float, float]] = [
        # Top rail, mid rail, and kick-plate curb
        ([0.0, 0.0, z_base + rail_h], [0.045, length_y, 0.045], yellow, 0.40, 0.20),
        ([0.0, 0.0, z_base + rail_h * 0.52], [0.036, length_y, 0.036], yellow, 0.42, 0.20),
        ([0.0, 0.0, z_base + 0.05], [0.035, length_y, 0.10], steel, 0.50, 0.50),
    ]
    n_posts = max(3, int(round(length_y / 1.0)) + 1)
    for i in range(n_posts):
        py = -length_y / 2.0 + 0.05 + i * (length_y - 0.10) / (n_posts - 1)
        parts.append(([0.0, py, z_base + rail_h / 2.0], [0.05, 0.05, rail_h], steel, 0.48, 0.55))
    return parts


def build_ramp_cart_scene(
    output_dir: Path,
    articraft_cfg: ArticraftConfig | None = None,
    fast_sdk_only: bool = False,
    photoreal_samples: int = 64,
    render_photoreal: bool = True,
    include_g1_preview: bool = True,
    export_usd: bool = True,
    box_masses: tuple[float, float, float, float] = (2.2, 2.5, 2.8, 3.0),
) -> dict[str, Any]:
    """Generate, validate, and render the 4-box + cart + ramp -> upper-floor scene."""
    scene_dir = Path(output_dir).resolve()
    assets_dir = scene_dir / "generated_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    room_id = "ramp_logistics_bay"

    # Room dimensions (local centered at 0,0; world frame [0, 7.4] x [0, 5.2]).
    length_x, width_y, wall_h = 7.4, 5.2, 3.4
    upper_z = 0.56  # Upper floor elevation (meters)

    # 1. Acquire Articraft 4-wheeled rolling utility cart (reuses cached LLM asset)
    #    and tune its empty chassis mass to a realistic 14.0 kg so G1 can push it up the ramp!
    cart_raw = acquire_articraft_hero_asset(
        "wheeled_utility_cart",
        assets_dir / "wheeled_utility_cart_raw",
        config=articraft_cfg or ArticraftConfig(),
        fast_sdk_only=fast_sdk_only,
    )
    cart_sdf = mutate_sdf_latent_parameters(
        source_sdf_path=cart_raw.sdf_path,
        dest_sdf_dir=assets_dir / "wheeled_utility_cart",
        mass_kg=14.0,
    )
    cart_gltf = cart_sdf.parent / cart_raw.combined_gltf_path.name

    # 2. Upper floor deck along the EAST side: x in [+1.20, +3.62] (2.42m x 5.04m), top at z=0.56m.
    deck_w, deck_d = 2.42, 5.04
    upper_deck_parts = [
        # Top concrete/steel platform slab (top at exact z=0.56m)
        ([0.0, 0.0, upper_z - 0.04], [deck_w, deck_d, 0.08], [0.46, 0.48, 0.51, 1.0], 0.62, 0.15),
        # Solid structural base frame underneath
        ([0.0, 0.0, (upper_z - 0.08) / 2.0], [deck_w - 0.08, deck_d - 0.08, upper_z - 0.08], [0.24, 0.27, 0.31, 1.0], 0.55, 0.45),
        # Yellow safety lip along west edge where deck drops off (y < +1.02)
        ([-deck_w / 2.0 + 0.02, -0.76, upper_z - 0.005], [0.04, 3.48, 0.01], [0.92, 0.72, 0.12, 1.0], 0.42, 0.10),
    ]
    upper_deck = build_compound_box_sdf(
        "upper_floor_deck",
        assets_dir / "upper_floor_deck",
        upper_deck_parts,
        mass_kg=650.0,
        material="concrete",
        is_static=True,
        friction_override=0.90,
    )

    # 3. Safety guardrail along the exposed west drop-off of the upper floor (leaving ramp landing open!).
    guardrail_len = 3.42
    guardrail = build_compound_box_sdf(
        "upper_floor_guardrail",
        assets_dir / "upper_floor_guardrail",
        _guardrail_parts(guardrail_len, z_base=0.0),
        mass_kg=45.0,
        material="painted_metal",
        is_static=True,
    )

    # 4. Marked green-bordered drop zone mat atop the upper floor so the goal zone is unmistakable!
    drop_mat_parts = [
        ([0.0, 0.0, 0.002], [1.65, 1.45, 0.004], [0.16, 0.64, 0.46, 1.0], 0.55, 0.05),
        ([0.0, 0.0, 0.0045], [1.45, 1.25, 0.003], [0.22, 0.27, 0.32, 1.0], 0.60, 0.05),
    ]
    drop_mat = build_compound_box_sdf(
        "upper_drop_zone_mat",
        assets_dir / "upper_drop_zone_mat",
        drop_mat_parts,
        mass_kg=5.0,
        material="rubber",
        is_static=True,
        friction_override=0.88,
    )

    # 5. Gentle wide ramp connecting lower floor (z=0 at x=-1.80) -> upper floor (z=0.56 at x=+1.20).
    #    run = 3.00 m, rise = 0.56 m -> slope = 10.57 degrees, width = 1.42 m!
    #    build_sloped_ramp_sdf rises along +Y; rotating by yaw=-pi/2 makes it rise along +X!
    ramp_run = 3.00
    ramp_w = 1.42
    ramp = build_sloped_ramp_sdf(
        "upper_floor_ramp",
        assets_dir / "upper_floor_ramp",
        width_x=ramp_w,
        run_y=ramp_run,
        rise_z=upper_z,
        material="painted_metal",
        deck_rgba=(0.36, 0.39, 0.43, 1.0),
        curb_rgba=(0.92, 0.72, 0.12, 1.0),
    )

    # 6. Four shipping boxes resting directly on the lower floor (z = 0.0)!
    #    Warm corrugated cardboard body with subtle tape/lid accents in distinct readable tones.
    box_specs = [
        ("cargo_box_1", [-1.35, -0.70, 0.0], 0.04, box_masses[0], [0.74, 0.59, 0.40, 1.0], [0.64, 0.49, 0.31, 1.0]),
        ("cargo_box_2", [-0.82, -0.70, 0.0], -0.05, box_masses[1], [0.70, 0.55, 0.37, 1.0], [0.60, 0.46, 0.29, 1.0]),
        ("cargo_box_3", [-1.35, -0.15, 0.0], -0.03, box_masses[2], [0.76, 0.61, 0.42, 1.0], [0.65, 0.51, 0.33, 1.0]),
        ("cargo_box_4", [-0.82, -0.15, 0.0], 0.06, box_masses[3], [0.68, 0.53, 0.35, 1.0], [0.58, 0.44, 0.27, 1.0]),
    ]
    box_assets: dict[str, dict[str, Any]] = {}
    for bid, _, _, mass, body_c, trim_c in box_specs:
        box_assets[bid] = build_compound_box_sdf(
            bid,
            assets_dir / bid,
            _crate_parts(0.34, 0.28, 0.24, body_c, trim_c),
            mass_kg=mass,
            material="cardboard",
            friction_override=0.68,
        )

    # Assemble room objects dictionary (room-local coordinates).
    objects: dict[str, dict[str, Any]] = {
        "upper_floor_deck": _scene_object_dict(
            object_id="upper_floor_deck",
            name="Elevated Upper Floor Deck",
            description="0.56m elevated upper floor platform along the east bay connected via ramp",
            object_type="furniture",
            translation=[2.41, 0.0, 0.0],
            yaw_rad=0.0,
            sdf_path=upper_deck["sdf_path"],
            gltf_path=upper_deck["gltf_path"],
            bbox_min=upper_deck["bbox_min"],
            bbox_max=upper_deck["bbox_max"],
            material="concrete",
            mass_kg=650.0,
            support_surfaces=[
                _make_support_surface("upper_floor_top", [0.0, 0.0, upper_z], [2.30, 4.90])
            ],
        ),
        "upper_floor_guardrail": _scene_object_dict(
            object_id="upper_floor_guardrail",
            name="Upper Floor Safety Guardrail",
            description="Safety guardrail protecting the exposed west edge of the upper floor",
            object_type="furniture",
            translation=[1.24, -0.78, upper_z],
            yaw_rad=0.0,
            sdf_path=guardrail["sdf_path"],
            gltf_path=guardrail["gltf_path"],
            bbox_min=guardrail["bbox_min"],
            bbox_max=guardrail["bbox_max"],
            material="painted_metal",
            mass_kg=45.0,
        ),
        "upper_drop_zone_mat": _scene_object_dict(
            object_id="upper_drop_zone_mat",
            name="Upper Floor Box Drop Zone",
            description="Target drop zone on the upper floor where all 4 boxes should be delivered",
            object_type="furniture",
            translation=[2.45, -0.75, upper_z + 0.001],
            yaw_rad=0.0,
            sdf_path=drop_mat["sdf_path"],
            gltf_path=drop_mat["gltf_path"],
            bbox_min=drop_mat["bbox_min"],
            bbox_max=drop_mat["bbox_max"],
            material="rubber",
            mass_kg=5.0,
            extra_metadata={"asset_source": "thin_covering"},
            support_surfaces=[
                _make_support_surface("drop_zone_surface", [0.0, 0.0, 0.006], [1.45, 1.25])
            ],
        ),
        "upper_floor_ramp": _scene_object_dict(
            object_id="upper_floor_ramp",
            name="Upper Floor Access Ramp",
            description="Wide 10.6-degree sloped ramp connecting lower floor (z=0) to upper floor (z=0.56m)",
            object_type="furniture",
            # Center X = (-1.80 + 1.20) / 2 = -0.30, Center Y = +1.76 (spans y in [+1.05, +2.47])
            translation=[-0.30, 1.76, 0.0],
            yaw_rad=-math.pi / 2.0,  # +Y local -> +X world (rises toward east upper floor!)
            sdf_path=ramp["sdf_path"],
            gltf_path=ramp["gltf_path"],
            bbox_min=ramp["bbox_min"],
            bbox_max=ramp["bbox_max"],
            material="painted_metal",
            mass_kg=160.0,
        ),
        "wheeled_utility_cart": _scene_object_dict(
            object_id="wheeled_utility_cart",
            name="Articraft Rolling Utility Cart",
            description="Two-tier rolling steel utility cart (14 kg) with 4 revolute wheels for moving boxes up the ramp",
            object_type="manipuland",
            translation=[0.18, -1.10, 0.0],
            yaw_rad=0.0,  # push handle on -X, rolls straight toward +X
            sdf_path=cart_sdf,
            gltf_path=cart_gltf,
            bbox_min=cart_raw.bbox_min,
            bbox_max=cart_raw.bbox_max,
            material="painted_metal",
            mass_kg=14.0,
            is_articulated=True,
        ),
    }

    for bid, pos, yaw, mass, _, _ in box_specs:
        ba = box_assets[bid]
        objects[bid] = _scene_object_dict(
            object_id=bid,
            name=f"Floor Cargo Box {bid.split('_')[-1]}",
            description=f"Cardboard shipping box #{bid.split('_')[-1]} ({mass:.1f} kg) starting on the lower floor",
            object_type="manipuland",
            translation=pos,
            yaw_rad=yaw,
            sdf_path=ba["sdf_path"],
            gltf_path=ba["gltf_path"],
            bbox_min=ba["bbox_min"],
            bbox_max=ba["bbox_max"],
            material="cardboard",
            mass_kg=mass,
        )

    _write_base_house_files(
        base_scene_dir=scene_dir,
        room_id=room_id,
        room_type="ramp_logistics_bay",
        house_prompt="Sunlit logistics bay with 4 cardboard boxes on the floor, a 4-wheeled rolling utility cart, and a wide 10.6-degree ramp connecting to an elevated upper floor",
        length_x=length_x,
        width_y=width_y,
        wall_height=wall_h,
        floor_mat_name="Concrete049",
        wall_mat_name="Bricks113A",
        objects=objects,
        windows=[
            {"wall_direction": "north", "x_center": -1.7, "width": 2.0, "height": 0.80, "sill_height": 2.35},
            {"wall_direction": "north", "x_center": 1.9, "width": 2.0, "height": 0.80, "sill_height": 2.35},
        ],
    )

    # 7. Export to MuJoCo + live physics gate + pose sync + Isaac Lab USD.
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
    sim_report = run_sim_export_subprocess(scene_dir, cfg=sim_cfg)

    # 8. Build Unitree G1 standing-verification scene (world coords = local + (length_x/2, width_y/2)).
    ox, oy = length_x / 2.0, width_y / 2.0
    g1_start_world = (-2.15 + ox, 0.25 + oy, 0.0)  # Open floor between boxes, cart, and ramp!
    standing_platforms = [
        StandingPlatformSpec(
            "upper_floor_ramp_landing",
            "upper_floor_deck",
            [round(2.15 + ox, 4), round(1.76 + oy, 4)],
            upper_z,
            [1.60, 1.40],
            0.0,
            -math.pi / 2.0,
            False,
        ),
        StandingPlatformSpec(
            "upper_floor_drop_zone",
            "upper_drop_zone_mat",
            [round(2.45 + ox, 4), round(-0.75 + oy, 4)],
            upper_z + 0.007,
            [1.45, 1.25],
            0.0,
            math.pi,
            False,
        ),
    ]

    g1_report: dict[str, Any] | None = None
    mujoco_xml = scene_dir / "mujoco" / "scene.xml"
    g1_xml = scene_dir / "mujoco" / "scene_with_g1.xml"
    if include_g1_preview and mujoco_xml.exists():
        build_scene_with_g1(
            env_scene_xml=mujoco_xml,
            output_xml_path=g1_xml,
            start_pose_xy_yaw=g1_start_world,
            standing_platforms=[asdict(p) for p in standing_platforms],
        )
        g1_report = verify_g1_standing_in_mujoco(g1_xml, duration_s=1.5)
        (scene_dir / "mujoco" / "g1_standing_report.json").write_text(
            json.dumps(g1_report, indent=2) + "\n", encoding="utf-8"
        )

    # 9. Photoreal Cycles OptiX + AgX Blender build & renders.
    photoreal_report: dict[str, Any] | None = None
    if render_photoreal:
        pb_cfg = PhotorealBlenderConfig(
            enabled=True,
            lighting_preset="daylight_sunny",
            samples=photoreal_samples,
            preview_resolution=(1280, 720),
            render_previews=True,
            pack_textures=True,
            seed=42,
        )
        photoreal_report = run_photoreal_blender_subprocess(scene_dir, cfg=pb_cfg)

    # 10. Planning manifest & occupancy grid (humanoid_g1).
    manifest_path = generate_planning_manifest(scene_dir=scene_dir, robot_preset="humanoid_g1")
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 11. Emit clean task_spec.json describing the 4-box cart+ramp delivery goal.
    task_spec = {
        "scene_id": scene_dir.name,
        "title": "Ramp & Cart Upper-Floor Box Delivery",
        "goal_description": (
            "Move all 4 cardboard boxes (cargo_box_1..4) from the lower concrete floor up the "
            "10.6-degree access ramp onto the elevated upper floor drop zone (z = 0.56 m). "
            "A 4-wheeled rolling utility cart (14 kg) is provided on the lower floor to transport "
            "multiple boxes up the ramp efficiently."
        ),
        "robot_preset": "humanoid_g1",
        "objects_to_move": [b[0] for b in box_specs],
        "helper_tool": "wheeled_utility_cart",
        "ramp_object": "upper_floor_ramp",
        "ramp_slope_deg": round(math.degrees(math.atan2(upper_z, ramp_run)), 2),
        "upper_floor_elevation_m": upper_z,
        "goal_zone_world_xy": [round(2.45 + ox, 3), round(-0.75 + oy, 3)],
        "goal_zone_size_xy": [1.45, 1.25],
        "standing_platforms": [asdict(p) for p in standing_platforms],
        "verification": {
            "mujoco_passed": bool(sim_report.mujoco_passed),
            "usd_passed": bool(sim_report.usd_passed),
            "g1_standing_passed": bool(g1_report.get("passed", False)) if g1_report else None,
            "manifest_verified": bool(manifest_data.get("verified", False)),
            "g1_keyframes": g1_report.get("keyframes") if g1_report else None,
        },
        "artifacts": {
            "mujoco_xml": "mujoco/scene.xml",
            "mujoco_scene_with_g1": "mujoco/scene_with_g1.xml" if g1_xml.exists() else None,
            "usd_scene": (
                str(Path(sim_report.usd_scene_path).relative_to(scene_dir))
                if sim_report.usd_scene_path and Path(sim_report.usd_scene_path).exists()
                else None
            ),
            "photoreal_blend": "photoreal/house_photoreal.blend",
            "photoreal_renders": [
                str(Path(p).relative_to(scene_dir))
                for p in (photoreal_report.get("rendered_previews", []) if photoreal_report else [])
                if Path(p).exists()
            ],
            "planning_manifest": "planning_manifest.json",
        },
    }
    (scene_dir / "task_spec.json").write_text(
        json.dumps(task_spec, indent=2) + "\n", encoding="utf-8"
    )
    return task_spec


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a 4-box + cart + ramp -> upper-floor delivery scene."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ramp_cart_delivery/scene_000"),
    )
    parser.add_argument("--photoreal-samples", type=int, default=64)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--fast-sdk-only", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    spec = build_ramp_cart_scene(
        output_dir=args.output_dir,
        fast_sdk_only=args.fast_sdk_only,
        photoreal_samples=args.photoreal_samples,
        render_photoreal=not args.no_render,
    )
    print(json.dumps(spec, indent=2))
    v = spec["verification"]
    ok = v["mujoco_passed"] and v["usd_passed"] and (v["g1_standing_passed"] is not False) and v["manifest_verified"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
