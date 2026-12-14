"""Unified CLI for MuJoCo export, live physics settling/gate, pose sync, and Isaac Lab USD."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from pathlib import Path
from typing import Any

from scenesmith.sim_export.collision_audit import audit_collisions
from scenesmith.sim_export.config import MuJoCoValidationConfig, SimExportReport
from scenesmith.sim_export.mujoco_exporter import (
    export_dmd_scene_to_mujoco,
    export_house_to_mujoco,
    export_sdf_to_mujoco,
    load_house_from_directory,
)
from scenesmith.sim_export.mujoco_validator import validate_and_settle_mujoco_scene
from scenesmith.sim_export.pose_sync import (
    bake_settled_poses_into_mjcf,
    sync_settled_poses_to_house_state,
)
from scenesmith.sim_export.usd_exporter import export_mujoco_to_isaac_usd

console_logger = logging.getLogger(__name__)


def run_export_pipeline(
    scene_dir: Path | None = None,
    sdf_path: Path | None = None,
    output_dir: Path | None = None,
    include_floor_plan: bool = True,
    weld_furniture: bool = True,
    export_both_weld_modes: bool = False,
    settle_in_mujoco: bool = True,
    sync_settled_poses: bool = True,
    export_usd: bool = True,
    apply_isaac_sim_fix: bool = True,
    upgrade_usd_pbr_materials: bool = True,
    validate_usd: bool = True,
    articulated_collision_mode: str = "preserve",
    validation_cfg: MuJoCoValidationConfig | None = None,
    static_sdf: bool = False,
) -> SimExportReport:
    """Execute end-to-end MuJoCo export, physics gate, pose sync, and Isaac Lab USD."""
    val_cfg = validation_cfg or MuJoCoValidationConfig(enabled=settle_in_mujoco)
    errors: list[str] = []
    metrics: dict[str, Any] = {}
    removed_ids: list[str] = []
    settled_state_path: Path | None = None

    if sdf_path is not None:
        sdf_resolved = sdf_path.resolve()
        out_dir = (output_dir or Path(f"/tmp/mujoco_{sdf_resolved.stem}")).resolve()
        scene_xml, body_map = export_sdf_to_mujoco(
            sdf_path=sdf_resolved,
            output_dir=out_dir,
            is_static=static_sdf,
            timestep=val_cfg.timestep_s,
        )
        scene_root = sdf_resolved.parent
    else:
        assert scene_dir is not None
        scene_root = scene_dir.resolve()
        out_dir = (output_dir or (scene_root / "mujoco")).resolve()
        house_state_path = scene_root / "combined_house" / "house_state.json"
        dmd_path = scene_root / "combined_house" / "house.dmd.yaml"

        if house_state_path.exists():
            house = load_house_from_directory(scene_root)
            scene_xml, body_map = export_house_to_mujoco(
                house=house,
                output_dir=out_dir,
                include_floor_plan=include_floor_plan,
                weld_furniture=weld_furniture,
                timestep=val_cfg.timestep_s,
            )
        elif dmd_path.exists():
            scene_xml, body_map = export_dmd_scene_to_mujoco(
                scene_dir=scene_root,
                dmd_path=dmd_path,
                output_dir=out_dir,
                include_floor_plan=include_floor_plan,
                weld_furniture=weld_furniture,
                timestep=val_cfg.timestep_s,
            )
        else:
            return SimExportReport(
                passed=False,
                scene_dir=str(scene_root),
                errors=[
                    f"Missing scene metadata: expected {house_state_path} or {dmd_path}"
                ],
            )

    # Live MuJoCo settling & physics gate.
    mujoco_passed = True
    physics_report_path: Path | None = None
    if settle_in_mujoco:
        physics_report = validate_and_settle_mujoco_scene(
            scene_xml_path=scene_xml,
            body_map_path=body_map,
            config=val_cfg,
            output_dir=out_dir,
        )
        physics_report_path = out_dir / "physics_report.json"
        settled_poses_path = out_dir / "settled_poses.json"

        unstable_manips = physics_report.get("unstable_manipulands", [])
        remove_bodies = (
            {u["body_name"] for u in unstable_manips}
            if val_cfg.remove_unstable_manipulands
            else set()
        )
        removed_ids = (
            [u["object_id"] for u in unstable_manips]
            if val_cfg.remove_unstable_manipulands
            else []
        )

        # Bake equilibrium poses back into MJCF (and re-verify clean settled frame 0!).
        if sync_settled_poses and settled_poses_path.exists():
            bake_settled_poses_into_mjcf(
                scene_xml_path=scene_xml,
                settled_poses_path=settled_poses_path,
                remove_body_names=remove_bodies,
            )
            if sdf_path is None:
                settled_state_path = sync_settled_poses_to_house_state(
                    scene_dir=scene_root,
                    settled_poses_path=settled_poses_path,
                    remove_unstable_manipulands=val_cfg.remove_unstable_manipulands,
                )

            # Re-verify baked MJCF if unstable bodies were removed to confirm clean equilibrium.
            if remove_bodies:
                audit_collisions(scene_xml)
                recheck_cfg = MuJoCoValidationConfig(
                    enabled=True,
                    settle_duration_s=1.0,
                    timestep_s=val_cfg.timestep_s,
                    perturbation_test=False,
                    max_initial_penetration_mm=val_cfg.max_initial_penetration_mm,
                    max_settle_linear_vel_mps=val_cfg.max_settle_linear_vel_mps,
                    max_settle_angular_vel_radps=val_cfg.max_settle_angular_vel_radps,
                    remove_unstable_manipulands=False,
                    sweep_articulated_joints=val_cfg.sweep_articulated_joints,
                )
                physics_report = validate_and_settle_mujoco_scene(
                    scene_xml_path=scene_xml,
                    body_map_path=body_map,
                    config=recheck_cfg,
                    output_dir=out_dir,
                )

        mujoco_passed = bool(physics_report.get("passed", False))
        metrics["mujoco"] = {
            "raw_initial_penetration_mm": physics_report.get(
                "raw_initial_penetration_mm"
            ),
            "final_penetration_mm": physics_report.get("final_penetration_mm"),
            "max_terminal_linear_vel_mps": physics_report.get(
                "max_terminal_linear_vel_mps"
            ),
            "max_terminal_angular_vel_radps": physics_report.get(
                "max_terminal_angular_vel_radps"
            ),
            "num_free_bodies": physics_report.get("num_free_bodies"),
            "num_removed_manipulands": len(removed_ids),
            "joint_sweep_count": len(physics_report.get("articulated_joint_sweep", [])),
        }
        if not mujoco_passed:
            errors.extend(physics_report.get("errors", []))

    # Optionally also export the opposite weld_furniture mode for convenience.
    if export_both_weld_modes and sdf_path is None:
        alt_dir = out_dir.parent / (
            "mujoco_furniture_dynamic" if weld_furniture else "mujoco_furniture_static"
        )
        state_file = (
            "house_state_settled.json"
            if (scene_root / "combined_house" / "house_state_settled.json").exists()
            else "house_state.json"
        )
        if (scene_root / "combined_house" / state_file).exists():
            alt_house = load_house_from_directory(scene_root, state_filename=state_file)
            export_house_to_mujoco(
                house=alt_house,
                output_dir=alt_dir,
                include_floor_plan=include_floor_plan,
                weld_furniture=not weld_furniture,
                timestep=val_cfg.timestep_s,
            )

    # Isaac Lab USD export + PBR upgrade + PhysX repair + validation.
    usd_passed = True
    usd_scene_path: str | None = None
    usd_report_path: str | None = None
    isaac_manifest_path: str | None = None
    if export_usd:
        try:
            usd_result = export_mujoco_to_isaac_usd(
                scene_xml_path=scene_xml,
                output_dir=out_dir,
                body_map_path=body_map,
                apply_isaac_sim_fix=apply_isaac_sim_fix,
                upgrade_pbr_materials=upgrade_usd_pbr_materials,
                validate_usd=validate_usd,
                articulated_collision_mode=articulated_collision_mode,
            )
            usd_scene_path = usd_result["usd_scene_path"]
            isaac_manifest_path = usd_result["isaac_manifest_path"]
            usd_report_path = str(out_dir / "usd" / "usd_validation_report.json")
            usd_val = usd_result.get("validation", {})
            usd_passed = bool(usd_val.get("passed", True))
            metrics["usd"] = {
                "pbr_upgrade": usd_result.get("pbr_upgrade_stats", {}),
                "repair": usd_result.get("repair_stats", {}),
                "validation": usd_val,
            }
            if not usd_passed:
                errors.extend(usd_val.get("errors", []))
        except Exception as exc:
            usd_passed = False
            errors.append(f"USD export failed: {exc}")

    overall_passed = mujoco_passed and usd_passed and len(errors) == 0
    return SimExportReport(
        passed=overall_passed,
        scene_dir=str(scene_root),
        mujoco_xml_path=str(scene_xml),
        usd_scene_path=usd_scene_path,
        settled_state_path=str(settled_state_path) if settled_state_path else None,
        physics_report_path=str(physics_report_path) if physics_report_path else None,
        usd_report_path=usd_report_path,
        isaac_manifest_path=isaac_manifest_path,
        mujoco_passed=mujoco_passed,
        usd_passed=usd_passed,
        removed_object_ids=removed_ids,
        errors=errors,
        metrics=metrics,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Export SceneSmith scenes to verified MuJoCo MJCF and Isaac Lab USD."
    )
    parser.add_argument("scene_path", type=Path, nargs="?", help="Path to scene_NNN dir")
    parser.add_argument("--sdf", type=Path, default=None, help="Standalone SDF path")
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--no-floor-plan", action="store_true")
    parser.add_argument("--weld-furniture", action="store_true")
    parser.add_argument("--export-both-weld-modes", action="store_true")
    parser.add_argument("--skip-settle", action="store_true")
    parser.add_argument("--settle-duration", type=float, default=2.5)
    parser.add_argument("--no-perturbation-test", action="store_true")
    parser.add_argument("--max-initial-penetration-mm", type=float, default=3.0)
    parser.add_argument("--max-lin-vel", type=float, default=0.03)
    parser.add_argument("--max-ang-vel", type=float, default=0.15)
    parser.add_argument("--keep-unstable-manipulands", action="store_true")
    parser.add_argument("--skip-joint-sweep", action="store_true")
    parser.add_argument("--no-sync-poses", action="store_true")
    parser.add_argument("--usd", action="store_true")
    parser.add_argument("--skip-isaac-sim-fix", action="store_true")
    parser.add_argument("--skip-usd-pbr-upgrade", action="store_true")
    parser.add_argument("--skip-usd-validation", action="store_true")
    parser.add_argument(
        "--articulated-collision-mode",
        choices=("preserve", "convex-hull", "convex-decomposition"),
        default="preserve",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.scene_path is None and args.sdf is None:
        parser.error("Either scene_path or --sdf must be specified")

    val_cfg = MuJoCoValidationConfig(
        enabled=not args.skip_settle,
        settle_duration_s=args.settle_duration,
        perturbation_test=not args.no_perturbation_test,
        max_initial_penetration_mm=args.max_initial_penetration_mm,
        max_settle_linear_vel_mps=args.max_lin_vel,
        max_settle_angular_vel_radps=args.max_ang_vel,
        remove_unstable_manipulands=not args.keep_unstable_manipulands,
        sweep_articulated_joints=not args.skip_joint_sweep,
    )

    report = run_export_pipeline(
        scene_dir=args.scene_path,
        sdf_path=args.sdf,
        output_dir=args.output,
        include_floor_plan=not args.no_floor_plan,
        weld_furniture=args.weld_furniture,
        export_both_weld_modes=args.export_both_weld_modes,
        settle_in_mujoco=not args.skip_settle,
        sync_settled_poses=not args.no_sync_poses,
        export_usd=args.usd,
        apply_isaac_sim_fix=not args.skip_isaac_sim_fix,
        upgrade_usd_pbr_materials=not args.skip_usd_pbr_upgrade,
        validate_usd=not args.skip_usd_validation,
        articulated_collision_mode=args.articulated_collision_mode,
        validation_cfg=val_cfg,
        static_sdf=args.static,
    )

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
