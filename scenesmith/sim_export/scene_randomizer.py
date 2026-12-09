"""Parametric scene multiplier and domain randomizer for robot planning datasets.

Takes a verified base scene directory and cheaply synthesizes N physically
plausible variants by:
1. Perturbing manipuland XY + yaw poses collision-free within their parent
   support surfaces (preserving exact surface contact plane height).
2. Optionally dropping a random subset of manipulands for clutter diversity.
3. Sampling AmbientCG floor/wall material swaps when ``data/materials/`` is
   available.
4. Cycling physically based lighting presets for Blender photoreal rendering.
5. Re-running live MuJoCo settling + pose sync + Isaac Lab USD validation +
   optional photoreal Blender + ``planning_manifest.json`` on every variant.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import random

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

console_logger = logging.getLogger(__name__)

_INDOOR_LIGHTING_PRESETS = [
    "daylight_sunny",
    "daylight_overcast",
    "golden_hour",
    "evening_interior",
]
_INDUSTRIAL_LIGHTING_PRESETS = [
    "industrial_bright",
    "daylight_sunny",
    "golden_hour",
    "evening_interior",
    "daylight_overcast",
]

_SYMLINK_ENTRIES = (
    "generated_assets",
    "floor_plans",
    "room_geometry",
    "materials",
    "package.xml",
    "house_layout.json",
)


@dataclass
class RandomizationConfig:
    """Knobs controlling parametric scene variant generation."""

    num_variants: int = 5
    seed: int = 42
    max_xy_jitter_m: float = 0.14
    full_surface_resample_prob: float = 0.25
    cross_surface_reassign_prob: float = 0.35
    max_yaw_jitter_rad: float = math.pi
    drop_manipuland_prob: float = 0.12
    min_clearance_between_manipulands_m: float = 0.03
    z_lift_margin_m: float = 0.002
    swap_room_materials: bool = True
    materials_library_dir: str = "data/materials"
    randomize_lighting: bool = True
    run_sim_export: bool = True
    weld_furniture: bool = True
    export_usd: bool = True
    run_photoreal_blender: bool = False
    photoreal_samples: int = 64
    photoreal_resolution: tuple[int, int] = (1280, 720)
    generate_manifest: bool = True
    robot_preset: str = "mobile_manipulator"


@dataclass
class VariantResult:
    """Outcome summary for a single randomized scene variant."""

    variant_id: str
    variant_dir: str
    seed: int
    lighting_preset: str
    num_manipulands_moved: int = 0
    num_manipulands_dropped: int = 0
    swapped_materials: dict[str, dict[str, str]] = field(default_factory=dict)
    sim_passed: bool | None = None
    usd_passed: bool | None = None
    manifest_verified: bool | None = None
    manifest_path: str | None = None
    errors: list[str] = field(default_factory=list)


def _quat_wxyz_to_matrix(q: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.eye(3)
    w, x, y, z = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _matrix_to_quat_wxyz(R: np.ndarray) -> list[float]:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return [float(v) for v in q]


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _discover_ambientcg_materials(materials_dir: Path) -> dict[str, list[Path]]:
    """Group available AmbientCG material directories into floor and wall candidates."""
    groups: dict[str, list[Path]] = {"floor": [], "wall": []}
    if not materials_dir.exists():
        return groups

    for entry in sorted(materials_dir.iterdir()):
        if not entry.is_dir():
            continue
        # Must contain at least a color texture to be usable.
        has_color = any(entry.glob("*Color*.jpg")) or any(entry.glob("*Color*.png"))
        if not has_color:
            continue
        lname = entry.name.lower()
        if any(
            k in lname
            for k in (
                "woodfloor",
                "planks",
                "tile",
                "carpet",
                "concrete",
                "terrazzo",
                "paving",
                "asphalt",
                "wood",
            )
        ):
            groups["floor"].append(entry)
        if any(
            k in lname
            for k in ("plaster", "brick", "paint", "concrete", "wallpaper", "clay", "metal")
        ):
            groups["wall"].append(entry)
    return groups


def _materialize_variant_skeleton(base_scene_dir: Path, variant_dir: Path) -> None:
    """Create a lightweight variant directory sharing read-only mesh folders via symlinks."""
    variant_dir.mkdir(parents=True, exist_ok=True)
    for name in _SYMLINK_ENTRIES:
        src = base_scene_dir / name
        dst = variant_dir / name
        if src.exists() and not dst.exists():
            os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
    # Also symlink per-room directories if present (e.g., room_warehouse).
    for child in base_scene_dir.iterdir():
        if child.is_dir() and child.name.startswith("room_"):
            dst = variant_dir / child.name
            if not dst.exists():
                os.symlink(child.resolve(), dst, target_is_directory=True)


def _footprint_radius_xy(obj_data: dict[str, Any]) -> float:
    bmin = obj_data.get("bbox_min")
    bmax = obj_data.get("bbox_max")
    if bmin is None or bmax is None:
        return 0.12
    dx = float(bmax[0] - bmin[0])
    dy = float(bmax[1] - bmin[1])
    return max(0.03, 0.5 * math.hypot(dx, dy))


def _randomize_house_state_dict(
    base_state: dict[str, Any],
    rng: random.Random,
    cfg: RandomizationConfig,
    available_materials: dict[str, list[Path]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a randomized copy of ``house_state.json`` and mutation statistics."""
    state = copy.deepcopy(base_state)
    rooms_dict: dict[str, Any] = state.get("rooms") or {}
    layout = state.get("layout") or {}

    moved_count = 0
    dropped_count = 0
    swapped_materials: dict[str, dict[str, str]] = {}

    for room_id, room_data in rooms_dict.items():
        objects: dict[str, Any] = room_data.get("objects") or {}

        # Index support surfaces for this room.
        surfaces: dict[str, dict[str, Any]] = {}
        for obj in objects.values():
            for surf in obj.get("support_surfaces") or []:
                sid = str(surf.get("surface_id", ""))
                if sid:
                    surfaces[sid] = surf

        # Collect movable manipulands on surfaces.
        surface_groups: dict[str, list[str]] = {}
        all_manips: list[str] = []
        for oid, obj in objects.items():
            if obj.get("object_type") != "manipuland":
                continue
            meta = obj.get("metadata") or {}
            if meta.get("composite_type") or meta.get("asset_source") == "thin_covering":
                continue
            all_manips.append(oid)
            placement = obj.get("placement_info") or {}
            sid = placement.get("parent_surface_id")
            if sid and sid in surfaces:
                surface_groups.setdefault(str(sid), []).append(oid)

        # Optionally drop a random subset of manipulands (never drop the last one).
        dropped_ids: set[str] = set()
        if len(all_manips) > 1 and cfg.drop_manipuland_prob > 0.0:
            for oid in list(all_manips):
                if len(all_manips) - len(dropped_ids) <= 1:
                    break
                if rng.random() < cfg.drop_manipuland_prob:
                    dropped_ids.add(oid)
                    objects.pop(oid, None)
                    dropped_count += 1

        # Optionally reassign manipulands onto other compatible support surfaces
        # (e.g., moving cartons between pallet and upper/middle/lower rack shelves).
        reassigned_oids: set[str] = set()
        if len(surfaces) > 1 and cfg.cross_surface_reassign_prob > 0.0:
            all_sids = list(surfaces.keys())
            for sid in list(surface_groups.keys()):
                for oid in list(surface_groups[sid]):
                    if oid in dropped_ids or oid not in objects:
                        continue
                    if rng.random() >= cfg.cross_surface_reassign_prob:
                        continue
                    obj = objects[oid]
                    r_obj = _footprint_radius_xy(obj)
                    bmin_o = obj.get("bbox_min") or [0, 0, 0]
                    bmax_o = obj.get("bbox_max") or [0.1, 0.1, 0.1]
                    obj_h = float(bmax_o[2] - bmin_o[2])
                    compat_targets = []
                    for tgt_sid in all_sids:
                        if tgt_sid == sid:
                            continue
                        ts = surfaces[tgt_sid]
                        tbmin = ts.get("bounding_box_min") or [0, 0, 0]
                        tbmax = ts.get("bounding_box_max") or [0, 0, 0]
                        tw = float(tbmax[0] - tbmin[0])
                        td = float(tbmax[1] - tbmin[1])
                        th = float(tbmax[2] - tbmin[2])
                        if tw > 2.0 * (r_obj + 0.04) and td > 2.0 * (r_obj + 0.04) and th >= obj_h + 0.02:
                            compat_targets.append(tgt_sid)
                    if compat_targets:
                        new_sid = rng.choice(compat_targets)
                        surface_groups[sid].remove(oid)
                        surface_groups.setdefault(new_sid, []).append(oid)
                        reassigned_oids.add(oid)
                        if isinstance(obj.get("placement_info"), dict):
                            obj["placement_info"]["parent_surface_id"] = new_sid

        # Perturb manipulands per support surface with collision-free circle checks.
        for sid, oids in surface_groups.items():
            active_oids = [oid for oid in oids if oid not in dropped_ids and oid in objects]
            if not active_oids:
                continue
            surf = surfaces[sid]
            stf = surf.get("transform") or {}
            t_s = np.asarray(stf.get("translation", [0.0, 0.0, 0.0]), dtype=float)
            R_s = _quat_wxyz_to_matrix(stf.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0]))
            sbmin = surf.get("bounding_box_min") or [-0.3, -0.3, 0.0]
            sbmax = surf.get("bounding_box_max") or [0.3, 0.3, 0.3]

            # Place larger footprints first for higher packing success.
            active_oids.sort(key=lambda k: _footprint_radius_xy(objects[k]), reverse=True)
            placed_circles: list[tuple[float, float, float]] = []

            for oid in active_oids:
                obj = objects[oid]
                tf = obj.get("transform") or {}
                t_orig = np.asarray(tf.get("translation", [0.0, 0.0, 0.0]), dtype=float)
                R_orig = _quat_wxyz_to_matrix(
                    tf.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0])
                )

                # Express original object pose in surface local frame.
                is_reassigned = oid in reassigned_oids
                if is_reassigned:
                    p_local_orig = np.array([0.0, 0.0, 0.0], dtype=float)
                    z_local = 0.0
                else:
                    p_local_orig = R_s.T @ (t_orig - t_s)
                    z_local = float(p_local_orig[2])
                r_obj = _footprint_radius_xy(obj)

                # Safe interior box inside support surface (clear of rack posts/edges).
                margin = r_obj + 0.04
                x_lo = float(sbmin[0]) + margin
                x_hi = float(sbmax[0]) - margin
                y_lo = float(sbmin[1]) + margin
                y_hi = float(sbmax[1]) - margin

                accepted_xy: tuple[float, float] | None = None
                if x_lo <= x_hi and y_lo <= y_hi:
                    for _ in range(45):
                        if is_reassigned or rng.random() < cfg.full_surface_resample_prob:
                            cx = rng.uniform(x_lo, x_hi)
                            cy = rng.uniform(y_lo, y_hi)
                        else:
                            cx = float(
                                np.clip(
                                    p_local_orig[0]
                                    + rng.uniform(
                                        -cfg.max_xy_jitter_m, cfg.max_xy_jitter_m
                                    ),
                                    x_lo,
                                    x_hi,
                                )
                            )
                            cy = float(
                                np.clip(
                                    p_local_orig[1]
                                    + rng.uniform(
                                        -cfg.max_xy_jitter_m, cfg.max_xy_jitter_m
                                    ),
                                    y_lo,
                                    y_hi,
                                )
                            )
                        collision = any(
                            math.hypot(cx - px, cy - py)
                            < (r_obj + pr + cfg.min_clearance_between_manipulands_m)
                            for px, py, pr in placed_circles
                        )
                        if not collision:
                            accepted_xy = (cx, cy)
                            break

                if accepted_xy is None:
                    # Keep original XY if surface is tightly packed.
                    placed_circles.append(
                        (float(p_local_orig[0]), float(p_local_orig[1]), r_obj)
                    )
                    continue

                nx, ny = accepted_xy
                placed_circles.append((nx, ny, r_obj))

                delta_yaw = rng.uniform(-cfg.max_yaw_jitter_rad, cfg.max_yaw_jitter_rad)
                t_new = t_s + R_s @ np.array(
                    [nx, ny, z_local + cfg.z_lift_margin_m], dtype=float
                )
                # Rotate around surface Z normal while preserving object upright alignment.
                R_new = R_s @ _rot_z(delta_yaw) @ R_s.T @ R_orig

                obj["transform"] = {
                    "translation": [float(t_new[0]), float(t_new[1]), float(t_new[2])],
                    "rotation_wxyz": _matrix_to_quat_wxyz(R_new),
                }
                if isinstance(obj.get("placement_info"), dict):
                    obj["placement_info"]["position_2d"] = [round(nx, 5), round(ny, 5)]
                    orig_rot2d = float(obj["placement_info"].get("rotation_2d", 0.0))
                    obj["placement_info"]["rotation_2d"] = round(
                        orig_rot2d + delta_yaw, 5
                    )
                moved_count += 1

    # Optionally swap AmbientCG floor/wall materials for visual domain randomization.
    if cfg.swap_room_materials and (
        available_materials.get("floor") or available_materials.get("wall")
    ):
        room_mats = layout.setdefault("room_materials", {})
        for room_id in rooms_dict.keys():
            rm = room_mats.setdefault(room_id, {})
            swapped_materials[room_id] = {}
            if available_materials.get("floor"):
                chosen_floor = rng.choice(available_materials["floor"])
                rm["floor_material"] = {
                    "path": str(chosen_floor.resolve()),
                    "material_id": chosen_floor.name,
                    "texture_scale": None,
                }
                swapped_materials[room_id]["floor"] = chosen_floor.name
            if available_materials.get("wall"):
                chosen_wall = rng.choice(available_materials["wall"])
                rm["wall_material"] = {
                    "path": str(chosen_wall.resolve()),
                    "material_id": chosen_wall.name,
                    "texture_scale": None,
                }
                swapped_materials[room_id]["wall"] = chosen_wall.name

    stats = {
        "num_manipulands_moved": moved_count,
        "num_manipulands_dropped": dropped_count,
        "swapped_materials": swapped_materials,
    }
    return state, stats


def _has_local_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


def randomize_scene_variants(
    base_scene_dir: Path,
    output_root: Path,
    config: RandomizationConfig | None = None,
    base_state_path: Path | None = None,
) -> list[VariantResult]:
    """Multiply a base SceneSmith scene into ``config.num_variants`` verified variants."""
    cfg = config or RandomizationConfig()
    base_root = Path(base_scene_dir).resolve()
    out_root = Path(output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    resolved_state = base_state_path
    if resolved_state is None:
        for cand in (
            base_root / "combined_house" / "house_state_settled.json",
            base_root / "combined_house" / "house_state.json",
            base_root / "combined_house_stocked" / "house_state.json",
        ):
            if cand.exists():
                resolved_state = cand
                break
    if resolved_state is None or not resolved_state.exists():
        raise FileNotFoundError(
            f"Could not locate house_state JSON under {base_root}"
        )

    base_state = json.loads(resolved_state.read_text(encoding="utf-8"))
    house_prompt = str((base_state.get("layout") or {}).get("house_prompt", "")).lower()
    is_industrial = any(
        kw in house_prompt
        for kw in ("warehouse", "factory", "industrial", "workcell", "pallet", "rack")
    )
    lighting_pool = (
        _INDUSTRIAL_LIGHTING_PRESETS if is_industrial else _INDOOR_LIGHTING_PRESETS
    )

    mat_dir = Path(cfg.materials_library_dir)
    if not mat_dir.is_absolute():
        repo_root = Path(__file__).resolve().parents[2]
        mat_dir = repo_root / mat_dir
    available_materials = (
        _discover_ambientcg_materials(mat_dir)
        if cfg.swap_room_materials
        else {"floor": [], "wall": []}
    )

    use_in_process_mj = _has_local_mujoco()
    results: list[VariantResult] = []

    for idx in range(cfg.num_variants):
        vseed = cfg.seed + idx * 9973
        rng = random.Random(vseed)
        variant_id = f"{base_root.name}_var_{idx:03d}"
        variant_dir = out_root / variant_id

        _materialize_variant_skeleton(base_root, variant_dir)
        combined_dir = variant_dir / "combined_house"
        combined_dir.mkdir(parents=True, exist_ok=True)

        variant_state, mut_stats = _randomize_house_state_dict(
            base_state=base_state,
            rng=rng,
            cfg=cfg,
            available_materials=available_materials,
        )
        lighting_preset = (
            lighting_pool[idx % len(lighting_pool)]
            if cfg.randomize_lighting
            else lighting_pool[0]
        )

        (combined_dir / "house_state.json").write_text(
            json.dumps(variant_state, indent=2) + "\n", encoding="utf-8"
        )
        (variant_dir / "randomization_metadata.json").write_text(
            json.dumps(
                {
                    "base_scene_dir": str(base_root),
                    "variant_id": variant_id,
                    "seed": vseed,
                    "lighting_preset": lighting_preset,
                    **mut_stats,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        vres = VariantResult(
            variant_id=variant_id,
            variant_dir=str(variant_dir),
            seed=vseed,
            lighting_preset=lighting_preset,
            num_manipulands_moved=int(mut_stats["num_manipulands_moved"]),
            num_manipulands_dropped=int(mut_stats["num_manipulands_dropped"]),
            swapped_materials=mut_stats["swapped_materials"],
        )

        # Stage 1: Live MuJoCo settling + pose sync + Isaac Lab USD export/validation.
        if cfg.run_sim_export:
            try:
                if use_in_process_mj:
                    from scenesmith.sim_export.cli import run_export_pipeline

                    report = run_export_pipeline(
                        scene_dir=variant_dir,
                        weld_furniture=cfg.weld_furniture,
                        settle_in_mujoco=True,
                        sync_settled_poses=True,
                        export_usd=cfg.export_usd,
                        apply_isaac_sim_fix=True,
                        upgrade_usd_pbr_materials=True,
                        validate_usd=True,
                    )
                    vres.sim_passed = report.mujoco_passed
                    vres.usd_passed = report.usd_passed
                    if report.errors:
                        vres.errors.extend(report.errors)
                else:
                    from scenesmith.sim_export.config import SimExportConfig
                    from scenesmith.sim_export.runner import run_sim_export_subprocess

                    sim_cfg = SimExportConfig(
                        enabled=True,
                        weld_furniture=cfg.weld_furniture,
                        export_usd=cfg.export_usd,
                    )
                    report = run_sim_export_subprocess(
                        scene_dir=variant_dir, cfg=sim_cfg
                    )
                    vres.sim_passed = report.mujoco_passed
                    vres.usd_passed = report.usd_passed
                    if report.errors:
                        vres.errors.extend(report.errors)
            except Exception as exc:
                vres.sim_passed = False
                vres.errors.append(f"sim_export failed: {exc}")

        # Stage 2: Optional photorealistic Blender assembly & Cycles rendering.
        if cfg.run_photoreal_blender:
            try:
                from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
                from scenesmith.photoreal_blender.scene_assembler import (
                    run_photoreal_blender_subprocess,
                )

                pr_cfg = PhotorealBlenderConfig(
                    enabled=True,
                    lighting_preset=lighting_preset,
                    samples=cfg.photoreal_samples,
                    preview_resolution=list(cfg.photoreal_resolution),
                )
                run_photoreal_blender_subprocess(scene_dir=variant_dir, cfg=pr_cfg)
            except Exception as exc:
                vres.errors.append(f"photoreal_blender failed: {exc}")

        # Stage 3: Robot planning manifest & occupancy grid.
        if cfg.generate_manifest:
            try:
                from scenesmith.robot_planning.manifest import (
                    generate_planning_manifest,
                )

                mpath = generate_planning_manifest(
                    scene_dir=variant_dir,
                    robot_preset=cfg.robot_preset,
                )
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                vres.manifest_path = str(mpath)
                vres.manifest_verified = bool(mdata.get("verified", False))
            except Exception as exc:
                vres.errors.append(f"planning_manifest failed: {exc}")

        results.append(vres)
        console_logger.info(
            f"Variant {variant_id}: moved={vres.num_manipulands_moved}, "
            f"dropped={vres.num_manipulands_dropped}, sim={vres.sim_passed}, "
            f"usd={vres.usd_passed}, verified={vres.manifest_verified}"
        )

    summary_path = out_root / "variants_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "base_scene_dir": str(base_root),
                "num_variants": len(results),
                "num_verified": sum(1 for r in results if r.manifest_verified),
                "variants": [asdict(r) for r in results],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return results
