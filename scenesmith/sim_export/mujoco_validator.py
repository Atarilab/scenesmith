"""Live MuJoCo physics plausibility gate, settling, and articulated joint audit.

Validates an exported MuJoCo scene (``scene.xml`` + ``mujoco_body_map.json``)
by running actual physics simulation:
1. Model compile & positive-inertia/mass verification.
2. Initial static contact depth audit at t = 0 (with optional small vertical
   depenetration lift for micro-penetrating free bodies).
3. Gravity settling to static equilibrium + optional gentle lateral perturbation
   test to catch precariously balanced objects.
4. Detection of fallen/clipped/toppled bodies and optional pruning of unstable
   manipulands.
5. Articulated joint sweep test verifying non-fixed joints can travel across
   their authored range without self-collision lockup or NaN.
6. Emits ``physics_report.json`` and ``settled_poses.json`` for exact pose
   sync-back across Drake, MuJoCo, Isaac Lab USD, and Blender.
"""

from __future__ import annotations

import json
import logging

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from scenesmith.sim_export.config import MuJoCoValidationConfig

console_logger = logging.getLogger(__name__)


def _quat_to_up_z(quat_wxyz: np.ndarray) -> float:
    """Return world Z component of a body's local +Z axis from wxyz quaternion."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    return float(1.0 - 2.0 * (x * x + y * y))


def _tilt_angle_deg(q_initial: np.ndarray, q_final: np.ndarray) -> float:
    """Compute tilt change (deviation from initial up axis) in degrees."""
    def _up_vec(q: np.ndarray) -> np.ndarray:
        w, x, y, z = q
        return np.array(
            [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
            dtype=float,
        )

    u0 = _up_vec(q_initial)
    u1 = _up_vec(q_final)
    n0, n1 = np.linalg.norm(u0), np.linalg.norm(u1)
    if n0 < 1e-9 or n1 < 1e-9:
        return 0.0
    cos_ang = float(np.clip(np.dot(u0, u1) / (n0 * n1), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_ang)))


def _find_free_bodies(model: mujoco.MjModel) -> dict[str, tuple[int, int, int]]:
    """Return mapping of body_name -> (body_id, qpos_adr, dof_adr) for free bodies."""
    free_bodies: dict[str, tuple[int, int, int]] = {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        bid = int(model.jnt_bodyid[jid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if bname:
            free_bodies[bname] = (
                bid,
                int(model.jnt_qposadr[jid]),
                int(model.jnt_dofadr[jid]),
            )
    return free_bodies


def _measure_active_contacts(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[float, list[dict[str, Any]]]:
    """Return (worst_penetration_mm, penetrating_pairs_list) at current state."""
    worst_depth_m = 0.0
    pairs: list[dict[str, Any]] = []
    for cid in range(data.ncon):
        con = data.contact[cid]
        if con.dist >= 0.0:
            continue
        depth_m = float(-con.dist)
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if b1 == b2:
            continue
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body_{b1}"
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body_{b2}"
        if depth_m > worst_depth_m:
            worst_depth_m = depth_m
        if depth_m > 0.0005:
            pairs.append(
                {
                    "body_a": n1,
                    "body_b": n2,
                    "depth_mm": round(depth_m * 1000.0, 3),
                }
            )
    pairs.sort(key=lambda item: item["depth_mm"], reverse=True)
    return worst_depth_m * 1000.0, pairs[:25]


def _attempt_initial_depenetration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    free_bodies: dict[str, tuple[int, int, int]],
    max_lift_m: float,
) -> dict[str, float]:
    """Lift micro-penetrating free bodies upward along +Z to clear initial overlap.

    Runs up to 8 lightweight passes. Only adjusts free bodies whose active
    contact penetration exceeds 0.5 mm, capped at ``max_lift_m``.
    """
    if max_lift_m <= 0.0 or not free_bodies:
        return {}

    body_id_to_name = {bid: name for name, (bid, _, _) in free_bodies.items()}
    # Map descendant bodies to their free-joint ancestor body.
    descendant_to_free: dict[int, str] = {}
    for bid in range(model.nbody):
        cur = bid
        while cur > 0:
            if cur in body_id_to_name:
                descendant_to_free[bid] = body_id_to_name[cur]
                break
            cur = int(model.body_parentid[cur])

    total_lifted: dict[str, float] = {}
    for _ in range(8):
        mujoco.mj_forward(model, data)
        lift_needed: dict[str, float] = {}
        for cid in range(data.ncon):
            con = data.contact[cid]
            if con.dist >= -0.0005:
                continue
            depth = float(-con.dist)
            b1 = int(model.geom_bodyid[int(con.geom1)])
            b2 = int(model.geom_bodyid[int(con.geom2)])
            f1 = descendant_to_free.get(b1)
            f2 = descendant_to_free.get(b2)
            # Lift the free body (or the higher one if both are free).
            target_free = None
            if f1 and not f2:
                target_free = f1
            elif f2 and not f1:
                target_free = f2
            elif f1 and f2 and f1 != f2:
                z1 = float(data.xpos[free_bodies[f1][0], 2])
                z2 = float(data.xpos[free_bodies[f2][0], 2])
                target_free = f1 if z1 >= z2 else f2
            if target_free is not None:
                lift_needed[target_free] = max(lift_needed.get(target_free, 0.0), depth)

        if not lift_needed:
            break

        any_moved = False
        for bname, depth in lift_needed.items():
            already = total_lifted.get(bname, 0.0)
            remaining = max_lift_m - already
            if remaining <= 1e-5:
                continue
            step_lift = min(depth + 0.0005, remaining)
            _, qadr, _ = free_bodies[bname]
            data.qpos[qadr + 2] += step_lift
            total_lifted[bname] = already + step_lift
            any_moved = True
        if not any_moved:
            break

    mujoco.mj_forward(model, data)
    return {k: round(v * 1000.0, 3) for k, v in total_lifted.items()}


def _sweep_articulated_joints(
    model: mujoco.MjModel,
    base_qpos: np.ndarray,
    min_travel_fraction: float,
) -> list[dict[str, Any]]:
    """Verify every hinge/slide articulated joint can move across its authored range."""
    results: list[dict[str, Any]] = []
    for jid in range(model.njnt):
        jtype = model.jnt_type[jid]
        if jtype not in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            continue

        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        limited = bool(model.jnt_limited[jid])
        if limited:
            low, high = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
        else:
            low, high = -0.5, 0.5
        span = abs(high - low)
        if span < 1e-4:
            continue

        target = high if abs(high - base_qpos[qadr]) >= abs(low - base_qpos[qadr]) else low
        direction = 1.0 if target > base_qpos[qadr] else -1.0

        data = mujoco.MjData(model)
        data.qpos[:] = base_qpos
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        start_q = float(data.qpos[qadr])
        nan_hit = False
        # Compute exact effective inertia along this DOF from MuJoCo's mass matrix
        # so both 20g light-switch toggles and heavy steel doors sweep smoothly
        # with critically damped, unconditionally stable PD gains.
        M_full = np.zeros((model.nv, model.nv), dtype=float)
        mujoco.mj_fullM(model, M_full, data.qM)
        m_eff = max(float(M_full[dadr, dadr]), 1e-4)
        damping_val = float(model.dof_damping[dadr])
        frictionloss_val = float(model.dof_frictionloss[dadr])
        omega = 16.0
        kp = max(m_eff * (omega * omega), damping_val * 4.0, 0.25)
        if not limited:
            # Continuous joints (e.g. rolling cart wheels supporting chassis weight)
            # need sufficient torque to overcome static floor friction during sweep.
            kp = max(kp, 20.0)
        kd = 2.0 * m_eff * omega
        max_frc = max(60.0, m_eff * 25.0 + damping_val * 2.0)
        steps = int(round(1.0 / max(float(model.opt.timestep), 1e-4)))
        max_reached = start_q

        for _ in range(steps):
            err = target - float(data.qpos[qadr])
            vel = float(data.qvel[dadr])
            bias = float(data.qfrc_bias[dadr])
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dadr] = np.clip(
                bias + kp * err - kd * vel, -max_frc, max_frc
            )
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                nan_hit = True
                break
            if direction > 0:
                max_reached = max(max_reached, float(data.qpos[qadr]))
            else:
                max_reached = min(max_reached, float(data.qpos[qadr]))

        achieved = abs(max_reached - start_q)
        denom = max(abs(target - start_q), 1e-4)
        travel_fraction = float(np.clip(achieved / denom, 0.0, 1.0))
        intentionally_restricted = (
            (limited and span <= 0.08)
            or damping_val >= 15.0
            or frictionloss_val >= 5.0
        )
        passed_joint = (not nan_hit) and (
            intentionally_restricted or (travel_fraction >= min_travel_fraction)
        )
        results.append(
            {
                "joint_name": jname,
                "type": "hinge" if jtype == mujoco.mjtJoint.mjJNT_HINGE else "slide",
                "range": [round(low, 4), round(high, 4)],
                "damping": round(damping_val, 3),
                "frictionloss": round(frictionloss_val, 3),
                "intentionally_restricted": intentionally_restricted,
                "start_q": round(start_q, 4),
                "target_q": round(target, 4),
                "achieved_q": round(max_reached, 4),
                "travel_fraction": round(travel_fraction, 3),
                "nan_hit": nan_hit,
                "passed": passed_joint,
            }
        )
    return results


def validate_and_settle_mujoco_scene(
    scene_xml_path: Path,
    body_map_path: Path | None = None,
    config: MuJoCoValidationConfig | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run live MuJoCo validation, gravity settling, perturbation, and joint sweep.

    Writes ``physics_report.json`` and ``settled_poses.json`` to ``output_dir``
    (defaulting to ``scene_xml_path.parent``) and returns the report dictionary.
    """
    cfg = config or MuJoCoValidationConfig()
    out_dir = output_dir or scene_xml_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    body_map_data: dict[str, Any] = {}
    if body_map_path and body_map_path.exists():
        body_map_data = json.loads(body_map_path.read_text(encoding="utf-8"))
    bodies_meta: dict[str, dict[str, Any]] = body_map_data.get("bodies", {})

    errors: list[str] = []
    warnings_list: list[str] = []

    try:
        model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
    except Exception as exc:
        report = {
            "passed": False,
            "scene_xml": str(scene_xml_path),
            "errors": [f"MuJoCo failed to compile {scene_xml_path.name}: {exc}"],
        }
        (out_dir / "physics_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report

    model.opt.timestep = cfg.timestep_s
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Check mass & inertia validity on dynamic bodies.
    free_bodies = _find_free_bodies(model)
    bad_inertia_bodies: list[str] = []
    for bname, (bid, _, _) in free_bodies.items():
        if model.body_mass[bid] <= 0 or not np.all(model.body_inertia[bid] > 0):
            bad_inertia_bodies.append(bname)
    if bad_inertia_bodies:
        errors.append(
            f"Dynamic bodies with non-positive mass/inertia: {bad_inertia_bodies}"
        )

    raw_pen_mm, raw_pairs = _measure_active_contacts(model, data)
    lifted_bodies_mm = _attempt_initial_depenetration(
        model, data, free_bodies, max_lift_m=cfg.auto_depenetrate_max_lift_mm / 1000.0
    )
    init_pen_mm, init_pairs = _measure_active_contacts(model, data)

    # Record initial states for all free bodies (after any micro-depenetration).
    initial_qpos = data.qpos.copy()
    initial_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, (_, qadr, _) in free_bodies.items():
        initial_poses[bname] = (
            data.qpos[qadr : qadr + 3].copy(),
            data.qpos[qadr + 3 : qadr + 7].copy(),
        )

    # Gravity settling simulation.
    dt = max(float(model.opt.timestep), 1e-4)
    settle_steps = max(1, int(round(cfg.settle_duration_s / dt)))
    nan_occurred = False
    max_warning_count = 0

    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            nan_occurred = True
            errors.append("NaN/Inf encountered during gravity settling")
            break
    max_warning_count = sum(int(w.number) for w in data.warning)

    settled_pre_perturb_qpos = data.qpos.copy()

    # Optional gentle lateral perturbation + re-settle to detect knife-edge objects.
    if not nan_occurred and cfg.perturbation_test and free_bodies:
        perturb_steps = max(1, int(round(cfg.perturbation_duration_s / dt)))
        post_steps = max(1, int(round(cfg.post_perturbation_settle_s / dt)))
        base_g = model.opt.gravity.copy()
        for step_idx in range(perturb_steps):
            phase = 2.0 * np.pi * step_idx / max(perturb_steps, 1)
            model.opt.gravity[:] = base_g + np.array(
                [
                    cfg.perturbation_accel_mps2 * np.sin(phase),
                    cfg.perturbation_accel_mps2 * np.cos(phase),
                    0.0,
                ]
            )
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                nan_occurred = True
                errors.append("NaN/Inf encountered during perturbation test")
                break
        model.opt.gravity[:] = base_g
        if not nan_occurred:
            for _ in range(post_steps):
                mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    nan_occurred = True
                    errors.append("NaN/Inf encountered during post-perturbation settle")
                    break

    mujoco.mj_forward(model, data)
    final_pen_mm, final_pairs = _measure_active_contacts(model, data)

    # Analyze per-body settling metrics & detect unstable/fallen bodies.
    max_lin_vel = 0.0
    max_ang_vel = 0.0
    unstable_manipulands: list[dict[str, Any]] = []
    unstable_furniture: list[dict[str, Any]] = []
    settled_poses: dict[str, dict[str, Any]] = {}

    for bname, (bid, qadr, dadr) in free_bodies.items():
        pos_init, quat_init = initial_poses[bname]
        pos_final = data.qpos[qadr : qadr + 3].copy()
        quat_final = data.qpos[qadr + 3 : qadr + 7].copy()
        qnorm = np.linalg.norm(quat_final)
        if qnorm > 1e-9:
            quat_final /= qnorm

        lin_vel = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
        ang_vel = float(np.linalg.norm(data.qvel[dadr + 3 : dadr + 6]))
        max_lin_vel = max(max_lin_vel, lin_vel)
        max_ang_vel = max(max_ang_vel, ang_vel)

        disp_m = float(np.linalg.norm(pos_final - pos_init))
        z_drop_m = float(pos_init[2] - pos_final[2])
        tilt_deg = _tilt_angle_deg(quat_init, quat_final)

        meta = bodies_meta.get(bname, {})
        obj_type = meta.get("object_type", "manipuland")
        obj_id = meta.get("object_id", bname)

        settled_poses[bname] = {
            "model_name": bname,
            "object_id": obj_id,
            "room_id": meta.get("room_id", ""),
            "room_offset": meta.get("room_offset", [0.0, 0.0, 0.0]),
            "object_type": obj_type,
            "parent_composite_id": meta.get("parent_composite_id"),
            "composite_role": meta.get("composite_role"),
            "translation": [float(v) for v in pos_final],
            "rotation_wxyz": [float(v) for v in quat_final],
            "displacement_m": round(disp_m, 4),
            "z_drop_m": round(z_drop_m, 4),
            "tilt_deg": round(tilt_deg, 2),
            "terminal_lin_vel_mps": round(lin_vel, 4),
            "terminal_ang_vel_radps": round(ang_vel, 4),
        }

        clipped_floor = float(pos_final[2]) < cfg.floor_clip_z_m
        if obj_type == "furniture":
            if clipped_floor or tilt_deg > cfg.max_furniture_tilt_deg:
                unstable_furniture.append(
                    {
                        "body_name": bname,
                        "object_id": obj_id,
                        "reason": "clipped_floor" if clipped_floor else "toppled",
                        "tilt_deg": round(tilt_deg, 2),
                        "z_final_m": round(float(pos_final[2]), 4),
                    }
                )
        else:
            if clipped_floor or z_drop_m > cfg.max_manipuland_drop_m:
                unstable_manipulands.append(
                    {
                        "body_name": bname,
                        "object_id": obj_id,
                        "reason": "clipped_floor" if clipped_floor else "fell",
                        "z_drop_m": round(z_drop_m, 4),
                        "z_final_m": round(float(pos_final[2]), 4),
                    }
                )

    # Check equilibrium thresholds.
    if final_pen_mm > cfg.max_initial_penetration_mm:
        warnings_list.append(
            f"Final contact penetration {final_pen_mm:.2f} mm exceeds "
            f"{cfg.max_initial_penetration_mm:.2f} mm"
        )
    if max_lin_vel > cfg.max_settle_linear_vel_mps:
        errors.append(
            f"Scene did not reach linear equilibrium: max_lin_vel={max_lin_vel:.4f} m/s "
            f"> {cfg.max_settle_linear_vel_mps:.4f} m/s"
        )
    if max_ang_vel > cfg.max_settle_angular_vel_radps:
        errors.append(
            f"Scene did not reach angular equilibrium: max_ang_vel={max_ang_vel:.4f} rad/s "
            f"> {cfg.max_settle_angular_vel_radps:.4f} rad/s"
        )
    if unstable_furniture:
        errors.append(
            f"{len(unstable_furniture)} furniture item(s) became unstable: "
            f"{[u['object_id'] for u in unstable_furniture]}"
        )
    if unstable_manipulands and not cfg.remove_unstable_manipulands:
        errors.append(
            f"{len(unstable_manipulands)} manipuland(s) fell or clipped: "
            f"{[u['object_id'] for u in unstable_manipulands]}"
        )

    # Articulated joint movability sweep.
    joint_results: list[dict[str, Any]] = []
    if not nan_occurred and cfg.sweep_articulated_joints:
        joint_results = _sweep_articulated_joints(
            model=model,
            base_qpos=settled_pre_perturb_qpos if not nan_occurred else initial_qpos,
            min_travel_fraction=cfg.min_joint_travel_fraction,
        )
        failed_joints = [j for j in joint_results if not j["passed"]]
        if failed_joints:
            errors.append(
                f"{len(failed_joints)} articulated joint(s) failed sweep check: "
                f"{[j['joint_name'] for j in failed_joints]}"
            )

    passed = len(errors) == 0
    report = {
        "passed": passed,
        "scene_xml": str(scene_xml_path),
        "num_bodies": int(model.nbody),
        "num_free_bodies": len(free_bodies),
        "num_joints": int(model.njnt),
        "num_geoms": int(model.ngeom),
        "raw_initial_penetration_mm": round(raw_pen_mm, 3),
        "post_depenetration_penetration_mm": round(init_pen_mm, 3),
        "final_penetration_mm": round(final_pen_mm, 3),
        "depenetrated_bodies_mm": lifted_bodies_mm,
        "max_terminal_linear_vel_mps": round(max_lin_vel, 5),
        "max_terminal_angular_vel_radps": round(max_ang_vel, 5),
        "mujoco_warning_count": max_warning_count,
        "unstable_furniture": unstable_furniture,
        "unstable_manipulands": unstable_manipulands,
        "articulated_joint_sweep": joint_results,
        "top_initial_contacts": raw_pairs[:10],
        "top_final_contacts": final_pairs[:10],
        "warnings": warnings_list,
        "errors": errors,
    }

    (out_dir / "physics_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "settled_poses.json").write_text(
        json.dumps(
            {
                "scene_xml": str(scene_xml_path),
                "passed": passed,
                "poses": settled_poses,
                "unstable_manipuland_ids": [
                    u["object_id"] for u in unstable_manipulands
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return report
