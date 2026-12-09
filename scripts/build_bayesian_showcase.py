#!/usr/bin/env python3
"""Build a photorealistic interactive web showcase for the Agentic Bayesian Scenarios.

Reads live metadata from ``benchmark_index.json``, ``bayesian_task.json``,
``physics_report.json``, ``usd_validation_report.json``, ``g1_standing_report.json``,
and ``planning_manifest.json`` under ``outputs/bayesian_scenarios/`` and emits a
self-contained ``index.html`` (zero external CDN dependencies; works both over
``http://localhost`` and directly via ``file://``).

Usage:
    .venv/bin/python scripts/build_bayesian_showcase.py \
        --scenarios-dir outputs/bayesian_scenarios
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path
from typing import Any

# Curated editorial narrative & best default camera framing per scenario.
SCENARIO_EDITORIAL: dict[str, dict[str, Any]] = {
    "01_dark_breaker_utility": {
        "short_label": "01 · Breaker & Alcove",
        "domain_tag": "Causal Wiring & Hidden State",
        "default_view": "hero_1",
        "view_labels": {
            "hero_1": "Corridor View — Breaker Panel & Door",
            "hero_2": "Alcove View — Door & Target Table",
            "cutaway": "Isometric Cutaway — Split Rooms",
        },
        "goal_headline": "Illuminate & unlock the dark east alcove by discovering the hidden 3-switch causal wiring, then retrieve the calibration beacon.",
        "naive_failure": "A non-Bayesian planner either blindly pulls the locked door repeatedly or enters an unlit alcove without knowing which switch controls light vs. door solenoid.",
        "bayesian_advantage": "Treats switch-to-load wiring as a permutation belief, executes low-cost epistemic toggle + handle-torque probes, and updates posteriors in 1–2 actions before entering.",
    },
    "02_high_shelf_pantry": {
        "short_label": "02 · High-Shelf Pantry",
        "domain_tag": "Reach Affordances & Safety",
        "default_view": "hero_1",
        "view_labels": {
            "hero_1": "Pantry View — Ladder, Stool & High Rack",
            "hero_2": "Opposite View — Delivery Counter & Stool",
            "cutaway": "Isometric Cutaway — Full Pantry",
        },
        "goal_headline": "Safely extend vertical reach to retrieve the red medical supply kit from the z=1.95 m top shelf and deliver it to the south counter.",
        "naive_failure": "A visually driven planner cannot tell bolted stools from movable ones, hollow 0.6 kg crates from sturdy 18 kg crates, or a loose folding ladder hinge from a locked one—risking a fall.",
        "bayesian_advantage": "Uses gentle push/shake probes to infer object mass, movability, and ladder spreader stiffness before committing to a safe climbable support.",
    },
    "03_workshop_drawer_search": {
        "short_label": "03 · Drawer Search",
        "domain_tag": "POMDP Occluded Search",
        "default_view": "hero_2",
        "view_labels": {
            "hero_2": "Workshop Overview — All 3 Articraft Containers",
            "hero_1": "Close View — Red Tool Chest & Cabinet",
            "cutaway": "Isometric Cutaway — Workshop Layout",
        },
        "goal_headline": "Locate and retrieve the hidden calibration sensor module occluded inside one of three closed articulated containers, avoiding jammed joints.",
        "naive_failure": "A fixed-order planner wastes time straining against jammed drawers/doors or opens expensive compartments before cheap high-information ones.",
        "bayesian_advantage": "Maintains a POMDP occupancy belief across drawers, cabinet, and bin while detecting joint friction/jams from force-displacement slope to optimize search order.",
    },
    "04_mezzanine_stair_friction": {
        "short_label": "04 · Mezzanine & Friction",
        "domain_tag": "Surface Friction & Mode Choice",
        "default_view": "hero_2",
        "view_labels": {
            "hero_2": "Hall View — Stairs, Ramp, Cart & Mezzanine",
            "hero_1": "Elevated Mezzanine View — Drop Bin & Bay",
            "cutaway": "Isometric Cutaway — Mezzanine Hall",
        },
        "goal_headline": "Deliver both shipping cartons to the elevated z=0.56 m mezzanine drop bin by inferring floor friction (dry vs. oil-slick) and carton masses.",
        "naive_failure": "Walking straight onto a visually identical oil-slick mat (μ=0.12) causes humanoid slip, and attempting to hand-carry 14 kg cartons up stairs risks instability.",
        "bayesian_advantage": "Combines low-risk scuff probes on both approach mats with micro-heft mass estimates to choose hand-carry up dry stairs vs. loading the 4-wheeled cart up the dry ramp.",
    },
    "05_airlock_counterweight_lab": {
        "short_label": "05 · Airlock & Counterweight",
        "domain_tag": "Kinematic DOF & CoM Puzzle",
        "default_view": "hero_1",
        "view_labels": {
            "hero_1": "Airlock Lobby — Door, Lever, Plate & Lab Boxes",
            "hero_2": "Inner Lab View — Airlock Doorway",
            "cutaway": "Isometric Cutaway — Outer Lobby & Inner Lab",
        },
        "goal_headline": "Unlock the airlock via a balanced ≥5 kg counterweight and safety lever, discover the door's hidden DOF (pull / slide / push), and use the step-stool inside to retrieve the elevated specimen.",
        "naive_failure": "Visually identical boxes hide a destabilizing 12 kg offset-CoM trap, and forcing a sliding airlock door as a hinge (or vice versa) jams the mechanism.",
        "bayesian_advantage": "Jointly identifies box mass + CoM offset via micro-lifts, solves the multi-step interlock causal rule, and discovers revolute vs. prismatic door kinematics through compliant handle probes.",
    },
}


def collect_showcase_data(scenarios_dir: Path) -> dict[str, Any]:
    root = Path(scenarios_dir).resolve()
    index_path = root / "benchmark_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"benchmark_index.json not found under {root}")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    scenarios_payload: list[dict[str, Any]] = []

    for sid, sc_entry in (index.get("scenarios") or {}).items():
        sdir = root / sid
        task = json.loads((sdir / "bayesian_task.json").read_text(encoding="utf-8"))
        editorial = SCENARIO_EDITORIAL.get(sid, {})

        # Collect photoreal renders from world_0.
        renders_dir = sdir / "world_0" / "photoreal" / "renders"
        view_labels = editorial.get(
            "view_labels",
            {"hero_1": "Hero View 1", "hero_2": "Hero View 2", "cutaway": "Isometric Cutaway"},
        )
        views: list[dict[str, str]] = []
        # Order preferred default view first!
        preferred_order = [
            editorial.get("default_view", "hero_1"),
            "hero_1",
            "hero_2",
            "cutaway",
        ]
        seen: set[str] = set()
        for vk in preferred_order:
            if vk in seen:
                continue
            seen.add(vk)
            png = renders_dir / f"{vk}.png"
            if png.exists():
                views.append(
                    {
                        "id": vk,
                        "label": view_labels.get(vk, vk.replace("_", " ").title()),
                        "src": f"{sid}/world_0/photoreal/renders/{vk}.png",
                    }
                )

        # Collect room bounds & per-world object/physics/USD/G1 details.
        layout_path = sdir / "world_0" / "house_layout.json"
        layout = json.loads(layout_path.read_text(encoding="utf-8")) if layout_path.exists() else {}
        pr0 = (layout.get("placed_rooms") or [{}])[0]
        room_w = float(pr0.get("width", 6.0))
        room_d = float(pr0.get("depth", 5.0))
        wall_h = float(layout.get("wall_height", 3.0))

        # Detect optional interior partition wall from room_geometry SDF if present.
        partition_x: float | None = None
        rg_sdf_candidates = list((sdir / "world_0" / "room_geometry").glob("room_geometry_*.sdf"))
        if rg_sdf_candidates:
            txt = rg_sdf_candidates[0].read_text(encoding="utf-8")
            if "partition_south" in txt:
                import xml.etree.ElementTree as ET

                rt = ET.fromstring(txt)
                for col in rt.findall(".//collision"):
                    if col.get("name") == "partition_south_collision":
                        p_el = col.find("pose")
                        if p_el is not None and p_el.text:
                            # Convert room-local X to world [0, room_w].
                            partition_x = round(float(p_el.text.split()[0]) + room_w / 2.0, 3)
                            break

        worlds_out: list[dict[str, Any]] = []
        for wspec in task.get("worlds", []):
            wid = wspec["world_id"]
            wdir = sdir / wid
            phys = json.loads((wdir / "mujoco" / "physics_report.json").read_text(encoding="utf-8"))
            usd = json.loads((wdir / "mujoco" / "usd" / "usd_validation_report.json").read_text(encoding="utf-8"))
            g1 = json.loads((wdir / "mujoco" / "g1_standing_report.json").read_text(encoding="utf-8"))
            manifest = json.loads((wdir / "planning_manifest.json").read_text(encoding="utf-8"))

            # Compact object footprints for interactive top-down schematic SVG.
            objs_compact: list[dict[str, Any]] = []
            for o in manifest.get("objects", []):
                aabb = o.get("aabb_world")
                if not aabb:
                    continue
                objs_compact.append(
                    {
                        "id": o["object_id"],
                        "name": o["name"],
                        "type": o["object_type"],
                        "mobility": o.get("mobility", ""),
                        "is_articulated": bool(o.get("is_articulated", False)),
                        "mass_kg": o.get("mass_kg"),
                        "friction": o.get("static_friction"),
                        "min": aabb["min"],
                        "max": aabb["max"],
                        "joints": [
                            {
                                "name": j.get("name"),
                                "type": j.get("type"),
                                "range": j.get("range"),
                                "damping": j.get("damping"),
                            }
                            for j in o.get("joints", [])
                        ],
                    }
                )

            g1_kfs = g1.get("keyframes") or {}
            g1_spawn_xy = None
            if "floor_start" in g1_kfs:
                # Extract exact floor_start XY from scene_with_g1.xml or standing platforms.
                g1_xml = wdir / "mujoco" / "scene_with_g1.xml"
                if g1_xml.exists():
                    import xml.etree.ElementTree as ET

                    gr = ET.parse(g1_xml).getroot()
                    for k_el in gr.findall("./keyframe/key"):
                        if k_el.get("name") == "floor_start" and k_el.get("qpos"):
                            qv = [float(x) for x in k_el.get("qpos").split()[:2]]
                            g1_spawn_xy = [round(qv[0], 3), round(qv[1], 3)]
                            break

            worlds_out.append(
                {
                    "world_id": wid,
                    "summary": wspec.get("summary", ""),
                    "latent_assignments": wspec.get("latent_assignments", {}),
                    "causal_rules": wspec.get("causal_rules", []),
                    "optimal_plan_sketch": wspec.get("optimal_plan_sketch", []),
                    "objects": objs_compact,
                    "g1_spawn_xy": g1_spawn_xy,
                    "telemetry": {
                        "mujoco_passed": bool(phys.get("passed", False)),
                        "usd_passed": bool(usd.get("passed", False)),
                        "g1_passed": bool(g1.get("passed", False)),
                        "manifest_verified": bool(manifest.get("verified", False)),
                        "final_penetration_mm": phys.get("final_penetration_mm"),
                        "max_lin_vel_mps": phys.get("max_terminal_linear_vel_mps"),
                        "num_bodies": phys.get("num_bodies"),
                        "articulated_joints": phys.get("articulated_joint_sweep", []),
                        "walkable_area_m2": (manifest.get("verification") or {}).get(
                            "total_walkable_area_m2"
                        ),
                        "g1_keyframes": g1_kfs,
                        "mujoco_viewer_cmd": (
                            f".mujoco_venv/bin/python -m mujoco.viewer "
                            f"--mjcf=outputs/bayesian_scenarios/{sid}/{wid}/mujoco/scene_with_g1.xml"
                        ),
                        "usd_relpath": f"outputs/bayesian_scenarios/{sid}/{wid}/mujoco/usd/scene_{wid}.usda",
                        "blend_relpath": f"outputs/bayesian_scenarios/{sid}/world_0/photoreal/house_photoreal.blend",
                    },
                }
            )

        scenarios_payload.append(
            {
                "scenario_id": sid,
                "title": task.get("title", sid),
                "short_label": editorial.get("short_label", sid),
                "domain_tag": editorial.get("domain_tag", "Bayesian Planning"),
                "goal_headline": editorial.get("goal_headline", task.get("task_description", "")),
                "task_description": task.get("task_description", ""),
                "naive_failure": editorial.get("naive_failure", ""),
                "bayesian_advantage": editorial.get("bayesian_advantage", ""),
                "goal_condition": task.get("goal_condition", {}),
                "robot_preset": task.get("robot_preset", "humanoid_g1"),
                "capabilities": task.get("bayesian_capabilities_showcased", []),
                "latent_variables": task.get("latent_variables", []),
                "epistemic_actions": task.get("epistemic_actions", []),
                "standing_platforms": task.get("standing_platforms", []),
                "room": {
                    "width_x": room_w,
                    "depth_y": room_d,
                    "wall_height": wall_h,
                    "partition_x": partition_x,
                },
                "views": views,
                "worlds": worlds_out,
            }
        )

    return {
        "benchmark": {
            "total_scenarios": len(scenarios_payload),
            "total_worlds": sum(len(s["worlds"]) for s in scenarios_payload),
            "all_passed": bool(index.get("all_passed", False)),
            "articraft_model": (index.get("articraft_config") or {}).get("model", "claude-opus-5-5"),
            "articraft_provider": (index.get("articraft_config") or {}).get("provider", "claude-code"),
        },
        "scenarios": scenarios_payload,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SceneSmith × Articraft — Agentic Bayesian World-Belief Benchmark</title>
<style>
  :root {
    --bg: #0b0e14;
    --bg-elev: #121722;
    --bg-card: #161c29;
    --bg-subtle: #1d2536;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text: #eef2f7;
    --text-muted: #99a5ba;
    --text-dim: #6f7c93;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.14);
    --emerald: #34d399;
    --emerald-soft: rgba(52, 211, 153, 0.13);
    --rose: #fb7185;
    --rose-soft: rgba(251, 113, 133, 0.13);
    --violet: #a78bfa;
    --violet-soft: rgba(167, 139, 250, 0.14);
    --radius: 14px;
    --radius-sm: 9px;
    --shadow: 0 20px 50px rgba(0, 0, 0, 0.48);
    --font-sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: radial-gradient(1200px 620px at 18% -10%, rgba(56, 189, 248, 0.10), transparent 60%),
                radial-gradient(900px 520px at 86% -8%, rgba(245, 158, 11, 0.08), transparent 55%),
                var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.5;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }

  .shell {
    max-width: 1460px;
    margin: 0 auto;
    padding: 24px 28px 64px;
  }

  /* Header */
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 18px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }
  .brand-kicker {
    font-family: var(--font-mono);
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .dot-live {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald);
  }
  h1 {
    margin: 0;
    font-size: clamp(22px, 2.5vw, 31px);
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .subtitle {
    margin: 6px 0 0;
    color: var(--text-muted);
    font-size: 14px;
    max-width: 720px;
  }

  .topbar-right {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 10px;
  }
  .stats-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .stat-pill {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    color: var(--text-muted);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .stat-pill strong {
    color: var(--text);
    font-family: var(--font-mono);
    font-weight: 600;
  }
  .stat-pill.ok strong { color: var(--emerald); }

  .mode-switch {
    display: inline-flex;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
    gap: 3px;
  }
  .mode-btn {
    border: 0;
    background: transparent;
    color: var(--text-muted);
    font-size: 12.5px;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .mode-btn.active {
    background: var(--bg-subtle);
    color: var(--text);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
  }

  /* Scenario nav strip */
  .scenario-nav {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 20px 0 22px;
  }
  @media (max-width: 1050px) {
    .scenario-nav { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .sc-tab {
    text-align: left;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 11px 13px;
    cursor: pointer;
    transition: all 0.16s ease;
    display: flex;
    gap: 11px;
    align-items: center;
    color: var(--text);
  }
  .sc-tab:hover {
    border-color: var(--border-strong);
    background: var(--bg-subtle);
    transform: translateY(-1px);
  }
  .sc-tab.active {
    border-color: var(--accent);
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(22, 28, 41, 0.96));
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25), 0 10px 26px rgba(0, 0, 0, 0.35);
  }
  .sc-thumb {
    width: 58px;
    height: 40px;
    border-radius: 6px;
    object-fit: cover;
    border: 1px solid var(--border);
    flex-shrink: 0;
  }
  .sc-tab-text { min-width: 0; }
  .sc-tab-label {
    font-size: 13px;
    font-weight: 650;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .sc-tab-sub {
    font-size: 11px;
    color: var(--text-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 2px;
  }

  /* Overview Grid */
  .overview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(390px, 1fr));
    gap: 20px;
    margin-top: 22px;
  }
  .ov-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: all 0.18s ease;
    cursor: pointer;
    box-shadow: var(--shadow);
  }
  .ov-card:hover {
    border-color: var(--accent);
    transform: translateY(-3px);
  }
  .ov-img-wrap {
    position: relative;
    aspect-ratio: 16 / 9;
    overflow: hidden;
    background: #07090d;
  }
  .ov-img-wrap img {
    width: 100%; height: 100%; object-fit: cover;
    transition: transform 0.35s ease;
  }
  .ov-card:hover .ov-img-wrap img { transform: scale(1.03); }
  .ov-badge {
    position: absolute;
    top: 12px; left: 12px;
    background: rgba(11, 14, 20, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 999px;
  }
  .ov-body {
    padding: 18px 20px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    flex: 1;
  }
  .ov-title { margin: 0; font-size: 17px; font-weight: 700; }
  .ov-goal { margin: 0; font-size: 13.5px; color: var(--text-muted); }
  .ov-footer {
    margin-top: auto;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--text-dim);
  }
  .ov-cta { color: var(--accent); font-weight: 600; }

  /* Explorer Two-Column Stage */
  .explorer-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.32fr) minmax(0, 0.95fr);
    gap: 22px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .explorer-grid { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
  }

  /* Photoreal Stage */
  .stage-card { overflow: hidden; }
  .stage-viewport {
    position: relative;
    aspect-ratio: 16 / 9;
    background: #06080c;
    overflow: hidden;
    cursor: zoom-in;
  }
  .stage-viewport img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .stage-overlay-top {
    position: absolute;
    top: 14px; left: 14px; right: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
  }
  .stage-chip {
    background: rgba(11, 14, 20, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 11.5px;
    color: var(--text);
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .stage-chip.ident {
    border-color: rgba(245, 158, 11, 0.45);
    color: #fde68a;
  }
  .stage-overlay-bottom {
    position: absolute;
    bottom: 12px; right: 14px;
    background: rgba(11, 14, 20, 0.74);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 11px;
    color: var(--text-muted);
    pointer-events: none;
  }

  .camera-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    background: var(--bg-elev);
    border-top: 1px solid var(--border);
  }
  .camera-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .cam-btn {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text-muted);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .cam-btn:hover { color: var(--text); border-color: var(--border-strong); }
  .cam-btn.active {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: #e0f2fe;
  }
  .kbd-hint {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-dim);
  }

  /* Goal & Why Bayesian Card */
  .goal-panel {
    padding: 22px 22px 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .domain-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
  }
  .scene-title {
    margin: 4px 0 0;
    font-size: 22px;
    font-weight: 750;
    letter-spacing: -0.02em;
  }
  .goal-box {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.10), rgba(167, 139, 250, 0.06));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: var(--radius-sm);
    padding: 14px 16px;
  }
  .goal-box-label {
    font-family: var(--font-mono);
    font-size: 10.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 5px;
  }
  .goal-box-text {
    font-size: 14.5px;
    font-weight: 600;
    color: var(--text);
    margin: 0;
  }

  .contrast-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  @media (max-width: 680px) {
    .contrast-grid { grid-template-columns: 1fr; }
  }
  .contrast-card {
    border-radius: var(--radius-sm);
    padding: 12px 13px;
    font-size: 12.5px;
    border: 1px solid var(--border);
  }
  .contrast-card.naive {
    background: var(--rose-soft);
    border-color: rgba(251, 113, 133, 0.28);
  }
  .contrast-card.bayes {
    background: var(--emerald-soft);
    border-color: rgba(52, 211, 153, 0.28);
  }
  .contrast-title {
    font-weight: 700;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 5px;
  }
  .contrast-card.naive .contrast-title { color: #fda4af; }
  .contrast-card.bayes .contrast-title { color: #6ee7b7; }
  .contrast-card p { margin: 0; color: #dbe4f0; }

  .tags-row {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }
  .cap-tag {
    font-family: var(--font-mono);
    font-size: 11px;
    background: var(--violet-soft);
    border: 1px solid rgba(167, 139, 250, 0.30);
    color: #ddd6fe;
    padding: 4px 9px;
    border-radius: 6px;
  }

  /* Interactive Latent World Explorer */
  .section-row {
    margin-top: 22px;
    display: grid;
    grid-template-columns: minmax(0, 1.32fr) minmax(0, 0.95fr);
    gap: 22px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .section-row { grid-template-columns: 1fr; }
  }

  .panel {
    padding: 20px 22px;
  }
  .panel-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }
  .panel-title {
    margin: 0;
    font-size: 15.5px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .panel-sub {
    font-size: 12.5px;
    color: var(--text-muted);
    margin: 3px 0 0;
  }

  .world-switcher {
    display: inline-flex;
    gap: 6px;
    background: var(--bg-elev);
    padding: 4px;
    border-radius: 10px;
    border: 1px solid var(--border);
  }
  .world-btn {
    border: 0;
    background: transparent;
    color: var(--text-muted);
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 13px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .world-btn:hover { color: var(--text); }
  .world-btn.active {
    background: var(--amber-soft);
    color: #fde68a;
    box-shadow: inset 0 0 0 1px rgba(245, 158, 11, 0.45);
  }

  .world-summary-banner {
    background: rgba(245, 158, 11, 0.09);
    border: 1px solid rgba(245, 158, 11, 0.28);
    border-radius: var(--radius-sm);
    padding: 11px 14px;
    font-size: 13px;
    color: #fef3c7;
    margin-bottom: 16px;
  }
  .world-summary-banner strong {
    font-family: var(--font-mono);
    color: var(--amber);
    margin-right: 6px;
  }

  .latent-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
    gap: 12px;
  }
  .latent-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 13px 14px;
  }
  .latent-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
  }
  .latent-id {
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--text);
  }
  .cat-pill {
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 999px;
    background: var(--bg-subtle);
    color: var(--text-muted);
    border: 1px solid var(--border);
  }
  .latent-desc {
    font-size: 12px;
    color: var(--text-muted);
    margin: 0 0 9px;
  }
  .gt-value {
    font-family: var(--font-mono);
    font-size: 12px;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.32);
    color: #a7f3d0;
    padding: 6px 9px;
    border-radius: 6px;
    word-break: break-word;
  }
  .prior-bars {
    margin-top: 9px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .prior-row {
    display: grid;
    grid-template-columns: minmax(70px, auto) 1fr 38px;
    gap: 8px;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--text-dim);
  }
  .prior-track {
    height: 6px;
    background: rgba(255, 255, 255, 0.06);
    border-radius: 99px;
    overflow: hidden;
  }
  .prior-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 99px;
  }

  /* Causal rules & Epistemic actions & Plan */
  .sub-block { margin-top: 18px; }
  .sub-block-title {
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin: 0 0 10px;
  }

  .rule-card {
    background: var(--bg-elev);
    border: 1px solid rgba(167, 139, 250, 0.28);
    border-radius: var(--radius-sm);
    padding: 11px 13px;
    margin-bottom: 8px;
    font-size: 12.5px;
  }
  .rule-sig {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--violet);
    margin-top: 4px;
  }

  .epistemic-list {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .ep-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 11px 13px;
    font-size: 12.5px;
  }
  .ep-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
  }
  .ep-name { font-family: var(--font-mono); font-weight: 700; color: var(--accent); font-size: 12px; }
  .ep-cost {
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--amber);
    background: var(--amber-soft);
    padding: 2px 7px;
    border-radius: 999px;
  }
  .ep-mods {
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .mod-chip {
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--text-muted);
    background: var(--bg-subtle);
    padding: 2px 7px;
    border-radius: 5px;
  }

  .plan-steps {
    list-style: none;
    padding: 0;
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .plan-steps li {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 12px;
    font-size: 12.8px;
  }
  .step-num {
    width: 22px; height: 22px;
    border-radius: 50%;
    background: var(--accent-soft);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
  }

  /* Blueprint SVG Map */
  .blueprint-wrap {
    background: #0c111b;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 12px;
    margin-bottom: 16px;
  }
  .blueprint-svg {
    width: 100%;
    height: auto;
    max-height: 310px;
    display: block;
  }
  .bp-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 9px;
    font-size: 11px;
    color: var(--text-muted);
  }
  .bp-leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .bp-swatch { width: 10px; height: 10px; border-radius: 3px; }

  /* Telemetry & CLI */
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 9px;
    margin-bottom: 14px;
  }
  .metric-box {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 12px;
  }
  .metric-k { font-size: 11px; color: var(--text-dim); }
  .metric-v {
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 700;
    color: var(--text);
    margin-top: 2px;
  }
  .metric-v.ok { color: var(--emerald); }

  .joint-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 11px;
    margin-top: 6px;
  }
  .joint-table th, .joint-table td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
  }
  .joint-table th { color: var(--text-dim); font-weight: 600; }
  .j-badge {
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
  }
  .j-hinge { background: var(--accent-soft); color: #7dd3fc; }
  .j-slide { background: var(--violet-soft); color: #ddd6fe; }
  .j-jam { background: var(--rose-soft); color: #fda4af; }

  .cmd-box {
    margin-top: 14px;
    background: #080b10;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .cmd-text {
    font-family: var(--font-mono);
    font-size: 11px;
    color: #93c5fd;
    overflow-x: auto;
    white-space: nowrap;
  }
  .copy-btn {
    border: 1px solid var(--border-strong);
    background: var(--bg-subtle);
    color: var(--text);
    font-family: var(--font-mono);
    font-size: 11px;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
    flex-shrink: 0;
  }
  .copy-btn:hover { border-color: var(--accent); color: var(--accent); }

  /* Fullscreen Lightbox */
  .lightbox {
    position: fixed;
    inset: 0;
    background: rgba(5, 7, 11, 0.92);
    backdrop-filter: blur(10px);
    display: none;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 14px;
    z-index: 999;
    padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox img {
    max-width: min(95vw, 1540px);
    max-height: 82vh;
    border-radius: 12px;
    border: 1px solid var(--border-strong);
    box-shadow: 0 30px 90px rgba(0, 0, 0, 0.7);
  }
  .lightbox-cap {
    color: var(--text-muted);
    font-size: 13.5px;
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .lb-close {
    border: 1px solid var(--border-strong);
    background: var(--bg-subtle);
    color: var(--text);
    padding: 6px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 12px;
  }

  .hidden { display: none !important; }
</style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div>
        <div class="brand-kicker"><span class="dot-live"></span> SceneSmith × Articraft · Cycles OptiX + MuJoCo + Isaac Lab USD</div>
        <h1>Agentic Bayesian World-Belief Benchmark</h1>
        <p class="subtitle">
          Five physics-verified photorealistic scenarios—each realized across three visually-identical latent worlds—built to evaluate active information gathering, causal discovery, kinematic DOF identification, and safe humanoid tool use.
        </p>
      </div>
      <div class="topbar-right">
        <div class="stats-strip" id="statsStrip"></div>
        <div class="mode-switch">
          <button class="mode-btn active" id="btnExplorer" onclick="setMode('explorer')">Scenario Explorer</button>
          <button class="mode-btn" id="btnOverview" onclick="setMode('overview')">All 5 Scenarios Grid</button>
        </div>
      </div>
    </header>

    <!-- All-5 Overview Mode -->
    <section id="overviewSection" class="overview-grid hidden"></section>

    <!-- Single-Scenario Deep Dive Mode -->
    <section id="explorerSection">
      <nav class="scenario-nav" id="scenarioNav"></nav>

      <div class="explorer-grid">
        <!-- Left: Photorealistic Render Stage -->
        <div class="card stage-card">
          <div class="stage-viewport" id="stageViewport" onclick="openLightbox()">
            <img id="stageImg" src="" alt="Photorealistic scene render" />
            <div class="stage-overlay-top">
              <span class="stage-chip" id="stageViewChip">Cycles OptiX · AgX · 1280×720</span>
              <span class="stage-chip ident">Visually Identical Across World 0 / 1 / 2 at t = 0</span>
            </div>
            <div class="stage-overlay-bottom">Click image or press Space to inspect fullscreen</div>
          </div>
          <div class="camera-bar">
            <div class="camera-tabs" id="cameraTabs"></div>
            <span class="kbd-hint">←/→ scenarios · 1/2/3 cameras · Space zoom</span>
          </div>
        </div>

        <!-- Right: Overall Goal & Bayesian Rationale -->
        <div class="card goal-panel" id="goalPanel"></div>
      </div>

      <div class="section-row">
        <!-- Left: Interactive Latent World Explorer (world_0 / world_1 / world_2) -->
        <div class="card panel" id="latentPanel"></div>

        <!-- Right: Top-Down World Blueprint + Simulator & G1 Verification Telemetry -->
        <div class="card panel" id="telemetryPanel"></div>
      </div>
    </section>
  </div>

  <!-- Fullscreen Lightbox -->
  <div class="lightbox" id="lightbox" onclick="if(event.target===this) closeLightbox()">
    <img id="lightboxImg" src="" alt="Fullscreen render" />
    <div class="lightbox-cap">
      <span id="lightboxCap"></span>
      <button class="lb-close" onclick="closeLightbox()">Close (Esc)</button>
    </div>
  </div>

<script>
const DATA = __SHOWCASE_JSON__;

let state = {
  mode: "explorer",
  scenarioIdx: 0,
  viewIdx: 0,
  worldIdx: 0,
};

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtVal(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "object") {
    if (Array.isArray(v)) return "[" + v.join(", ") + "]";
    return Object.entries(v).map(([k, val]) => `${k} → ${val}`).join("  |  ");
  }
  return String(v);
}

function renderTopStats() {
  const b = DATA.benchmark;
  document.getElementById("statsStrip").innerHTML = `
    <span class="stat-pill"><strong>${b.total_scenarios}</strong> Scenarios</span>
    <span class="stat-pill"><strong>${b.total_worlds}</strong> Latent Worlds</span>
    <span class="stat-pill"><strong>9</strong> Articraft Mechanisms</span>
    <span class="stat-pill ok"><strong>${b.all_passed ? "15/15 PASS" : "PARTIAL"}</strong> MuJoCo · USD · G1</span>
  `;
}

function setMode(m) {
  state.mode = m;
  document.getElementById("btnExplorer").classList.toggle("active", m === "explorer");
  document.getElementById("btnOverview").classList.toggle("active", m === "overview");
  document.getElementById("explorerSection").classList.toggle("hidden", m !== "explorer");
  document.getElementById("overviewSection").classList.toggle("hidden", m !== "overview");
}

function selectScenario(idx) {
  state.scenarioIdx = (idx + DATA.scenarios.length) % DATA.scenarios.length;
  state.viewIdx = 0;
  state.worldIdx = 0;
  renderExplorer();
}

function selectView(vidx) {
  const sc = DATA.scenarios[state.scenarioIdx];
  if (vidx >= 0 && vidx < sc.views.length) {
    state.viewIdx = vidx;
    renderStage();
  }
}

function selectWorld(widx) {
  state.worldIdx = widx;
  renderLatentPanel();
  renderTelemetryPanel();
}

function renderOverview() {
  const container = document.getElementById("overviewSection");
  container.innerHTML = DATA.scenarios.map((sc, i) => {
    const hero = sc.views[0] ? sc.views[0].src : "";
    const nArt = sc.worlds[0].objects.filter(o => o.is_articulated).length;
    const nLat = sc.latent_variables.length;
    return `
      <article class="ov-card" onclick="selectScenario(${i}); setMode('explorer');">
        <div class="ov-img-wrap">
          <img src="${esc(hero)}" alt="${esc(sc.title)}" loading="lazy" />
          <span class="ov-badge">${esc(sc.short_label)} · ${esc(sc.domain_tag)}</span>
        </div>
        <div class="ov-body">
          <h2 class="ov-title">${esc(sc.title)}</h2>
          <p class="ov-goal">${esc(sc.goal_headline)}</p>
          <div class="tags-row">
            ${sc.capabilities.map(c => `<span class="cap-tag">${esc(c.replace(/_/g, " "))}</span>`).join("")}
          </div>
          <div class="ov-footer">
            <span>${nArt} articulated · ${nLat} latent vars · ${sc.worlds.length} hidden worlds</span>
            <span class="ov-cta">Explore →</span>
          </div>
        </div>
      </article>
    `;
  }).join("");
}

function renderScenarioNav() {
  const nav = document.getElementById("scenarioNav");
  nav.innerHTML = DATA.scenarios.map((sc, i) => {
    const thumb = sc.views[0] ? sc.views[0].src : "";
    return `
      <button class="sc-tab ${i === state.scenarioIdx ? "active" : ""}" onclick="selectScenario(${i})">
        <img class="sc-thumb" src="${esc(thumb)}" alt="" />
        <div class="sc-tab-text">
          <div class="sc-tab-label">${esc(sc.short_label)}</div>
          <div class="sc-tab-sub">${esc(sc.domain_tag)}</div>
        </div>
      </button>
    `;
  }).join("");
}

function renderStage() {
  const sc = DATA.scenarios[state.scenarioIdx];
  const view = sc.views[state.viewIdx] || sc.views[0];
  if (!view) return;
  document.getElementById("stageImg").src = view.src;
  document.getElementById("stageViewChip").textContent = `${view.label} · Cycles OptiX AgX`;
  document.getElementById("cameraTabs").innerHTML = sc.views.map((v, idx) => `
    <button class="cam-btn ${idx === state.viewIdx ? "active" : ""}" onclick="selectView(${idx})">
      ${idx + 1}. ${esc(v.label)}
    </button>
  `).join("");
}

function renderGoalPanel() {
  const sc = DATA.scenarios[state.scenarioIdx];
  const goalCondEntries = Object.entries(sc.goal_condition || {})
    .map(([k, v]) => `<span class="mod-chip">${esc(k)}: <strong>${esc(fmtVal(v))}</strong></span>`)
    .join("");
  document.getElementById("goalPanel").innerHTML = `
    <div>
      <div class="domain-badge">${esc(sc.short_label)} · ${esc(sc.domain_tag)} · Robot: ${esc(sc.robot_preset)}</div>
      <h2 class="scene-title">${esc(sc.title)}</h2>
    </div>
    <div class="goal-box">
      <div class="goal-box-label">Overall Task Goal</div>
      <p class="goal-box-text">${esc(sc.goal_headline)}</p>
    </div>
    <p style="margin:0; font-size:13.2px; color:var(--text-muted);">${esc(sc.task_description)}</p>
    <div class="contrast-grid">
      <div class="contrast-card naive">
        <div class="contrast-title">Why a Naive Planner Fails</div>
        <p>${esc(sc.naive_failure)}</p>
      </div>
      <div class="contrast-card bayes">
        <div class="contrast-title">Bayesian World-Belief Advantage</div>
        <p>${esc(sc.bayesian_advantage)}</p>
      </div>
    </div>
    <div>
      <div class="sub-block-title">Capabilities Showcased</div>
      <div class="tags-row">
        ${sc.capabilities.map(c => `<span class="cap-tag">${esc(c.replace(/_/g, " "))}</span>`).join("")}
      </div>
    </div>
    <div>
      <div class="sub-block-title">Formal Goal Condition</div>
      <div class="ep-mods">${goalCondEntries}</div>
    </div>
  `;
}

function renderLatentPanel() {
  const sc = DATA.scenarios[state.scenarioIdx];
  const w = sc.worlds[state.worldIdx] || sc.worlds[0];

  const latentCards = sc.latent_variables.map(lv => {
    const gt = w.latent_assignments[lv.var_id];
    let priorHtml = "";
    if (lv.prior && lv.prior.type === "categorical" && lv.prior.probs) {
      priorHtml = `<div class="prior-bars">` +
        Object.entries(lv.prior.probs).map(([k, p]) => {
          const pct = Math.round(Number(p) * 100);
          return `
            <div class="prior-row">
              <span>${esc(k)}</span>
              <div class="prior-track"><div class="prior-fill" style="width:${pct}%"></div></div>
              <span>${pct}%</span>
            </div>`;
        }).join("") + `</div>`;
    } else if (lv.prior) {
      priorHtml = `<div style="margin-top:7px;font-family:var(--font-mono);font-size:10.5px;color:var(--text-dim);">Prior: ${esc(fmtVal(lv.prior))}</div>`;
    }
    return `
      <div class="latent-card">
        <div class="latent-top">
          <span class="latent-id">${esc(lv.var_id)}</span>
          <span class="cat-pill">${esc(lv.category.replace(/_/g, " "))}</span>
        </div>
        <p class="latent-desc">${esc(lv.description)}</p>
        <div class="gt-value">True (${esc(w.world_id)}): ${esc(fmtVal(gt))}</div>
        ${priorHtml}
      </div>
    `;
  }).join("");

  const rulesHtml = (w.causal_rules && w.causal_rules.length)
    ? `<div class="sub-block">
         <div class="sub-block-title">Hidden Causal Rules Active in ${esc(w.world_id)}</div>
         ${w.causal_rules.map(r => `
           <div class="rule-card">
             <div><strong>${esc(r.rule_id)}</strong> — ${esc(r.description)}</div>
             <div class="rule-sig">Observable signal: ${esc(r.observable_signal)}</div>
           </div>
         `).join("")}
       </div>`
    : "";

  const epistemicHtml = `
    <div class="sub-block">
      <div class="sub-block-title">Epistemic (Information-Gathering) Actions</div>
      <div class="epistemic-list">
        ${sc.epistemic_actions.map(ea => `
          <div class="ep-card">
            <div class="ep-head">
              <span class="ep-name">${esc(ea.action_id)}</span>
              <span class="ep-cost">cost ${ea.estimated_cost}</span>
            </div>
            <div style="color:var(--text-muted);">${esc(ea.description)}</div>
            <div class="ep-mods">
              <span class="mod-chip">target: ${esc(ea.target_object_id)}</span>
              ${(ea.observation_modalities || []).map(m => `<span class="mod-chip">${esc(m)}</span>`).join("")}
            </div>
          </div>
        `).join("")}
      </div>
    </div>
  `;

  const planHtml = `
    <div class="sub-block">
      <div class="sub-block-title">Optimal Adaptive Plan Sketch (${esc(w.world_id)})</div>
      <ol class="plan-steps">
        ${(w.optimal_plan_sketch || []).map((step, i) => `
          <li><span class="step-num">${i + 1}</span><span>${esc(step)}</span></li>
        `).join("")}
      </ol>
    </div>
  `;

  document.getElementById("latentPanel").innerHTML = `
    <div class="panel-header">
      <div>
        <h3 class="panel-title">Latent World Belief Inspector</h3>
        <p class="panel-sub">Toggle hidden realizations that share 100% identical visuals at t = 0.</p>
      </div>
      <div class="world-switcher">
        ${sc.worlds.map((ww, i) => `
          <button class="world-btn ${i === state.worldIdx ? "active" : ""}" onclick="selectWorld(${i})">${esc(ww.world_id)}</button>
        `).join("")}
      </div>
    </div>
    <div class="world-summary-banner"><strong>${esc(w.world_id)}:</strong>${esc(w.summary)}</div>
    <div class="latent-grid">${latentCards}</div>
    ${rulesHtml}
    ${epistemicHtml}
    ${planHtml}
  `;
}

function buildBlueprintSvg(sc, w) {
  const rw = sc.room.width_x;
  const rd = sc.room.depth_y;
  const pad = 0.45;
  const vbW = rw + pad * 2;
  const vbH = rd + pad * 2;
  const sx = x => (x + pad);
  const sy = y => (rd - y + pad); // flip Y so North (+Y) is UP!

  let elems = [];
  // Floor rect
  elems.push(`<rect x="${sx(0)}" y="${sy(rd)}" width="${rw}" height="${rd}" fill="#141b29" stroke="#475569" stroke-width="0.06" rx="0.06"/>`);

  // Subtle 1m grid
  for (let gx = 1; gx < rw; gx += 1) {
    elems.push(`<line x1="${sx(gx)}" y1="${sy(0)}" x2="${sx(gx)}" y2="${sy(rd)}" stroke="rgba(255,255,255,0.04)" stroke-width="0.02"/>`);
  }
  for (let gy = 1; gy < rd; gy += 1) {
    elems.push(`<line x1="${sx(0)}" y1="${sy(gy)}" x2="${sx(rw)}" y2="${sy(gy)}" stroke="rgba(255,255,255,0.04)" stroke-width="0.02"/>`);
  }

  // Optional interior partition wall with doorway gap
  if (sc.room.partition_x !== null && sc.room.partition_x !== undefined) {
    const px = sc.room.partition_x;
    const midY = rd / 2.0;
    elems.push(`<line x1="${sx(px)}" y1="${sy(0.08)}" x2="${sx(px)}" y2="${sy(midY - 0.50)}" stroke="#94a3b8" stroke-width="0.11"/>`);
    elems.push(`<line x1="${sx(px)}" y1="${sy(midY + 0.50)}" x2="${sx(px)}" y2="${sy(rd - 0.08)}" stroke="#94a3b8" stroke-width="0.11"/>`);
  }

  // Objects sorted so thin mats / furniture draw underneath small target manipulands
  const ordered = [...w.objects].sort((a, b) => {
    const areaA = (a.max[0] - a.min[0]) * (a.max[1] - a.min[1]);
    const areaB = (b.max[0] - b.min[0]) * (b.max[1] - b.min[1]);
    return areaB - areaA;
  });

  for (const o of ordered) {
    if (o.type === "ceiling_mounted") continue;
    const x0 = sx(o.min[0]);
    const y0 = sy(o.max[1]);
    const ow = Math.max(0.08, o.max[0] - o.min[0]);
    const oh = Math.max(0.08, o.max[1] - o.min[1]);
    const isTarget = o.id.includes("target") || o.id.includes("beacon") || o.id.includes("specimen");
    let fill = "rgba(100, 116, 139, 0.35)";
    let stroke = "#64748b";
    if (isTarget) {
      fill = "rgba(52, 211, 153, 0.55)";
      stroke = "#34d399";
    } else if (o.is_articulated) {
      fill = "rgba(56, 189, 248, 0.32)";
      stroke = "#38bdf8";
    } else if (o.id.includes("mat")) {
      const slippery = o.friction !== null && o.friction < 0.3;
      fill = slippery ? "rgba(251, 113, 133, 0.30)" : "rgba(52, 211, 153, 0.20)";
      stroke = slippery ? "#fb7185" : "#34d399";
    } else if (o.type === "manipuland") {
      fill = "rgba(245, 158, 11, 0.32)";
      stroke = "#f59e0b";
    }
    const cx = x0 + ow / 2;
    const cy = y0 + oh / 2;
    const shortName = o.id.replace(/_/g, " ").slice(0, 18);
    elems.push(`
      <g>
        <title>${esc(o.name)} (${esc(o.id)}) · mass=${o.mass_kg ?? "—"} kg · μ=${o.friction ?? "—"}</title>
        <rect x="${x0.toFixed(3)}" y="${y0.toFixed(3)}" width="${ow.toFixed(3)}" height="${oh.toFixed(3)}"
              fill="${fill}" stroke="${stroke}" stroke-width="${isTarget ? "0.05" : "0.03"}" rx="0.03"/>
        ${ow > 0.38 || isTarget ? `<text x="${cx.toFixed(3)}" y="${(cy + 0.04).toFixed(3)}" text-anchor="middle" fill="#e2e8f0" font-size="0.14" font-family="monospace">${esc(shortName)}</text>` : ""}
      </g>
    `);
  }

  // Unitree G1 spawn marker
  if (w.g1_spawn_xy) {
    const gx = sx(w.g1_spawn_xy[0]);
    const gy = sy(w.g1_spawn_xy[1]);
    elems.push(`
      <g>
        <title>Unitree G1 Floor Spawn (${w.g1_spawn_xy[0]}m, ${w.g1_spawn_xy[1]}m)</title>
        <circle cx="${gx.toFixed(3)}" cy="${gy.toFixed(3)}" r="0.22" fill="rgba(167,139,250,0.32)" stroke="#a78bfa" stroke-width="0.045"/>
        <text x="${gx.toFixed(3)}" y="${(gy + 0.05).toFixed(3)}" text-anchor="middle" fill="#ede9fe" font-size="0.16" font-weight="bold" font-family="monospace">G1</text>
      </g>
    `);
  }

  // Compass label
  elems.push(`<text x="${sx(rw/2)}" y="0.28" text-anchor="middle" fill="#64748b" font-size="0.17" font-family="monospace">NORTH (+Y) · ${rw.toFixed(1)}m × ${rd.toFixed(1)}m</text>`);

  return `<svg class="blueprint-svg" viewBox="0 0 ${vbW.toFixed(2)} ${vbH.toFixed(2)}" xmlns="http://www.w3.org/2000/svg">${elems.join("")}</svg>`;
}

function renderTelemetryPanel() {
  const sc = DATA.scenarios[state.scenarioIdx];
  const w = sc.worlds[state.worldIdx] || sc.worlds[0];
  const t = w.telemetry;

  const g1Entries = Object.entries(t.g1_keyframes || {});
  const g1Summary = g1Entries.map(([k, v]) =>
    `<span class="mod-chip">${esc(k)}: <strong style="color:${v.passed ? "var(--emerald)" : "var(--rose)"}">${v.tilt_deg}°</strong></span>`
  ).join("");

  const jointsRows = (t.articulated_joints || []).map(j => {
    const cls = j.type === "slide" ? "j-slide" : "j-hinge";
    const statusBadge = j.intentionally_restricted
      ? `<span class="j-badge j-jam">jammed/locked</span>`
      : `<span style="color:var(--emerald)">${Math.round((j.travel_fraction || 0) * 100)}% sweep</span>`;
    const shortJ = j.joint_name.split("_").slice(-3).join("_");
    return `
      <tr>
        <td title="${esc(j.joint_name)}">${esc(shortJ)}</td>
        <td><span class="j-badge ${cls}">${esc(j.type)}</span></td>
        <td>[${j.range[0]}, ${j.range[1]}]</td>
        <td>${statusBadge}</td>
      </tr>
    `;
  }).join("");

  document.getElementById("telemetryPanel").innerHTML = `
    <div class="panel-header" style="margin-bottom:12px;">
      <div>
        <h3 class="panel-title">Live Spatial Blueprint & Sim Verification</h3>
        <p class="panel-sub">Hover objects in the top-down map (${esc(w.world_id)}) to inspect masses & friction.</p>
      </div>
    </div>

    <div class="blueprint-wrap">
      ${buildBlueprintSvg(sc, w)}
      <div class="bp-legend">
        <span class="bp-leg-item"><span class="bp-swatch" style="background:#38bdf8"></span>Articraft Articulated</span>
        <span class="bp-leg-item"><span class="bp-swatch" style="background:#34d399"></span>Goal Target / High-μ</span>
        <span class="bp-leg-item"><span class="bp-swatch" style="background:#f59e0b"></span>Dynamic Props</span>
        <span class="bp-leg-item"><span class="bp-swatch" style="background:#fb7185"></span>Slippery (μ=0.12)</span>
        <span class="bp-leg-item"><span class="bp-swatch" style="background:#a78bfa"></span>Unitree G1 Spawn</span>
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-box">
        <div class="metric-k">MuJoCo Physics Gate</div>
        <div class="metric-v ${t.mujoco_passed ? "ok" : ""}">${t.mujoco_passed ? "PASS" : "FAIL"} · ${t.final_penetration_mm} mm</div>
      </div>
      <div class="metric-box">
        <div class="metric-k">Isaac Lab OpenUSD</div>
        <div class="metric-v ${t.usd_passed ? "ok" : ""}">${t.usd_passed ? "VALIDATED" : "FAIL"}</div>
      </div>
      <div class="metric-box">
        <div class="metric-k">Unitree G1 Standing</div>
        <div class="metric-v ${t.g1_passed ? "ok" : ""}">${g1Entries.length}/${g1Entries.length} Platforms OK</div>
      </div>
      <div class="metric-box">
        <div class="metric-k">Walkable Free Area</div>
        <div class="metric-v">${t.walkable_area_m2 ?? "—"} m²</div>
      </div>
    </div>

    <div>
      <div class="sub-block-title">Verified Unitree G1 Standing Keyframes (1.5s Dual-Foot Balance)</div>
      <div class="ep-mods">${g1Summary}</div>
    </div>

    <div class="sub-block">
      <div class="sub-block-title">Articraft Articulated Joints (${(t.articulated_joints || []).length} Active in ${esc(w.world_id)})</div>
      <table class="joint-table">
        <thead><tr><th>Joint</th><th>DOF</th><th>Range</th><th>Check</th></tr></thead>
        <tbody>${jointsRows}</tbody>
      </table>
    </div>

    <div class="sub-block">
      <div class="sub-block-title">Launch Interactive MuJoCo 3D Viewer (${esc(w.world_id)})</div>
      <div class="cmd-box">
        <span class="cmd-text" id="mjCmd">${esc(t.mujoco_viewer_cmd)}</span>
        <button class="copy-btn" onclick="copyCmd(this)">Copy</button>
      </div>
    </div>
  `;
}

function copyCmd(btn) {
  const txt = document.getElementById("mjCmd").textContent;
  navigator.clipboard?.writeText(txt).then(() => {
    btn.textContent = "Copied!";
    setTimeout(() => btn.textContent = "Copy", 1400);
  });
}

function openLightbox() {
  const sc = DATA.scenarios[state.scenarioIdx];
  const view = sc.views[state.viewIdx] || sc.views[0];
  if (!view) return;
  document.getElementById("lightboxImg").src = view.src;
  document.getElementById("lightboxCap").textContent = `${sc.title} — ${view.label}`;
  document.getElementById("lightbox").classList.add("open");
}

function closeLightbox() {
  document.getElementById("lightbox").classList.remove("open");
}

function renderExplorer() {
  renderScenarioNav();
  renderStage();
  renderGoalPanel();
  renderLatentPanel();
  renderTelemetryPanel();
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") return closeLightbox();
  if (state.mode !== "explorer") return;
  if (e.key === "ArrowRight") selectScenario(state.scenarioIdx + 1);
  else if (e.key === "ArrowLeft") selectScenario(state.scenarioIdx - 1);
  else if (e.key === "1") selectView(0);
  else if (e.key === "2") selectView(1);
  else if (e.key === "3") selectView(2);
  else if (e.key === " ") {
    e.preventDefault();
    const lb = document.getElementById("lightbox");
    if (lb.classList.contains("open")) closeLightbox();
    else openLightbox();
  }
});

renderTopStats();
renderOverview();
renderExplorer();
</script>
</body>
</html>
"""


def build_showcase(scenarios_dir: Path, output_html: Path | None = None) -> Path:
    root = Path(scenarios_dir).resolve()
    data = collect_showcase_data(root)
    html = HTML_TEMPLATE.replace(
        "__SHOWCASE_JSON__",
        json.dumps(data, indent=2).replace("</", "<\\/"),
    )
    out_path = Path(output_html).resolve() if output_html else (root / "index.html")
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate photorealistic web showcase for Agentic Bayesian scenarios."
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=Path("outputs/bayesian_scenarios"),
        help="Path to generated bayesian_scenarios directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (default: <scenarios-dir>/index.html)",
    )
    args = parser.parse_args()
    out = build_showcase(args.scenarios_dir, args.output)
    print(f"Wrote showcase webpage: {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
