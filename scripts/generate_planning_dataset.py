#!/usr/bin/env python3
"""Quality-gated batch dataset generator and scene multiplier for robot planning.

Supports two workflows:
1. Full generation + verification + multiplication:
   Runs SceneSmith (``experiment=robot_planning_generation``) across a CSV of
   prompts or a built-in domain preset (``indoor_home``, ``office``,
   ``logistics_workcell``, ``mixed``), verifies each scene in MuJoCo + Isaac
   Lab USD + Blender photoreal + robot planning manifest, retries failed
   generations up to ``--max-retries``, and optionally multiplies each verified
   base scene into ``--variants-per-scene`` randomized variants.

2. Post-process & multiply existing scenes (``--postprocess-only``):
   Upgrades already-generated SceneSmith scene directories through MuJoCo
   settling + pose sync + Isaac Lab USD repair/validation + Cycles photoreal
   Blender + ``planning_manifest.json`` + parametric variant multiplication.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time

from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
from scenesmith.photoreal_blender.scene_assembler import (
    run_photoreal_blender_subprocess,
)
from scenesmith.robot_planning.manifest import (
    ROBOT_PRESETS,
    generate_planning_manifest,
)
from scenesmith.sim_export.config import SimExportConfig
from scenesmith.sim_export.runner import check_mujoco_env, run_sim_export_subprocess
from scenesmith.sim_export.scene_randomizer import (
    RandomizationConfig,
    randomize_scene_variants,
)

console_logger = logging.getLogger(__name__)

DOMAIN_PROMPTS: dict[str, list[str]] = {
    "indoor_home": [
        "A modern 5m by 4.5m kitchen with a walnut island counter, perimeter cabinetry, a coffee maker, ceramic mugs, a cutting board with bowls on the counter, and wide 1.2m aisles for a mobile manipulator.",
        "A bright 5.5m by 4.5m living room with a low oak coffee table, fabric sofa, sideboard cabinet with books and trays, and clear walking paths around the furniture.",
        "A 4.5m by 4m dining room with a rectangular wooden dining table, four chairs tucked neatly with space behind them, plates and glassware on the table, and a credenza against one wall.",
        "A 4.5m by 4m tidy bedroom with a bed, two nightstands with lamps and small personal objects, a dresser along the opposite wall, and open floor clearance in front of all furniture.",
    ],
    "office": [
        "A 6m by 5m robotics research office with two wooden desks along opposite walls, monitors, keyboards, notebooks, mugs, a shelving bookcase, and a wide 1.5m central corridor.",
        "A 5m by 4.5m conference and break room with a central table, four chairs, a kitchenette counter holding a kettle, cups, and snack boxes, with unobstructed robot access.",
        "A 5.5m by 4.5m hardware engineering workbench room with two heavy steel workbenches, plastic storage bins, hand tools, multimeter, and a clear 1.6m aisle between benches.",
    ],
    "logistics_workcell": [
        "A 9m by 7m warehouse receiving bay with a concrete floor, two industrial steel shelving racks along the west wall, a wooden pallet staging area with closed cardboard cartons, cartons placed on the lower and middle shelves, and a 2m aisle.",
        "An 8m by 6m fulfillment packing station with a steel packing table holding cardboard boxes and tape dispenser, two storage wire racks stocked with plastic totes, and wide forklift-free robot aisles.",
        "A 7m by 6m light-manufacturing assembly cell with an aluminum extrusion workbench, parts trays, storage shelving with labeled bins, and open approach clearance on all working sides.",
    ],
}
DOMAIN_PROMPTS["mixed"] = (
    DOMAIN_PROMPTS["indoor_home"]
    + DOMAIN_PROMPTS["office"]
    + DOMAIN_PROMPTS["logistics_workcell"]
)


def _load_prompts(
    prompts_csv: Path | None,
    domain_preset: str,
    num_scenes: int | None,
) -> list[str]:
    prompts: list[str] = []
    if prompts_csv is not None:
        with open(prompts_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "prompt" in reader.fieldnames:
                for row in reader:
                    text = (row.get("prompt") or "").strip()
                    if text:
                        prompts.append(text)
            else:
                f.seek(0)
                for row in csv.reader(f):
                    if row and row[0].strip() and row[0].strip().lower() != "prompt":
                        prompts.append(row[0].strip())
    else:
        bank = DOMAIN_PROMPTS.get(domain_preset, DOMAIN_PROMPTS["mixed"])
        prompts = list(bank)

    if num_scenes is not None and num_scenes > 0:
        if len(prompts) < num_scenes and prompts:
            repeated = [prompts[i % len(prompts)] for i in range(num_scenes)]
            prompts = repeated
        else:
            prompts = prompts[:num_scenes]
    return prompts


def _find_scene_state(scene_dir: Path) -> Path | None:
    for cand in (
        scene_dir / "combined_house" / "house_state_settled.json",
        scene_dir / "combined_house" / "house_state.json",
        scene_dir / "combined_house_stocked" / "house_state.json",
        scene_dir / "combined_house_after_wall_objects" / "house_state.json",
    ):
        if cand.exists():
            return cand
    return None


def _postprocess_single_scene(
    scene_dir: Path,
    robot_preset: str,
    weld_furniture: bool,
    export_usd: bool,
    render_photoreal: bool,
    photoreal_samples: int,
    lighting_preset: str,
    skip_existing: bool,
) -> dict[str, Any]:
    """Run MuJoCo gate + Isaac Lab USD + Photoreal Blender + Planning Manifest."""
    scene_root = scene_dir.resolve()
    manifest_path = scene_root / "planning_manifest.json"
    if skip_existing and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("verified"):
            console_logger.info(f"Skipping already verified scene: {scene_root.name}")
            return existing

    # Ensure combined_house/house_state.json exists if scene only has a staged snapshot.
    combined_state = scene_root / "combined_house" / "house_state.json"
    if not combined_state.exists():
        alt = _find_scene_state(scene_root)
        if alt is not None:
            combined_state.parent.mkdir(parents=True, exist_ok=True)
            combined_state.write_text(alt.read_text(encoding="utf-8"), encoding="utf-8")

    sim_cfg = SimExportConfig(
        enabled=True,
        weld_furniture=weld_furniture,
        export_usd=export_usd,
    )
    sim_report = run_sim_export_subprocess(scene_dir=scene_root, cfg=sim_cfg)

    if render_photoreal:
        pr_cfg = PhotorealBlenderConfig(
            enabled=True,
            lighting_preset=lighting_preset,
            samples=photoreal_samples,
        )
        run_photoreal_blender_subprocess(scene_dir=scene_root, cfg=pr_cfg)

    mpath = generate_planning_manifest(
        scene_dir=scene_root,
        robot_preset=robot_preset,
    )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["_sim_export_report"] = sim_report.to_dict()
    return manifest


def _run_scenesmith_generation(
    prompt: str,
    run_name: str,
    run_output_dir: Path,
    extra_overrides: list[str],
    render_photoreal: bool,
) -> Path | None:
    """Invoke SceneSmith main.py for a single prompt and return the generated scene_000 dir."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "main.py"),
        f"+name={run_name}",
        "experiment=robot_planning_generation",
        f'experiment.prompts=["{prompt.replace(chr(34), chr(39))}"]',
        f"hydra.run.dir={run_output_dir}",
        f"experiment.photoreal_blender.enabled={'true' if render_photoreal else 'false'}",
    ] + extra_overrides
    console_logger.info(f"Launching SceneSmith generation: {run_name}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        console_logger.warning(
            f"SceneSmith run '{run_name}' exited with code {proc.returncode}"
        )
    scene_dir = run_output_dir / "scene_000"
    return scene_dir if scene_dir.exists() else None


def _build_index_entry(manifest: dict[str, Any], scene_dir: Path, root: Path) -> dict[str, Any]:
    try:
        rel_dir = str(scene_dir.resolve().relative_to(root.resolve()))
    except ValueError:
        rel_dir = str(scene_dir.resolve())
    return {
        "scene_id": manifest.get("scene_id", scene_dir.name),
        "scene_dir": rel_dir,
        "verified": bool(manifest.get("verified", False)),
        "house_prompt": manifest.get("house_prompt", ""),
        "verification": manifest.get("verification", {}),
        "counts": manifest.get("counts", {}),
        "artifacts": manifest.get("artifacts", {}),
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Generate, verify, and multiply robot-planning SceneSmith datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory for generated dataset and dataset_index.json.",
    )
    parser.add_argument(
        "--postprocess-only",
        type=Path,
        nargs="+",
        default=None,
        help="Skip LLM generation; post-process and optionally multiply existing scene dir(s).",
    )
    parser.add_argument(
        "--prompts-csv",
        type=Path,
        default=None,
        help="CSV file containing a 'prompt' column for generation mode.",
    )
    parser.add_argument(
        "--domain-preset",
        choices=sorted(DOMAIN_PROMPTS.keys()),
        default="mixed",
        help="Built-in prompt preset when --prompts-csv is omitted.",
    )
    parser.add_argument(
        "--num-scenes",
        type=int,
        default=None,
        help="Number of base scenes to generate.",
    )
    parser.add_argument(
        "--variants-per-scene",
        type=int,
        default=0,
        help="Number of randomized physics-verified variants per base scene.",
    )
    parser.add_argument(
        "--robot-preset",
        choices=sorted(ROBOT_PRESETS.keys()),
        default="mobile_manipulator",
        help="Robot kinematic footprint preset for reachability and manifests.",
    )
    parser.add_argument(
        "--weld-furniture",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Weld furniture for simulator stability (default: true).",
    )
    parser.add_argument(
        "--export-usd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export and validate Isaac Lab USD (default: true).",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip Cycles photoreal Blender assembly/rendering for maximum throughput.",
    )
    parser.add_argument(
        "--photoreal-samples",
        type=int,
        default=96,
        help="Cycles sample count when photoreal rendering is enabled.",
    )
    parser.add_argument(
        "--lighting-preset",
        type=str,
        default="auto",
        help="Base lighting preset for photoreal Blender renders.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum generation retries per prompt if verification fails.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenes that already have a verified planning_manifest.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for variant randomization.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra CLI override passed to main.py (repeatable).",
    )
    args = parser.parse_args(argv)

    ok_env, env_msg = check_mujoco_env()
    if not ok_env:
        console_logger.error(f"MuJoCo export environment check failed: {env_msg}")
        return 2

    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    render_photoreal = not args.no_render
    entries: list[dict[str, Any]] = []
    start_ts = time.time()

    if args.postprocess_only:
        base_dirs: list[Path] = []
        for path in args.postprocess_only:
            p = path.resolve()
            if _find_scene_state(p) is not None:
                base_dirs.append(p)
            else:
                # Discover child scene_* directories.
                for child in sorted(p.glob("scene_*")):
                    if child.is_dir() and _find_scene_state(child) is not None:
                        base_dirs.append(child)

        for idx, base_dir in enumerate(base_dirs):
            console_logger.info(
                f"[{idx + 1}/{len(base_dirs)}] Post-processing {base_dir}"
            )
            manifest = _postprocess_single_scene(
                scene_dir=base_dir,
                robot_preset=args.robot_preset,
                weld_furniture=args.weld_furniture,
                export_usd=args.export_usd,
                render_photoreal=render_photoreal,
                photoreal_samples=args.photoreal_samples,
                lighting_preset=args.lighting_preset,
                skip_existing=args.skip_existing,
            )
            entries.append(_build_index_entry(manifest, base_dir, out_root))

            if args.variants_per_scene > 0:
                rand_cfg = RandomizationConfig(
                    num_variants=args.variants_per_scene,
                    seed=args.seed + idx * 101,
                    weld_furniture=args.weld_furniture,
                    export_usd=args.export_usd,
                    run_photoreal_blender=render_photoreal,
                    photoreal_samples=args.photoreal_samples,
                    robot_preset=args.robot_preset,
                )
                v_results = randomize_scene_variants(
                    base_scene_dir=base_dir,
                    output_root=out_root / f"{base_dir.name}_variants",
                    config=rand_cfg,
                )
                for vr in v_results:
                    if vr.manifest_path and Path(vr.manifest_path).exists():
                        vm = json.loads(
                            Path(vr.manifest_path).read_text(encoding="utf-8")
                        )
                        entries.append(
                            _build_index_entry(vm, Path(vr.variant_dir), out_root)
                        )
    else:
        prompts = _load_prompts(
            prompts_csv=args.prompts_csv,
            domain_preset=args.domain_preset,
            num_scenes=args.num_scenes,
        )
        for idx, prompt in enumerate(prompts):
            verified_scene_dir: Path | None = None
            verified_manifest: dict[str, Any] | None = None

            for attempt in range(1, args.max_retries + 2):
                run_name = f"ds_scene_{idx:04d}_try{attempt}"
                run_dir = out_root / f"scene_{idx:04d}"
                if attempt > 1:
                    run_dir = out_root / f"scene_{idx:04d}_retry{attempt - 1}"

                existing_scene = run_dir / "scene_000"
                if (
                    args.skip_existing
                    and (existing_scene / "planning_manifest.json").exists()
                ):
                    m = json.loads(
                        (existing_scene / "planning_manifest.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    if m.get("verified"):
                        verified_scene_dir = existing_scene
                        verified_manifest = m
                        break

                scene_dir = _run_scenesmith_generation(
                    prompt=prompt,
                    run_name=run_name,
                    run_output_dir=run_dir,
                    extra_overrides=args.override,
                    render_photoreal=render_photoreal,
                )
                if scene_dir is None:
                    continue

                mpath = scene_dir / "planning_manifest.json"
                if mpath.exists():
                    manifest = json.loads(mpath.read_text(encoding="utf-8"))
                else:
                    manifest = _postprocess_single_scene(
                        scene_dir=scene_dir,
                        robot_preset=args.robot_preset,
                        weld_furniture=args.weld_furniture,
                        export_usd=args.export_usd,
                        render_photoreal=render_photoreal,
                        photoreal_samples=args.photoreal_samples,
                        lighting_preset=args.lighting_preset,
                        skip_existing=False,
                    )
                if manifest.get("verified"):
                    verified_scene_dir = scene_dir
                    verified_manifest = manifest
                    break
                console_logger.warning(
                    f"Scene {idx} attempt {attempt} failed verification; retrying..."
                )

            if verified_scene_dir is not None and verified_manifest is not None:
                entries.append(
                    _build_index_entry(verified_manifest, verified_scene_dir, out_root)
                )
                if args.variants_per_scene > 0:
                    rand_cfg = RandomizationConfig(
                        num_variants=args.variants_per_scene,
                        seed=args.seed + idx * 101,
                        weld_furniture=args.weld_furniture,
                        export_usd=args.export_usd,
                        run_photoreal_blender=render_photoreal,
                        photoreal_samples=args.photoreal_samples,
                        robot_preset=args.robot_preset,
                    )
                    v_results = randomize_scene_variants(
                        base_scene_dir=verified_scene_dir,
                        output_root=out_root / f"scene_{idx:04d}_variants",
                        config=rand_cfg,
                    )
                    for vr in v_results:
                        if vr.manifest_path and Path(vr.manifest_path).exists():
                            vm = json.loads(
                                Path(vr.manifest_path).read_text(encoding="utf-8")
                            )
                            entries.append(
                                _build_index_entry(vm, Path(vr.variant_dir), out_root)
                            )

    num_verified = sum(1 for e in entries if e.get("verified"))
    index_data = {
        "schema_version": "1.0",
        "created_at_unix": time.time(),
        "elapsed_seconds": round(time.time() - start_ts, 2),
        "robot_preset": args.robot_preset,
        "total_scenes": len(entries),
        "verified_scenes": num_verified,
        "pass_rate": round(num_verified / max(len(entries), 1), 4),
        "scenes": entries,
    }
    index_path = out_root / "dataset_index.json"
    index_path.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")
    console_logger.info(
        f"Dataset complete: {num_verified}/{len(entries)} verified -> {index_path}"
    )
    return 0 if num_verified > 0 or len(entries) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
