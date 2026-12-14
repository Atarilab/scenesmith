"""Subprocess bridge to run MuJoCo + Isaac Lab USD export from the main .venv.

Because ``bpy`` (Blender Python) and ``mujoco-usd-converter`` ship incompatible
OpenUSD (``pxr``) builds, SceneSmith runs simulator export & validation inside
``.mujoco_venv`` via this thin subprocess wrapper.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

from pathlib import Path
from typing import Any

from scenesmith.sim_export.config import SimExportConfig, SimExportReport

console_logger = logging.getLogger(__name__)


def resolve_mujoco_python(configured: str | None = None) -> Path | None:
    """Locate the Python interpreter that has ``mujoco`` + ``mujoco-usd-converter``."""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    env_py = os.environ.get("SCENESMITH_MUJOCO_PYTHON")
    if env_py:
        candidates.append(Path(env_py))

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / ".mujoco_venv" / "bin" / "python")

    for candidate in candidates:
        if candidate.exists():
            # Preserve virtualenv symlink path (do NOT resolve to base CPython).
            return candidate.absolute()

    # Fallback: check if the current interpreter already has mujoco installed.
    try:
        import mujoco  # noqa: F401

        return Path(sys.executable).absolute()
    except ImportError:
        return None


def check_mujoco_env(configured: str | None = None) -> tuple[bool, str]:
    """Check whether the MuJoCo/USD export environment is ready."""
    py = resolve_mujoco_python(configured)
    if py is None:
        return (
            False,
            "MuJoCo export environment not found. Run `./scripts/setup_mujoco_export.sh` "
            "or set SCENESMITH_MUJOCO_PYTHON.",
        )
    probe = subprocess.run(
        [str(py), "-c", "import mujoco, pxr, mujoco_usd_converter; print('ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0 and "ok" in probe.stdout:
        return True, str(py)
    return (
        False,
        f"Interpreter {py} is missing required simulator export packages "
        f"({probe.stderr.strip()}). Re-run `./scripts/setup_mujoco_export.sh`.",
    )


def run_sim_export_subprocess(
    scene_dir: Path,
    cfg: SimExportConfig | dict[str, Any] | None = None,
    output_dir: Path | None = None,
    timeout_s: float = 600.0,
) -> SimExportReport:
    """Invoke ``python -m scenesmith.sim_export.cli`` inside ``.mujoco_venv``."""
    sim_cfg = (
        cfg
        if isinstance(cfg, SimExportConfig)
        else SimExportConfig.from_dict(cfg if isinstance(cfg, dict) else None)
    )
    scene_path = Path(scene_dir).resolve()
    py = resolve_mujoco_python(sim_cfg.mujoco_python)
    if py is None:
        msg = (
            "MuJoCo/USD export environment not found (.mujoco_venv missing). "
            "Run `./scripts/setup_mujoco_export.sh`."
        )
        console_logger.error(msg)
        return SimExportReport(
            passed=False, scene_dir=str(scene_path), errors=[msg]
        )

    out_dir = Path(output_dir).resolve() if output_dir else (scene_path / "mujoco")
    report_path = out_dir / "sim_export_report.json"

    cmd = [
        str(py),
        "-m",
        "scenesmith.sim_export.cli",
        str(scene_path),
        "--output",
        str(out_dir),
        "--report-json",
        str(report_path),
        "--articulated-collision-mode",
        sim_cfg.articulated_collision_mode,
        "--settle-duration",
        str(sim_cfg.mujoco_validation.settle_duration_s),
        "--max-initial-penetration-mm",
        str(sim_cfg.mujoco_validation.max_initial_penetration_mm),
        "--max-lin-vel",
        str(sim_cfg.mujoco_validation.max_settle_linear_vel_mps),
        "--max-ang-vel",
        str(sim_cfg.mujoco_validation.max_settle_angular_vel_radps),
    ]
    if not sim_cfg.include_floor_plan:
        cmd.append("--no-floor-plan")
    if sim_cfg.weld_furniture:
        cmd.append("--weld-furniture")
    if sim_cfg.export_both_weld_modes:
        cmd.append("--export-both-weld-modes")
    if not sim_cfg.mujoco_validation.enabled:
        cmd.append("--skip-settle")
    if not sim_cfg.mujoco_validation.perturbation_test:
        cmd.append("--no-perturbation-test")
    if not sim_cfg.mujoco_validation.remove_unstable_manipulands:
        cmd.append("--keep-unstable-manipulands")
    if not sim_cfg.mujoco_validation.sweep_articulated_joints:
        cmd.append("--skip-joint-sweep")
    if not sim_cfg.sync_settled_poses:
        cmd.append("--no-sync-poses")
    if sim_cfg.export_usd:
        cmd.append("--usd")
    if not sim_cfg.apply_isaac_sim_fix:
        cmd.append("--skip-isaac-sim-fix")
    if not sim_cfg.upgrade_usd_pbr_materials:
        cmd.append("--skip-usd-pbr-upgrade")
    if not sim_cfg.validate_usd:
        cmd.append("--skip-usd-validation")

    repo_root = Path(__file__).resolve().parents[2]
    console_logger.info(f"Running sim_export subprocess: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )

    if report_path.exists() and proc.returncode in (0, 1):
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            # A failed subprocess can leave a previous successful report behind.
            if bool(payload["passed"]) == (proc.returncode == 0):
                return SimExportReport(**payload)
        except Exception as exc:
            console_logger.warning(f"Failed to parse {report_path}: {exc}")

    err = (
        f"sim_export subprocess exited with code {proc.returncode}: "
        f"{proc.stderr.strip() or proc.stdout.strip()}"
    )
    console_logger.error(err)
    return SimExportReport(passed=False, scene_dir=str(scene_path), errors=[err])
