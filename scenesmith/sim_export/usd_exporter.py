"""OpenUSD + Isaac Lab export pipeline built on top of MuJoCo MJCF."""

from __future__ import annotations

import logging
import re

from pathlib import Path
from typing import Any

from scenesmith.sim_export.isaac_lab_manifest import generate_isaac_lab_manifest
from scenesmith.sim_export.isaac_usd_repair import fix_physics_layer_for_isaac_lab
from scenesmith.sim_export.usd_material_upgrader import (
    upgrade_usd_materials_from_body_map,
)
from scenesmith.sim_export.usd_validator import (
    find_usd_stage_path,
    validate_usd_for_isaac_lab,
)

console_logger = logging.getLogger(__name__)


def export_mujoco_to_isaac_usd(
    scene_xml_path: Path,
    output_dir: Path,
    body_map_path: Path | None = None,
    apply_isaac_sim_fix: bool = True,
    upgrade_pbr_materials: bool = True,
    validate_usd: bool = True,
    articulated_collision_mode: str = "preserve",
) -> dict[str, Any]:
    """Convert MuJoCo MJCF to an Isaac Lab–ready USD directory and validate it."""
    try:
        import bpy  # noqa: F401

        raise RuntimeError(
            "USD export cannot run in the same environment as bpy (pxr conflict). "
            "Use `.mujoco_venv/bin/python`."
        )
    except ImportError:
        pass

    import mujoco_usd_converter
    import usdex.core

    from pxr import Usd

    usd_dir = output_dir / "usd"
    usd_dir.mkdir(parents=True, exist_ok=True)

    xml_for_usd = scene_xml_path.read_text(encoding="utf-8")
    # Strip built-in checker grid texture/material/ground_plane unsupported in USD.
    xml_for_usd = re.sub(r'<texture[^>]*name="grid"[^/]*/>\s*', "", xml_for_usd)
    xml_for_usd = re.sub(r'<material[^>]*name="grid"[^/]*/>\s*', "", xml_for_usd)
    xml_for_usd = re.sub(r'<geom[^>]*name="ground_plane"[^/]*/>\s*', "", xml_for_usd)
    xml_for_usd = re.sub(r'meshdir="meshes"', 'meshdir="../meshes"', xml_for_usd)
    xml_for_usd = re.sub(
        r'texturedir="meshes"', 'texturedir="../meshes"', xml_for_usd
    )

    usd_xml_path = usd_dir / "scene_for_usd.xml"
    usd_xml_path.write_text(xml_for_usd, encoding="utf-8")

    try:
        converter = mujoco_usd_converter.Converter()
        asset = converter.convert(str(usd_xml_path), str(usd_dir))
        stage: Usd.Stage = Usd.Stage.Open(asset.path)
        usdex.core.saveStage(
            stage,
            comment="Exported from SceneSmith for Isaac Lab via mujoco-usd-converter",
        )
    finally:
        usd_xml_path.unlink(missing_ok=True)

    if body_map_path is None:
        candidate = output_dir / "mujoco_body_map.json"
        if candidate.exists():
            body_map_path = candidate

    pbr_stats: dict[str, int] = {}
    if upgrade_pbr_materials and body_map_path is not None:
        pbr_stats = upgrade_usd_materials_from_body_map(
            usd_dir=usd_dir, body_map_path=body_map_path
        )

    repair_stats: dict[str, int] = {}
    physics_path = usd_dir / "Payload" / "Physics.usda"
    if apply_isaac_sim_fix and physics_path.exists():
        repair_stats = fix_physics_layer_for_isaac_lab(
            physics_usda_path=physics_path,
            articulated_collision_mode=articulated_collision_mode,
            body_map_path=body_map_path,
        )

    manifest_path, snippet_path = generate_isaac_lab_manifest(
        usd_dir=usd_dir, body_map_path=body_map_path
    )

    validation_report: dict[str, Any] = {"passed": True}
    if validate_usd:
        validation_report = validate_usd_for_isaac_lab(usd_dir=usd_dir)

    stage_path = find_usd_stage_path(usd_dir)
    return {
        "usd_dir": str(usd_dir),
        "usd_scene_path": str(stage_path),
        "isaac_manifest_path": str(manifest_path),
        "isaac_snippet_path": str(snippet_path),
        "pbr_upgrade_stats": pbr_stats,
        "repair_stats": repair_stats,
        "validation": validation_report,
    }
