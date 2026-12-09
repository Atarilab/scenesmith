"""Generate Isaac Lab scene manifest and drop-in InteractiveSceneCfg snippet."""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any

from pxr import Usd, UsdPhysics

from scenesmith.sim_export.usd_validator import find_usd_stage_path


def generate_isaac_lab_manifest(
    usd_dir: Path,
    body_map_path: Path | None = None,
) -> tuple[Path, Path]:
    """Emit ``isaac_lab_scene_manifest.json`` and ``isaac_lab_env_snippet.py``."""
    stage_path = find_usd_stage_path(usd_dir)
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise RuntimeError(f"Could not open USD stage: {stage_path}")

    bodies_meta: dict[str, Any] = {}
    if body_map_path and body_map_path.exists():
        bodies_meta = json.loads(body_map_path.read_text(encoding="utf-8")).get(
            "bodies", {}
        )

    root_prim = stage.GetDefaultPrim()
    root_path = root_prim.GetPath() if root_prim else None
    geometry_prim = (
        stage.GetPrimAtPath(root_path.AppendChild("Geometry")) if root_path else None
    )

    static_prims: list[dict[str, Any]] = []
    dynamic_prims: list[dict[str, Any]] = []
    articulated_prims: list[dict[str, Any]] = []

    if geometry_prim and geometry_prim.IsValid():
        for wrapper in geometry_prim.GetChildren():
            wname = wrapper.GetName()
            wpath = str(wrapper.GetPath())
            mob_attr = wrapper.GetAttribute("scenesmith:mobility")
            mobility = (
                str(mob_attr.Get())
                if (mob_attr and mob_attr.HasValue())
                else (
                    "articulated"
                    if wrapper.HasAPI(UsdPhysics.ArticulationRootAPI)
                    else ("dynamic" if wrapper.HasAPI(UsdPhysics.RigidBodyAPI) else "static")
                )
            )
            meta = bodies_meta.get(wname, {})
            entry = {
                "name": wname,
                "prim_path": wpath,
                "object_id": meta.get("object_id", wname),
                "object_type": meta.get("object_type", "unknown"),
                "material": meta.get("material", "wood"),
                "room_id": meta.get("room_id", ""),
            }
            if mobility == "articulated":
                entry["joints"] = meta.get("joints", [])
                articulated_prims.append(entry)
            elif mobility == "dynamic":
                dynamic_prims.append(entry)
            else:
                static_prims.append(entry)

    manifest = {
        "usd_scene_file": stage_path.name,
        "usd_scene_path": str(stage_path.resolve()),
        "default_prim": str(root_path) if root_path else "",
        "recommended_simulation_cfg": {
            "dt": 1.0 / 120.0,
            "render_interval": 2,
            "gravity": [0.0, 0.0, -9.81],
            "physx": {
                "solver_type": 1,
                "enable_ccd": True,
                "enable_stabilization": True,
                "bounce_threshold_velocity": 0.2,
                "gpu_max_rigid_contact_count": 2**21,
                "gpu_max_rigid_patch_count": 5 * 2**15,
            },
        },
        "static_objects": static_prims,
        "dynamic_objects": dynamic_prims,
        "articulated_objects": articulated_prims,
    }

    manifest_path = usd_dir / "isaac_lab_scene_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    snippet_code = f'''"""Auto-generated Isaac Lab scene configuration snippet for {usd_dir.parent.name}."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

SCENE_USD_PATH = str((Path(__file__).resolve().parent / "{stage_path.name}"))


@configclass
class GeneratedPlanningSceneCfg(InteractiveSceneCfg):
    """Drop-in Isaac Lab InteractiveSceneCfg referencing the repaired USD scene."""

    environment = AssetBaseCfg(
        prim_path="{{ENV_REGEX_NS}}/Scene",
        spawn=sim_utils.UsdFileCfg(
            usd_path=SCENE_USD_PATH,
        ),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.98)),
    )
'''
    snippet_path = usd_dir / "isaac_lab_env_snippet.py"
    snippet_path.write_text(snippet_code, encoding="utf-8")
    return manifest_path, snippet_path
