"""Configuration and report dataclasses for simulator export and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MuJoCoValidationConfig:
    """Thresholds and simulation settings for live MuJoCo physics validation."""

    enabled: bool = True
    settle_duration_s: float = 2.5
    timestep_s: float = 0.002
    perturbation_test: bool = True
    perturbation_accel_mps2: float = 0.35
    perturbation_duration_s: float = 0.2
    post_perturbation_settle_s: float = 0.8
    max_initial_penetration_mm: float = 3.0
    auto_depenetrate_max_lift_mm: float = 15.0
    max_settle_linear_vel_mps: float = 0.03
    max_settle_angular_vel_radps: float = 0.15
    max_furniture_tilt_deg: float = 25.0
    max_manipuland_drop_m: float = 0.35
    floor_clip_z_m: float = -0.15
    remove_unstable_manipulands: bool = True
    sweep_articulated_joints: bool = True
    min_joint_travel_fraction: float = 0.35
    audit_contact_witnesses: bool = False
    surface_tolerance_mm: float = 3.5


@dataclass
class SimExportConfig:
    """Master configuration for MuJoCo + Isaac Lab USD export and verification."""

    enabled: bool = True
    mujoco_python: str | None = None
    include_floor_plan: bool = True
    weld_furniture: bool = True
    export_both_weld_modes: bool = False
    sync_settled_poses: bool = True
    export_usd: bool = True
    apply_isaac_sim_fix: bool = True
    upgrade_usd_pbr_materials: bool = True
    validate_usd: bool = True
    articulated_collision_mode: str = "preserve"
    mujoco_validation: MuJoCoValidationConfig = field(
        default_factory=MuJoCoValidationConfig
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SimExportConfig":
        """Build a SimExportConfig from a Hydra/OmegaConf dict."""
        if not data:
            return cls()
        mj_val_raw = data.get("mujoco_validation") or {}
        mj_val = MuJoCoValidationConfig(
            enabled=bool(
                data.get("settle_in_mujoco", mj_val_raw.get("enabled", True))
            ),
            settle_duration_s=float(
                data.get(
                    "settle_duration_s",
                    mj_val_raw.get("settle_duration_s", 2.5),
                )
            ),
            timestep_s=float(mj_val_raw.get("timestep_s", 0.002)),
            perturbation_test=bool(
                data.get(
                    "perturbation_test",
                    mj_val_raw.get("perturbation_test", True),
                )
            ),
            max_initial_penetration_mm=float(
                data.get(
                    "max_initial_penetration_mm",
                    mj_val_raw.get("max_initial_penetration_mm", 3.0),
                )
            ),
            max_settle_linear_vel_mps=float(
                data.get(
                    "max_settle_linear_vel_mps",
                    mj_val_raw.get("max_settle_linear_vel_mps", 0.03),
                )
            ),
            max_settle_angular_vel_radps=float(
                data.get(
                    "max_settle_angular_vel_radps",
                    mj_val_raw.get("max_settle_angular_vel_radps", 0.15),
                )
            ),
            remove_unstable_manipulands=bool(
                data.get(
                    "remove_unstable_manipulands",
                    mj_val_raw.get("remove_unstable_manipulands", True),
                )
            ),
            sweep_articulated_joints=bool(
                mj_val_raw.get("sweep_articulated_joints", True)
            ),
            audit_contact_witnesses=bool(
                mj_val_raw.get("audit_contact_witnesses", False)
            ),
            surface_tolerance_mm=float(
                mj_val_raw.get("surface_tolerance_mm", 3.5)
            ),
        )
        return cls(
            enabled=bool(data.get("enabled", True)),
            mujoco_python=data.get("mujoco_python"),
            include_floor_plan=bool(data.get("include_floor_plan", True)),
            weld_furniture=bool(data.get("weld_furniture", True)),
            export_both_weld_modes=bool(data.get("export_both_weld_modes", False)),
            sync_settled_poses=bool(data.get("sync_settled_poses", True)),
            export_usd=bool(data.get("export_usd", True)),
            apply_isaac_sim_fix=bool(data.get("apply_isaac_sim_fix", True)),
            upgrade_usd_pbr_materials=bool(
                data.get("upgrade_usd_pbr_materials", True)
            ),
            validate_usd=bool(data.get("validate_usd", True)),
            articulated_collision_mode=str(
                data.get("articulated_collision_mode", "preserve")
            ),
            mujoco_validation=mj_val,
        )


@dataclass
class SimExportReport:
    """Summary returned by the end-to-end simulator export & validation stage."""

    passed: bool
    scene_dir: str
    mujoco_xml_path: str | None = None
    usd_scene_path: str | None = None
    settled_state_path: str | None = None
    physics_report_path: str | None = None
    usd_report_path: str | None = None
    isaac_manifest_path: str | None = None
    mujoco_passed: bool = False
    usd_passed: bool = False
    removed_object_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
