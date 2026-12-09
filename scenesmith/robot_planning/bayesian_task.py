"""Structured schema and latent-world materializer for Agentic Bayesian planning tasks.

Defines ``bayesian_task.json``: a machine-readable representation of latent
physical parameters, structural/causal wiring graphs, hidden object occupancy,
unknown joint kinematics, recommended epistemic (information-gathering) actions,
and ground-truth parameter realizations across visually-identical world copies.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from scenesmith.agent_utils.articraft_bridge import mutate_sdf_latent_parameters

console_logger = logging.getLogger(__name__)


@dataclass
class LatentVariableSpec:
    """One uncertain world variable over which the Bayesian agent holds a belief."""

    var_id: str
    category: str  # "physics_param" | "structural_causal" | "hidden_occupancy" | "kinematic_mechanism"
    description: str
    target_ids: list[str]
    domain: list[Any] | dict[str, Any]
    prior: dict[str, Any]
    observable_via: list[str] = field(default_factory=list)


@dataclass
class CausalRuleSpec:
    """Structural cause-effect relationship (e.g., switch -> light or plate -> lock)."""

    rule_id: str
    description: str
    trigger: dict[str, Any]
    effect: dict[str, Any]
    observable_signal: str


@dataclass
class EpistemicActionSpec:
    """Low-cost active information-gathering action that reduces belief entropy."""

    action_id: str
    description: str
    target_object_id: str
    target_latent_vars: list[str]
    observation_modalities: list[str]
    estimated_cost: float = 1.0


@dataclass
class StandingPlatformSpec:
    """Verified flat climbable surface (step-stool, ladder tread, stair tread, mezzanine)."""

    platform_id: str
    object_id: str
    center_xy: list[float]
    top_z_m: float
    size_xy_m: list[float]
    step_rise_m: float
    stand_yaw_rad: float = 0.0
    requires_repositioning: bool = False


@dataclass
class ObjectMutationSpec:
    """Per-object latent physics/kinematic/placement mutation for one world realization."""

    object_id: str
    room_id: str
    mass_kg: float | None = None
    mass_scale: float | None = None
    com_offset_xyz: list[float] | None = None
    friction_mu: float | None = None
    friction_mu2: float | None = None
    joint_overrides: dict[str, dict[str, Any]] | None = None
    translation_override: list[float] | None = None
    rotation_wxyz_override: list[float] | None = None
    sdf_override_relpath: str | None = None
    metadata_updates: dict[str, Any] = field(default_factory=dict)


@dataclass
class LatentWorldSpec:
    """Concrete ground-truth latent realization of a scenario (e.g., world_0..2)."""

    world_id: str
    summary: str
    latent_assignments: dict[str, Any]
    causal_rules: list[CausalRuleSpec] = field(default_factory=list)
    object_mutations: list[ObjectMutationSpec] = field(default_factory=list)
    optimal_plan_sketch: list[str] = field(default_factory=list)


@dataclass
class BayesianScenarioTask:
    """Top-level ``bayesian_task.json`` specification for a scenario family."""

    scenario_id: str
    title: str
    task_description: str
    goal_condition: dict[str, Any]
    robot_preset: str
    bayesian_capabilities_showcased: list[str]
    latent_variables: list[LatentVariableSpec]
    epistemic_actions: list[EpistemicActionSpec]
    standing_platforms: list[StandingPlatformSpec] = field(default_factory=list)
    worlds: list[LatentWorldSpec] = field(default_factory=list)
    world_artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    schema_version: str = "1.0"

    def validate(self) -> list[str]:
        """Return list of schema consistency errors (empty if valid)."""
        errors: list[str] = []
        var_ids = {v.var_id for v in self.latent_variables}
        if not var_ids:
            errors.append("Scenario defines zero latent_variables")

        for lv in self.latent_variables:
            prior = lv.prior or {}
            if prior.get("type") == "categorical":
                probs = prior.get("probs") or {}
                if not probs:
                    errors.append(f"Latent variable '{lv.var_id}' has empty categorical probs")
                else:
                    total = sum(float(p) for p in probs.values())
                    if abs(total - 1.0) > 1e-3:
                        errors.append(
                            f"Latent variable '{lv.var_id}' prior probs sum to {total:.4f} != 1.0"
                        )

        for ea in self.epistemic_actions:
            for vid in ea.target_latent_vars:
                if vid not in var_ids:
                    errors.append(
                        f"Epistemic action '{ea.action_id}' references unknown var '{vid}'"
                    )

        for w in self.worlds:
            missing = var_ids - set(w.latent_assignments.keys())
            if missing:
                errors.append(
                    f"World '{w.world_id}' missing assignments for latent vars: {sorted(missing)}"
                )
        return errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, output_path: Path) -> Path:
        errs = self.validate()
        if errs:
            raise ValueError(
                f"Invalid BayesianScenarioTask '{self.scenario_id}': " + "; ".join(errs)
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return output_path


def _resolve_object_sdf(raw_sdf: str | None, base_scene_dir: Path, room_id: str) -> Path | None:
    if not raw_sdf:
        return None
    p = Path(raw_sdf)
    if p.is_absolute():
        return p if p.exists() else None
    for cand in (base_scene_dir / f"room_{room_id}" / p, base_scene_dir / p):
        if cand.exists():
            return cand.resolve()
    return None


def materialize_latent_world(
    base_scene_dir: Path,
    world_dir: Path,
    world_spec: LatentWorldSpec,
) -> Path:
    """Create a visually-identical latent-world scene directory from a canonical base scene.

    Symlinks shared read-only directories (``floor_plans``, ``room_geometry``,
    ``materials``, ``package.xml``, ``house_layout.json``) and clones only the
    SDF directories of mutated objects into ``world_dir/latent_assets/`` so
    visual appearance at ``t=0`` is unchanged while MuJoCo/Isaac Lab physics
    and kinematics strictly realize ``world_spec.latent_assignments``.
    """
    base_root = Path(base_scene_dir).resolve()
    dst_root = Path(world_dir).resolve()
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    # Symlink shared architecture/materials/base assets.
    for entry_name in (
        "floor_plans",
        "room_geometry",
        "materials",
        "generated_assets",
        "package.xml",
        "house_layout.json",
    ):
        src = base_root / entry_name
        dst = dst_root / entry_name
        if src.exists() and not dst.exists():
            os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
    for child in base_root.iterdir():
        if child.is_dir() and child.name.startswith("room_"):
            dst = dst_root / child.name
            if not dst.exists():
                os.symlink(child.resolve(), dst, target_is_directory=True)

    base_state_path = base_root / "combined_house" / "house_state.json"
    if not base_state_path.exists():
        raise FileNotFoundError(f"Base house_state.json not found: {base_state_path}")
    state = copy.deepcopy(json.loads(base_state_path.read_text(encoding="utf-8")))

    latent_assets_root = dst_root / "latent_assets"
    latent_assets_root.mkdir(parents=True, exist_ok=True)

    for mut in world_spec.object_mutations:
        room_data = (state.get("rooms") or {}).get(mut.room_id)
        if not room_data:
            console_logger.warning(
                f"World '{world_spec.world_id}': room '{mut.room_id}' not found"
            )
            continue
        obj_data = (room_data.get("objects") or {}).get(mut.object_id)
        if not obj_data:
            console_logger.warning(
                f"World '{world_spec.world_id}': object '{mut.object_id}' not found"
            )
            continue

        # Optional SDF swap (e.g. pull_hinge vs push_hinge vs sliding door sharing visuals).
        if mut.sdf_override_relpath:
            override_path = _resolve_object_sdf(
                mut.sdf_override_relpath, base_root, mut.room_id
            )
            if override_path is not None:
                obj_data["sdf_path"] = str(override_path)

        # Apply physics/joint mutations into a cloned per-world SDF directory.
        needs_sdf_mut = any(
            x is not None
            for x in (
                mut.mass_kg,
                mut.mass_scale,
                mut.com_offset_xyz,
                mut.friction_mu,
                mut.friction_mu2,
                mut.joint_overrides,
            )
        )
        if needs_sdf_mut:
            src_sdf = _resolve_object_sdf(
                obj_data.get("sdf_path"), base_root, mut.room_id
            )
            if src_sdf is not None:
                mut_dir = latent_assets_root / f"{mut.room_id}_{mut.object_id}"
                new_sdf = mutate_sdf_latent_parameters(
                    source_sdf_path=src_sdf,
                    dest_sdf_dir=mut_dir,
                    mass_kg=mut.mass_kg,
                    mass_scale=mut.mass_scale,
                    com_offset_xyz=(
                        tuple(mut.com_offset_xyz) if mut.com_offset_xyz else None
                    ),
                    friction_mu=mut.friction_mu,
                    friction_mu2=mut.friction_mu2,
                    joint_overrides=mut.joint_overrides,
                )
                obj_data["sdf_path"] = str(new_sdf)

        # Optional pose override (e.g. hiding target object inside a closed compartment).
        if mut.translation_override is not None:
            obj_data.setdefault("transform", {})["translation"] = [
                float(v) for v in mut.translation_override
            ]
        if mut.rotation_wxyz_override is not None:
            obj_data.setdefault("transform", {})["rotation_wxyz"] = [
                float(v) for v in mut.rotation_wxyz_override
            ]

        # Update semantic/physics metadata cleanly.
        meta = obj_data.setdefault("metadata", {})
        if mut.mass_kg is not None:
            meta["mass_kg"] = float(mut.mass_kg)
        if mut.friction_mu is not None:
            meta.setdefault("contact", {})["static_friction"] = float(mut.friction_mu)
        if mut.metadata_updates:
            meta.update(mut.metadata_updates)

    combined_dir = dst_root / "combined_house"
    combined_dir.mkdir(parents=True, exist_ok=True)
    out_state_path = combined_dir / "house_state.json"
    out_state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    # Save per-world ground-truth latent state file for direct simulator/agent loading.
    (dst_root / "latent_ground_truth.json").write_text(
        json.dumps(asdict(world_spec), indent=2) + "\n", encoding="utf-8"
    )
    return dst_root
