"""Simulator integration tests for the 5 generated Agentic Bayesian scenarios (15 worlds).

Run inside ``.mujoco_venv``:
    .mujoco_venv/bin/python -m unittest tests/integration/test_bayesian_scenarios_physics.py -v
"""

from __future__ import annotations

import json
import unittest

from pathlib import Path

import mujoco
import numpy as np

SCENARIOS_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "bayesian_scenarios"
EXPECTED_SCENARIOS = [
    "01_dark_breaker_utility",
    "02_high_shelf_pantry",
    "03_workshop_drawer_search",
    "04_mezzanine_stair_friction",
    "05_airlock_counterweight_lab",
]


def _find_body_mass(model: mujoco.MjModel, name_substr: str) -> float:
    total = 0.0
    for bid in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if name_substr in bname:
            total += float(model.body_mass[bid])
    return total


def _find_body_pos(model: mujoco.MjModel, name_substr: str) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for bid in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if name_substr in bname and bname.endswith("base_link"):
            return data.xpos[bid].copy()
    raise AssertionError(f"Body containing '{name_substr}' not found")


def _find_geom_friction(model: mujoco.MjModel, name_substr: str) -> float:
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name_substr in gname and model.geom_contype[gid] > 0:
            return float(model.geom_friction[gid, 0])
    raise AssertionError(f"Collision geom containing '{name_substr}' not found")


def _find_joint(model: mujoco.MjModel, name_substr: str) -> int:
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if name_substr in jname and model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            return jid
    raise AssertionError(f"Articulated joint containing '{name_substr}' not found")


class TestBayesianScenariosPhysics(unittest.TestCase):
    def setUp(self) -> None:
        if not (SCENARIOS_ROOT / "benchmark_index.json").exists():
            self.skipTest(
                f"Generated Bayesian scenarios not found at {SCENARIOS_ROOT}. "
                "Run scripts/generate_bayesian_scenarios.py first."
            )

    def test_benchmark_index_and_all_15_worlds_verified(self) -> None:
        index = json.loads((SCENARIOS_ROOT / "benchmark_index.json").read_text(encoding="utf-8"))
        self.assertTrue(index["all_passed"])
        self.assertEqual(index["total_scenarios"], 5)
        self.assertEqual(index["total_worlds"], 15)

        for sid in EXPECTED_SCENARIOS:
            sdir = SCENARIOS_ROOT / sid
            self.assertTrue((sdir / "bayesian_task.json").exists())
            task = json.loads((sdir / "bayesian_task.json").read_text(encoding="utf-8"))
            self.assertEqual(len(task["worlds"]), 3)

            renders = sorted((sdir / "world_0" / "photoreal" / "renders").glob("*.png"))
            self.assertGreaterEqual(len(renders), 2, f"{sid}/world_0 missing photoreal renders")

            for w_idx in range(3):
                wdir = sdir / f"world_{w_idx}"
                phys = json.loads((wdir / "mujoco" / "physics_report.json").read_text())
                usd = json.loads((wdir / "mujoco" / "usd" / "usd_validation_report.json").read_text())
                g1 = json.loads((wdir / "mujoco" / "g1_standing_report.json").read_text())
                manifest = json.loads((wdir / "planning_manifest.json").read_text())

                self.assertTrue(phys["passed"], f"{sid}/world_{w_idx} physics failed: {phys.get('errors')}")
                self.assertTrue(usd["passed"], f"{sid}/world_{w_idx} USD failed: {usd.get('errors')}")
                self.assertTrue(g1["passed"], f"{sid}/world_{w_idx} G1 standing failed: {g1}")
                self.assertTrue(manifest["verified"], f"{sid}/world_{w_idx} manifest not verified")

    def test_scenario_01_latent_door_latch_and_crate_mass(self) -> None:
        models = [
            mujoco.MjModel.from_xml_path(
                str(SCENARIOS_ROOT / "01_dark_breaker_utility" / f"world_{i}" / "mujoco" / "scene.xml")
            )
            for i in range(3)
        ]
        crate_masses = [_find_body_mass(m, "tool_crate_corridor") for m in models]
        self.assertTrue(np.allclose(crate_masses, [4.2, 14.0, 1.5], atol=0.1))

        door_dampings = [
            float(m.dof_damping[m.jnt_dofadr[_find_joint(m, "alcove_access_door")]])
            for m in models
        ]
        self.assertGreaterEqual(door_dampings[1], 20.0)
        self.assertLess(door_dampings[0], 2.0)

    def test_scenario_02_latent_stool_crates_and_ladder(self) -> None:
        models = [
            mujoco.MjModel.from_xml_path(
                str(SCENARIOS_ROOT / "02_high_shelf_pantry" / f"world_{i}" / "mujoco" / "scene.xml")
            )
            for i in range(3)
        ]
        stool_masses = [_find_body_mass(m, "wooden_step_stool") for m in models]
        self.assertTrue(np.allclose(stool_masses, [4.5, 45.0, 4.5], atol=0.2))

        crate_a_masses = [_find_body_mass(m, "sealed_crate_a") for m in models]
        self.assertTrue(np.allclose(crate_a_masses, [0.6, 18.0, 36.0], atol=0.2))

        ladder_dampings = [
            float(m.dof_damping[m.jnt_dofadr[_find_joint(m, "folding_step_ladder")]])
            for m in models
        ]
        self.assertGreaterEqual(ladder_dampings[0], 20.0)
        self.assertLess(ladder_dampings[1], 1.0)

    def test_scenario_03_latent_hidden_target_locations(self) -> None:
        models = [
            mujoco.MjModel.from_xml_path(
                str(SCENARIOS_ROOT / "03_workshop_drawer_search" / f"world_{i}" / "mujoco" / "scene.xml")
            )
            for i in range(3)
        ]
        positions = [_find_body_pos(m, "target_calibration_module") for m in models]
        self.assertGreater(float(np.linalg.norm(positions[0] - positions[1])), 0.8)
        self.assertGreater(float(np.linalg.norm(positions[1] - positions[2])), 0.8)
        self.assertGreater(float(np.linalg.norm(positions[0] - positions[2])), 0.8)

    def test_scenario_04_latent_floor_mat_frictions_and_cartons(self) -> None:
        models = [
            mujoco.MjModel.from_xml_path(
                str(SCENARIOS_ROOT / "04_mezzanine_stair_friction" / f"world_{i}" / "mujoco" / "scene.xml")
            )
            for i in range(3)
        ]
        stair_mu = [_find_geom_friction(m, "stair_approach_mat") for m in models]
        ramp_mu = [_find_geom_friction(m, "ramp_approach_mat") for m in models]
        self.assertTrue(np.allclose(stair_mu, [0.92, 0.12, 0.88], atol=0.02))
        self.assertTrue(np.allclose(ramp_mu, [0.12, 0.92, 0.88], atol=0.02))

        carton_a_m = [_find_body_mass(m, "cargo_carton_a") for m in models]
        self.assertTrue(np.allclose(carton_a_m, [1.5, 14.0, 12.0], atol=0.2))

    def test_scenario_05_latent_door_dof_switch_and_counterweight_com(self) -> None:
        models = [
            mujoco.MjModel.from_xml_path(
                str(SCENARIOS_ROOT / "05_airlock_counterweight_lab" / f"world_{i}" / "mujoco" / "scene.xml")
            )
            for i in range(3)
        ]
        jids = [_find_joint(m, "airlock_door") for m in models]
        jtypes = [int(m.jnt_type[j]) for m, j in zip(models, jids)]
        self.assertEqual(
            jtypes,
            [
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
                int(mujoco.mjtJoint.mjJNT_HINGE),
            ],
        )
        self.assertGreater(float(models[0].jnt_range[jids[0], 1]), 1.0)
        self.assertLess(float(models[2].jnt_range[jids[2], 0]), -1.0)

        box0_masses = [_find_body_mass(m, "lab_box_0") for m in models]
        self.assertTrue(np.allclose(box0_masses, [0.8, 6.5, 2.5], atol=0.1))


if __name__ == "__main__":
    unittest.main()
