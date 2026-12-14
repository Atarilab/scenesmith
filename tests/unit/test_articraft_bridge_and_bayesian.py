"""Unit tests for the Articraft generative bridge, latent SDF mutator, and Bayesian task schema."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import MultibodyPlant

from scenesmith.agent_utils.articraft_bridge import (
    ArticraftConfig,
    _mounted_stage,
    compile_articraft_script,
    generate_articraft_asset,
    mutate_sdf_latent_parameters,
    resolve_articraft_dir,
    write_box_pointcloud,
)
from scenesmith.robot_planning.bayesian_assets import (
    build_compound_box_sdf,
    build_sloped_ramp_sdf,
    find_sdf_interior_pocket,
)
from scenesmith.robot_planning.bayesian_task import (
    BayesianScenarioTask,
    EpistemicActionSpec,
    LatentVariableSpec,
    LatentWorldSpec,
    ObjectMutationSpec,
    materialize_latent_world,
)


class TestArticraftBridgeAndBayesian(unittest.TestCase):
    def test_only_a_fixed_world_anchor_is_transferred_to_the_mount(self):
        from pxr import Usd, UsdPhysics

        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "assembly.usda"
            target = Path(td) / "mounted.usdc"
            stage = Usd.Stage.CreateNew(str(source))
            stage.DefinePrim("/base", "Xform")
            stage.DefinePrim("/link", "Xform")
            anchor = UsdPhysics.FixedJoint.Define(stage, "/anchor")
            anchor.CreateBody1Rel().SetTargets(["/base"])
            pivot = UsdPhysics.RevoluteJoint.Define(stage, "/pivot")
            pivot.CreateBody0Rel().SetTargets(["/base"])
            pivot.CreateBody1Rel().SetTargets(["/link"])
            stage.GetRootLayer().Save()
            self.assertEqual(_mounted_stage(source, target), "base")
            mounted = Usd.Stage.Open(str(target))
            self.assertFalse(mounted.GetPrimAtPath("/anchor"))
            self.assertTrue(mounted.GetPrimAtPath("/pivot").IsA(UsdPhysics.RevoluteJoint))
            self.assertTrue(stage.GetPrimAtPath("/anchor").IsActive())
            pivot.GetBody0Rel().ClearTargets(True)
            stage.GetRootLayer().Save()
            with self.assertRaisesRegex(ValueError, "Unsupported world joint"):
                _mounted_stage(source, target)

    def test_articraft_inline_mesh_import_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = ArticraftConfig(articraft_dir=root, cache_dir=root / "cache")
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()

            def replay(cmd, **kwargs):
                self.assertNotIn("--mjcf", cmd)
                self.assertNotIn("--provider", cmd)
                self.assertNotIn("--model", cmd)
                self.assertIn("0.75", cmd[-1])
                run = Path(cmd[cmd.index("--output-dir") + 1]) / "sample"
                output = run / "result/mjcf"
                output.mkdir(parents=True)
                (output / "model.xml").write_text(
                    '<mujoco><asset><mesh name="part" '
                    'vertex="0 0 0  1 0 0  0 1 0  0 0 1" '
                    'face="0 2 1  0 1 3  1 2 3  0 3 2"/></asset>'
                    '<worldbody><body name="base"><geom mesh="part"/>'
                    '<body name="stage" pos="0 0 1"><geom mesh="part"/>'
                    '<joint name="lift" type="slide" axis="0 0 1" range="0 0.3"/>'
                    '</body></body></worldbody></mujoco>'
                )
                return subprocess.CompletedProcess(cmd, 0, f"run: {run}", "")

            with patch("scenesmith.agent_utils.articraft_bridge.subprocess") as cli:
                cli.run.side_effect = replay
                for cached in (False, True):
                    asset = generate_articraft_asset(
                        "lifting stage", "stage", (1, 0.75, 2), config=cfg
                    )
                    self.assertEqual(asset.from_cache, cached)
                    self.assertEqual(asset.joints[0]["type"], "prismatic")
                    self.assertEqual(asset.joints[0]["range"], [0.0, 0.3])
                    self.assertTrue(asset.combined_gltf_path.is_file())
                    physics = json.loads((asset.sdf_dir / "physics_metadata.json").read_text())
                    self.assertEqual(physics["collision_method"], "coacd")
                    self.assertEqual(physics["num_collision_pieces"], 2)
                cli.run.assert_called_once()

    def test_write_box_pointcloud_z_up_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_npy = Path(td) / "box_pc.npy"
            written = write_box_pointcloud((0.60, 0.40, 0.80), out_npy, samples_per_edge=10)
            self.assertEqual(written, out_npy)
            pts = np.load(out_npy)
            self.assertEqual(pts.ndim, 2)
            self.assertEqual(pts.shape[1], 3)
            self.assertGreater(pts.shape[0], 200)
            self.assertAlmostEqual(float(pts[:, 2].min()), 0.0, delta=1e-2)
            self.assertAlmostEqual(float(pts[:, 2].max()), 0.80, delta=1e-2)
            self.assertAlmostEqual(float(pts[:, 0].max() - pts[:, 0].min()), 0.60, delta=2e-2)
            self.assertAlmostEqual(float(pts[:, 1].max() - pts[:, 1].min()), 0.40, delta=2e-2)

    def test_bayesian_task_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            valid_task = BayesianScenarioTask(
                scenario_id="test_scenario",
                title="Test Scenario",
                task_description="Test",
                goal_condition={"type": "retrieve"},
                robot_preset="humanoid_g1",
                bayesian_capabilities_showcased=["inference"],
                latent_variables=[
                    LatentVariableSpec(
                        var_id="door_mech",
                        category="kinematic_mechanism",
                        description="Door mechanism",
                        target_ids=["door"],
                        domain=["pull", "slide"],
                        prior={"type": "categorical", "probs": {"pull": 0.5, "slide": 0.5}},
                    )
                ],
                epistemic_actions=[
                    EpistemicActionSpec(
                        action_id="probe",
                        description="Probe handle",
                        target_object_id="door",
                        target_latent_vars=["door_mech"],
                        observation_modalities=["force"],
                    )
                ],
                worlds=[
                    LatentWorldSpec(
                        world_id="world_0",
                        summary="Pull",
                        latent_assignments={"door_mech": "pull"},
                    )
                ],
            )
            self.assertEqual(valid_task.validate(), [])
            saved = valid_task.save(tmp_path / "bayesian_task.json")
            self.assertTrue(saved.exists())
            data = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(data["scenario_id"], "test_scenario")

            bad_task = BayesianScenarioTask(
                scenario_id="bad",
                title="Bad",
                task_description="Bad",
                goal_condition={},
                robot_preset="humanoid_g1",
                bayesian_capabilities_showcased=[],
                latent_variables=[
                    LatentVariableSpec(
                        var_id="v1",
                        category="physics_param",
                        description="bad sum",
                        target_ids=["o1"],
                        domain=["a", "b"],
                        prior={"type": "categorical", "probs": {"a": 0.7, "b": 0.7}},
                    )
                ],
                epistemic_actions=[
                    EpistemicActionSpec("ea", "desc", "o1", ["nonexistent_var"], ["force"])
                ],
                worlds=[LatentWorldSpec("world_0", "missing", latent_assignments={})],
            )
            self.assertEqual(len(bad_task.validate()), 3)
            with self.assertRaises(ValueError):
                bad_task.save(tmp_path / "bad.json")

    def test_build_compound_box_and_sloped_ramp_sdf_parse_in_drake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            box_res = build_compound_box_sdf(
                "test_crate",
                tmp_path / "crate",
                [([0.0, 0.0, 0.14], [0.40, 0.30, 0.28], [0.5, 0.4, 0.3, 1.0], 0.6, 0.1)],
                mass_kg=5.0,
                material="wood",
            )
            ramp_res = build_sloped_ramp_sdf(
                "test_ramp",
                tmp_path / "ramp",
                width_x=0.90,
                run_y=2.20,
                rise_z=0.56,
            )
            for res in (box_res, ramp_res):
                plant = MultibodyPlant(0.0)
                Parser(plant).AddModels(str(res["sdf_path"]))
                plant.Finalize()
                self.assertGreaterEqual(plant.num_bodies(), 2)

    def test_articraft_compile_mutate_and_materialize_world(self) -> None:
        articraft_dir = resolve_articraft_dir()
        example_script = articraft_dir / "examples" / "hinged_box" / "main.py"
        if not example_script.exists():
            self.skipTest(f"Articraft example not found at {example_script}")

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            sdf_res = compile_articraft_script(
                script_path=example_script,
                asset_name="hinged_box_unit",
                output_dir=tmp_path / "canonical_box",
                config=ArticraftConfig(),
                material_hint="wood",
            )
            self.assertTrue(sdf_res.sdf_path.exists())
            self.assertGreaterEqual(len(sdf_res.links), 2)
            self.assertGreaterEqual(len(sdf_res.joints), 1)
            self.assertLess(abs(sdf_res.bbox_min[2]), 1e-3)

            for col_obj in sdf_res.sdf_dir.glob("*_col_*.obj"):
                mesh = trimesh.load(str(col_obj), force="mesh")
                self.assertLessEqual(len(mesh.vertices), 64)

            plant = MultibodyPlant(0.0)
            Parser(plant).AddModels(str(sdf_res.sdf_path))
            plant.Finalize()
            self.assertEqual(plant.num_bodies(), len(sdf_res.links) + 1)

            # Verify interior cavity finder locates a clean pocket inside a hollow container SDF.
            hollow_parts = [
                ([0.0, 0.0, 0.01], [0.40, 0.30, 0.02], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),  # bottom
                ([0.0, 0.0, 0.29], [0.40, 0.30, 0.02], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),  # top lid
                ([-0.19, 0.0, 0.15], [0.02, 0.30, 0.26], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),
                ([0.19, 0.0, 0.15], [0.02, 0.30, 0.26], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),
                ([0.0, -0.14, 0.15], [0.36, 0.02, 0.26], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),
                ([0.0, 0.14, 0.15], [0.36, 0.02, 0.26], [0.4, 0.4, 0.4, 1.0], 0.5, 0.1),
            ]
            hollow = build_compound_box_sdf(
                "hollow_bin", tmp_path / "hollow_bin", hollow_parts, mass_kg=4.0, material="hdpe_plastic"
            )
            pocket = find_sdf_interior_pocket(
                hollow["sdf_path"], item_extents_xyz=(0.06, 0.06, 0.05), target_z_fraction=0.3
            )
            self.assertIsNotNone(pocket)
            self.assertGreater(pocket[2], 0.015)
            self.assertLess(pocket[2], 0.10)

            jname = sdf_res.joints[0]["name"]
            mut_sdf = mutate_sdf_latent_parameters(
                source_sdf_path=sdf_res.sdf_path,
                dest_sdf_dir=tmp_path / "mutated_box",
                mass_kg=12.0,
                com_offset_xyz=(0.02, 0.0, 0.0),
                friction_mu=0.14,
                joint_overrides={
                    jname: {
                        "type": "prismatic",
                        "axis": [1.0, 0.0, 0.0],
                        "expressed_in": "__model__",
                        "lower": 0.0,
                        "upper": 0.20,
                        "damping": 4.5,
                        "friction": 1.2,
                    }
                },
            )
            self.assertTrue(mut_sdf.exists())
            root = ET.fromstring(mut_sdf.read_text(encoding="utf-8"))
            j_el = root.find(f".//joint[@name='{jname}']")
            self.assertIsNotNone(j_el)
            self.assertEqual(j_el.get("type"), "prismatic")
            mu_el = root.find(".//collision/surface/friction/ode/mu")
            self.assertIsNotNone(mu_el)
            self.assertAlmostEqual(float(mu_el.text), 0.14, delta=1e-3)

            plant2 = MultibodyPlant(0.0)
            Parser(plant2).AddModels(str(mut_sdf))
            plant2.Finalize()
            self.assertEqual(plant2.num_bodies(), len(sdf_res.links) + 1)

            base_dir = tmp_path / "base_scene"
            (base_dir / "combined_house").mkdir(parents=True)
            state = {
                "layout": {},
                "rooms": {
                    "r1": {
                        "room_id": "r1",
                        "objects": {
                            "box_1": {
                                "object_id": "box_1",
                                "sdf_path": str(sdf_res.sdf_path),
                                "transform": {
                                    "translation": [0, 0, 0],
                                    "rotation_wxyz": [1, 0, 0, 0],
                                },
                                "metadata": {},
                            }
                        },
                    }
                },
            }
            (base_dir / "combined_house" / "house_state.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            w_dir = materialize_latent_world(
                base_scene_dir=base_dir,
                world_dir=tmp_path / "world_0",
                world_spec=LatentWorldSpec(
                    world_id="world_0",
                    summary="Mutated box",
                    latent_assignments={"mass": 9.5},
                    object_mutations=[
                        ObjectMutationSpec(
                            object_id="box_1", room_id="r1", mass_kg=9.5, friction_mu=0.18
                        )
                    ],
                ),
            )
            self.assertTrue((w_dir / "latent_ground_truth.json").exists())
            w_state = json.loads((w_dir / "combined_house" / "house_state.json").read_text())
            new_sdf_path = Path(w_state["rooms"]["r1"]["objects"]["box_1"]["sdf_path"])
            self.assertTrue(new_sdf_path.exists())
            self.assertIn("latent_assets", str(new_sdf_path))


if __name__ == "__main__":
    unittest.main()
