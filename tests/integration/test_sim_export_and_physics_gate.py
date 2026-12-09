"""Integration tests for live MuJoCo physics gate, pose sync, Isaac Lab USD, and randomizer.

Run inside ``.mujoco_venv``:
    SCENESMITH_RUN_USD_EXPORT_TESTS=1 .mujoco_venv/bin/python -m unittest \
        tests/integration/test_sim_export_and_physics_gate.py -v
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from pathlib import Path

import numpy as np
import trimesh

from PIL import Image

RUN_TESTS = os.environ.get("SCENESMITH_RUN_USD_EXPORT_TESTS") == "1"

if RUN_TESTS:
    from pxr import Usd, UsdPhysics

    from scenesmith.sim_export.cli import run_export_pipeline
    from scenesmith.sim_export.config import MuJoCoValidationConfig
    from scenesmith.sim_export.scene_randomizer import (
        RandomizationConfig,
        randomize_scene_variants,
    )


def _write_box_asset(
    asset_dir: Path,
    name: str,
    extents_xyz: tuple[float, float, float],
    mass_kg: float,
    material: str,
    with_pbr_textures: bool = False,
) -> tuple[Path, Path]:
    """Create a canonical Z-up SDF + OBJ visual & convex collision mesh."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    sx, sy, sz = extents_xyz
    mesh = trimesh.creation.box(extents=[sx, sy, sz])
    mesh.apply_translation([0.0, 0.0, sz / 2.0])

    # Export OBJ with basic UV/texture so mujoco-usd-converter creates a PreviewSurface material.
    visual_obj = asset_dir / f"{name}.obj"
    coll_obj = asset_dir / f"{name}_collision_0.obj"
    mesh.export(coll_obj)

    if with_pbr_textures:
        # Write albedo + Normal + Roughness companion PNGs to exercise USD PBR upgrader.
        albedo = Image.new("RGB", (32, 32), (180, 140, 110))
        normal = Image.new("RGB", (32, 32), (128, 128, 255))
        rough = Image.new("L", (32, 32), 140)
        albedo_path = asset_dir / f"{name}_Color.png"
        normal_path = asset_dir / f"{name}_NormalGL.png"
        rough_path = asset_dir / f"{name}_Roughness.png"
        albedo.save(albedo_path)
        normal.save(normal_path)
        rough.save(rough_path)

        # Assign simple planar UVs so OBJ has vt entries and material reference.
        uv = np.column_stack([mesh.vertices[:, 0] + 0.5, mesh.vertices[:, 1] + 0.5])
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=uv,
            material=trimesh.visual.material.SimpleMaterial(image=albedo),
        )
        mesh.export(visual_obj)
    else:
        mesh.export(visual_obj)

    ixx = mass_kg * (sy * sy + sz * sz) / 12.0
    iyy = mass_kg * (sx * sx + sz * sz) / 12.0
    izz = mass_kg * (sx * sx + sy * sy) / 12.0

    sdf_path = asset_dir / f"{name}.sdf"
    sdf_path.write_text(
        f"""<?xml version="1.0"?>
<sdf version="1.7">
  <model name="{name}">
    <link name="base_link">
      <inertial>
        <pose>0 0 {sz / 2.0:.6f} 0 0 0</pose>
        <mass>{mass_kg:.6f}</mass>
        <inertia>
          <ixx>{ixx:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{iyy:.6f}</iyy><iyz>0</iyz><izz>{izz:.6f}</izz>
        </inertia>
      </inertial>
      <visual name="visual">
        <geometry><mesh><uri>{visual_obj.name}</uri></mesh></geometry>
      </visual>
      <collision name="collision_0">
        <geometry><mesh><uri>{coll_obj.name}</uri></mesh></geometry>
        <surface>
          <friction>
            <ode><mu>0.65</mu><mu2>0.55</mu2></ode>
            <torsional><coefficient>0.03</coefficient></torsional>
          </friction>
          <bounce><restitution_coefficient>0.05</restitution_coefficient></bounce>
        </surface>
      </collision>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )

    (asset_dir / "physics_metadata.json").write_text(
        json.dumps(
            {
                "material": material,
                "mass_kg": mass_kg,
                "contact": {
                    "static_friction": 0.65,
                    "dynamic_friction": 0.55,
                    "restitution": 0.05,
                    "torsional_friction": 0.03,
                    "rolling_friction": 0.005,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return sdf_path, visual_obj


def _write_articulated_cabinet_asset(asset_dir: Path) -> tuple[Path, Path]:
    """Create a 2-link articulated cabinet with a freely swinging revolute door."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    body_mesh = trimesh.creation.box(extents=[0.6, 0.5, 0.8])
    body_mesh.apply_translation([0.0, 0.0, 0.4])
    body_obj = asset_dir / "cabinet_body.obj"
    body_mesh.export(body_obj)

    # Door hinged at front-left edge (+0.31 in X to clear body, hinge at y=-0.25).
    door_mesh = trimesh.creation.box(extents=[0.04, 0.46, 0.72])
    door_mesh.apply_translation([0.0, 0.23, 0.0])
    door_obj = asset_dir / "cabinet_door.obj"
    door_mesh.export(door_obj)

    sdf_path = asset_dir / "cabinet.sdf"
    sdf_path.write_text(
        """<?xml version="1.0"?>
<sdf version="1.7">
  <model name="cabinet">
    <link name="base_link">
      <inertial>
        <pose>0 0 0.4 0 0 0</pose>
        <mass>20.0</mass>
        <inertia>
          <ixx>1.48</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>1.67</iyy><iyz>0</iyz><izz>1.02</izz>
        </inertia>
      </inertial>
      <visual name="body_vis"><geometry><mesh><uri>cabinet_body.obj</uri></mesh></geometry></visual>
      <collision name="body_col"><geometry><mesh><uri>cabinet_body.obj</uri></mesh></geometry></collision>
    </link>
    <link name="door_link">
      <pose>0.33 -0.23 0.4 0 0 0</pose>
      <inertial>
        <pose>0 0.23 0 0 0 0</pose>
        <mass>2.5</mass>
        <inertia>
          <ixx>0.15</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.11</iyy><iyz>0</iyz><izz>0.05</izz>
        </inertia>
      </inertial>
      <visual name="door_vis"><geometry><mesh><uri>cabinet_door.obj</uri></mesh></geometry></visual>
      <collision name="door_col"><geometry><mesh><uri>cabinet_door.obj</uri></mesh></geometry></collision>
    </link>
    <joint name="door_hinge" type="revolute">
      <parent>base_link</parent>
      <child>door_link</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>0.0</lower><upper>1.4</upper><effort>15.0</effort></limit>
        <dynamics><damping>0.4</damping></dynamics>
      </axis>
    </joint>
  </model>
</sdf>
""",
        encoding="utf-8",
    )
    return sdf_path, body_obj


@unittest.skipUnless(
    RUN_TESTS,
    "Set SCENESMITH_RUN_USD_EXPORT_TESTS=1 in .mujoco_venv to run simulator tests",
)
class TestSimExportAndPhysicsGate(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _build_scene_fixture(self, scene_dir: Path) -> None:
        (scene_dir / "combined_house").mkdir(parents=True, exist_ok=True)
        geom_dir = scene_dir / "room_geometry"
        geom_dir.mkdir(parents=True, exist_ok=True)

        # Floor room geometry SDF (box top at z=0).
        room_sdf = geom_dir / "room_geometry_main.sdf"
        room_sdf.write_text(
            """<?xml version="1.0"?>
<sdf version="1.7">
  <model name="room_geometry_main">
    <static>true</static>
    <link name="room_geometry_body_link">
      <collision name="floor_collision">
        <pose>0 0 -0.05 0 0 0</pose>
        <geometry><box><size>6.0 6.0 0.1</size></box></geometry>
        <surface><friction><ode><mu>0.75</mu><mu2>0.70</mu2></ode></friction></surface>
      </collision>
    </link>
  </model>
</sdf>
""",
            encoding="utf-8",
        )

        table_sdf, table_obj = _write_box_asset(
            scene_dir / "generated_assets" / "furniture" / "sdf" / "table_0",
            name="table",
            extents_xyz=(1.4, 0.8, 0.75),
            mass_kg=25.0,
            material="wood",
        )
        mug_sdf, mug_obj = _write_box_asset(
            scene_dir / "generated_assets" / "manipuland" / "sdf" / "mug_stable_0",
            name="mug_stable",
            extents_xyz=(0.12, 0.12, 0.14),
            mass_kg=0.45,
            material="ceramic",
            with_pbr_textures=True,
        )
        unstable_sdf, unstable_obj = _write_box_asset(
            scene_dir / "generated_assets" / "manipuland" / "sdf" / "box_unstable_0",
            name="box_unstable",
            extents_xyz=(0.14, 0.14, 0.14),
            mass_kg=0.5,
            material="cardboard",
        )
        cabinet_sdf, cabinet_obj = _write_articulated_cabinet_asset(
            scene_dir / "generated_assets" / "furniture" / "sdf" / "cabinet_0"
        )

        def _obj_dict(
            oid: str,
            otype: str,
            name: str,
            desc: str,
            trans: list[float],
            bmin: list[float],
            bmax: list[float],
            geom: Path | None = None,
            sdf: Path | None = None,
            support_surfaces: list[dict] | None = None,
            placement_info: dict | None = None,
            metadata: dict | None = None,
            immutable: bool = False,
        ) -> dict:
            return {
                "object_id": oid,
                "object_type": otype,
                "name": name,
                "description": desc,
                "transform": {"translation": trans, "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]},
                "geometry_path": str(geom) if geom is not None else None,
                "sdf_path": str(sdf) if sdf is not None else None,
                "image_path": None,
                "support_surfaces": support_surfaces or [],
                "placement_info": placement_info,
                "metadata": metadata or {},
                "bbox_min": bmin,
                "bbox_max": bmax,
                "immutable": immutable,
                "scale_factor": 1.0,
            }

        state = {
            "layout": {
                "wall_height": 3.0,
                "house_prompt": "Test lab with table, ceramic mug, and articulated cabinet.",
                "rooms": [
                    {
                        "id": "main",
                        "type": "lab",
                        "position": [0.0, 0.0],
                        "width": 6.0,
                        "length": 6.0,
                        "prompt": "Test lab",
                        "connections": {},
                        "exterior_walls": [],
                    }
                ],
                "placed_rooms": [
                    {
                        "room_id": "main",
                        "position": [0.0, 0.0],
                        "width": 6.0,
                        "depth": 6.0,
                        "walls": [],
                    }
                ],
                "doors": [],
                "windows": [],
                "room_materials": {},
                "exterior_material": None,
                "placement_valid": True,
                "connectivity_valid": True,
                "boundary_labels": {},
            },
            "rooms": {
                "main": {
                    "room_id": "main",
                    "text_description": "Test lab with table, ceramic mug, and articulated cabinet.",
                    "action_log_path": None,
                    "room_geometry": {
                        "sdf_path": str(room_sdf),
                        "width": 6.0,
                        "length": 6.0,
                        "wall_height": 3.0,
                        "wall_thickness": 0.05,
                        "walls": [],
                        "openings": [],
                        "floor": _obj_dict(
                            oid="floor_main",
                            otype="floor",
                            name="Floor",
                            desc="Concrete floor",
                            trans=[0.0, 0.0, 0.0],
                            bmin=[-3.0, -3.0, -0.1],
                            bmax=[3.0, 3.0, 0.0],
                            immutable=True,
                        ),
                        "wall_normals": {},
                    },
                    "objects": {
                        "table_0": _obj_dict(
                            oid="table_0",
                            otype="furniture",
                            name="wood_table",
                            desc="Solid wood workbench table",
                            trans=[0.0, 0.0, 0.0],
                            bmin=[-0.7, -0.4, 0.0],
                            bmax=[0.7, 0.4, 0.75],
                            geom=table_obj,
                            sdf=table_sdf,
                            metadata={"material": "wood", "mass_kg": 25.0},
                            support_surfaces=[
                                {
                                    "surface_id": "S_top",
                                    "transform": {
                                        "translation": [0.0, 0.0, 0.75],
                                        "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                                    },
                                    "bounding_box_min": [-0.68, -0.38, 0.0],
                                    "bounding_box_max": [0.68, 0.38, 0.5],
                                    "link_name": None,
                                    "mesh": None,
                                }
                            ],
                        ),
                        "cabinet_0": _obj_dict(
                            oid="cabinet_0",
                            otype="furniture",
                            name="storage_cabinet",
                            desc="Articulated storage cabinet with hinged door",
                            trans=[-1.8, 0.0, 0.0],
                            bmin=[-0.3, -0.25, 0.0],
                            bmax=[0.35, 0.25, 0.8],
                            geom=cabinet_obj,
                            sdf=cabinet_sdf,
                            metadata={"material": "wood", "is_articulated": True},
                        ),
                        "mug_stable_0": _obj_dict(
                            oid="mug_stable_0",
                            otype="manipuland",
                            name="ceramic_mug",
                            desc="Stable ceramic mug resting on table",
                            trans=[0.0, 0.0, 0.752],
                            bmin=[-0.06, -0.06, 0.0],
                            bmax=[0.06, 0.06, 0.14],
                            geom=mug_obj,
                            sdf=mug_sdf,
                            placement_info={
                                "parent_surface_id": "S_top",
                                "position_2d": [0.0, 0.0],
                                "rotation_2d": 0.0,
                                "placement_method": "surface_placement",
                            },
                            metadata={"material": "ceramic", "mass_kg": 0.45},
                        ),
                        "box_unstable_0": _obj_dict(
                            oid="box_unstable_0",
                            otype="manipuland",
                            name="falling_box",
                            desc="Intentionally unstable box placed off table edge",
                            trans=[1.05, 0.0, 0.78],
                            bmin=[-0.07, -0.07, 0.0],
                            bmax=[0.07, 0.07, 0.14],
                            geom=unstable_obj,
                            sdf=unstable_sdf,
                            metadata={"material": "cardboard", "mass_kg": 0.5},
                        ),
                    },
                }
            },
        }
        (scene_dir / "combined_house" / "house_state.json").write_text(
            json.dumps(state, indent=2), encoding="utf-8"
        )

    def test_end_to_end_physics_gate_pose_sync_isaac_usd_and_randomizer(self) -> None:
        scene_dir = self.root / "scene_000"
        self._build_scene_fixture(scene_dir)

        val_cfg = MuJoCoValidationConfig(
            enabled=True,
            settle_duration_s=1.8,
            perturbation_test=True,
            remove_unstable_manipulands=True,
            sweep_articulated_joints=True,
        )
        report = run_export_pipeline(
            scene_dir=scene_dir,
            weld_furniture=True,
            settle_in_mujoco=True,
            sync_settled_poses=True,
            export_usd=True,
            apply_isaac_sim_fix=True,
            upgrade_usd_pbr_materials=True,
            validate_usd=True,
            validation_cfg=val_cfg,
        )

        self.assertTrue(report.mujoco_passed, f"MuJoCo failed: {report.errors}")
        self.assertTrue(report.usd_passed, f"USD validation failed: {report.errors}")
        self.assertTrue(report.passed, f"Overall pipeline failed: {report.errors}")

        # 1. Verify unstable manipuland was detected and pruned from MJCF + settled state.
        self.assertIn("box_unstable_0", report.removed_object_ids)
        settled_state = json.loads(
            (scene_dir / "combined_house" / "house_state_settled.json").read_text(
                encoding="utf-8"
            )
        )
        main_objs = settled_state["rooms"]["main"]["objects"]
        self.assertNotIn("box_unstable_0", main_objs)
        self.assertIn("mug_stable_0", main_objs)

        # 2. Verify mug settled cleanly on table top (z ~ 0.75) and matches baked MJCF pose.
        mug_z = main_objs["mug_stable_0"]["transform"]["translation"][2]
        self.assertAlmostEqual(mug_z, 0.75, delta=0.015)

        mjcf_root = ET.parse(report.mujoco_xml_path).getroot()
        world_bodies = {b.get("name"): b for b in mjcf_root.findall("./worldbody/body")}
        self.assertFalse(any("box_unstable" in n for n in world_bodies))

        # 3. Verify articulated joint sweep passed in physics report.
        phys_report = json.loads(Path(report.physics_report_path).read_text(encoding="utf-8"))
        sweeps = phys_report.get("articulated_joint_sweep", [])
        self.assertGreaterEqual(len(sweeps), 1)
        self.assertGreaterEqual(sweeps[0]["travel_fraction"], 0.35)

        # 4. Verify Isaac Lab USD stage has single PhysicsScene, PhysX schemas, and materials.
        usd_report = json.loads(Path(report.usd_report_path).read_text(encoding="utf-8"))
        self.assertTrue(usd_report["passed"], f"USD report errors: {usd_report}")
        self.assertEqual(usd_report["physics_scene_count"], 1)
        self.assertEqual(usd_report["nested_rigid_bodies"], 0)
        self.assertEqual(usd_report["invalid_joint_targets"], 0)
        self.assertEqual(usd_report["ancestor_descendant_joints"], 0)
        self.assertGreaterEqual(usd_report["colliders_with_physics_material"], 1)

        stage = Usd.Stage.Open(report.usd_scene_path)
        self.assertIsNotNone(stage)
        phys_scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        self.assertEqual(len(phys_scenes), 1)
        api_schemas_op = phys_scenes[0].GetMetadata("apiSchemas")
        schema_tokens = set(api_schemas_op.prependedItems) | set(api_schemas_op.explicitItems)
        self.assertIn("PhysxSceneAPI", schema_tokens)
        self.assertEqual(phys_scenes[0].GetAttribute("physxScene:solverType").Get(), "TGS")
        self.assertTrue(phys_scenes[0].GetAttribute("physxScene:enableCCD").Get())

        # 5. Verify Isaac Lab manifest & syntactically valid env snippet.
        manifest_path = Path(report.isaac_manifest_path)
        self.assertTrue(manifest_path.exists())
        snippet_path = manifest_path.parent / "isaac_lab_env_snippet.py"
        self.assertTrue(snippet_path.exists())
        ast.parse(snippet_path.read_text(encoding="utf-8"))

        # 6. Verify parametric scene randomizer generates 2 verified variants with distinct poses.
        variants_dir = self.root / "variants"
        rand_cfg = RandomizationConfig(
            num_variants=2,
            seed=123,
            drop_manipuland_prob=0.0,
            swap_room_materials=False,
            run_sim_export=True,
            weld_furniture=True,
            export_usd=True,
            run_photoreal_blender=False,
            generate_manifest=True,
        )
        v_results = randomize_scene_variants(
            base_scene_dir=scene_dir,
            output_root=variants_dir,
            config=rand_cfg,
        )
        self.assertEqual(len(v_results), 2)
        mug_positions = []
        for vr in v_results:
            self.assertTrue(vr.sim_passed, f"Variant {vr.variant_id} sim failed: {vr.errors}")
            self.assertTrue(vr.usd_passed, f"Variant {vr.variant_id} usd failed: {vr.errors}")
            self.assertTrue(
                vr.manifest_verified, f"Variant {vr.variant_id} manifest unverified: {vr.errors}"
            )
            self.assertGreaterEqual(vr.num_manipulands_moved, 1)
            vstate = json.loads(
                (Path(vr.variant_dir) / "combined_house" / "house_state_settled.json").read_text(
                    encoding="utf-8"
                )
            )
            mug_positions.append(vstate["rooms"]["main"]["objects"]["mug_stable_0"]["transform"]["translation"][:2])

        # The two variants must have distinct randomized mug XY coordinates.
        dist = float(np.linalg.norm(np.array(mug_positions[0]) - np.array(mug_positions[1])))
        self.assertGreater(dist, 0.01)


if __name__ == "__main__":
    unittest.main()
