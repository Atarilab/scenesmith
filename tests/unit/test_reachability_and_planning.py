"""Unit tests for centered-room reachability fix and robot planning manifest generation."""

import json
import tempfile
import unittest

from pathlib import Path

import numpy as np

from pydrake.all import RigidTransform

from scenesmith.agent_utils.house import RoomGeometry
from scenesmith.agent_utils.reachability import (
    compute_reachability,
    compute_walkable_polygon,
    sample_valid_robot_spawns,
)
from scenesmith.agent_utils.room import (
    ObjectType,
    RoomScene,
    SceneObject,
    UniqueID,
)
from scenesmith.robot_planning.manifest import generate_planning_manifest


class TestReachabilityAndPlanning(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_centered_room(self, width: float = 6.0, depth: float = 4.0) -> RoomScene:
        floor_obj = SceneObject(
            object_id=UniqueID("floor_main"),
            object_type=ObjectType.FLOOR,
            name="Floor",
            description="Centered room floor",
            transform=RigidTransform(),
            bbox_min=np.array([-width / 2.0, -depth / 2.0, -0.1]),
            bbox_max=np.array([width / 2.0, depth / 2.0, 0.0]),
            immutable=True,
        )
        rg = RoomGeometry(
            sdf_tree=None,
            sdf_path=None,
            floor=floor_obj,
            width=depth,
            length=width,
        )
        return RoomScene(room_geometry=rg, scene_dir=self.root, room_id="main")

    def test_centered_room_blocker_in_negative_quadrant_detected(self) -> None:
        scene = self._make_centered_room(width=6.0, depth=4.0)
        # Place a wide barrier spanning the full Y extent at x = -1.0 (negative X!).
        barrier = SceneObject(
            object_id=UniqueID("barrier_0"),
            object_type=ObjectType.FURNITURE,
            name="barrier",
            description="Divider wall",
            transform=RigidTransform(p=[-1.0, 0.0, 0.0]),
            bbox_min=np.array([-0.2, -1.9, 0.0]),
            bbox_max=np.array([0.2, 1.9, 1.0]),
        )
        scene.add_object(barrier)

        result = compute_reachability(scene, robot_width=0.5)
        self.assertFalse(result.is_fully_reachable)
        self.assertEqual(result.num_disconnected_regions, 2)
        self.assertIn("barrier_0", result.blocking_furniture_ids)

    def test_sample_valid_robot_spawns_avoids_obstacles(self) -> None:
        scene = self._make_centered_room(width=6.0, depth=4.0)
        table = SceneObject(
            object_id=UniqueID("table_0"),
            object_type=ObjectType.FURNITURE,
            name="table",
            description="Center table",
            transform=RigidTransform(p=[0.0, 0.0, 0.0]),
            bbox_min=np.array([-0.6, -0.4, 0.0]),
            bbox_max=np.array([0.6, 0.4, 0.75]),
        )
        scene.add_object(table)

        walkable = compute_walkable_polygon(scene, robot_width=0.55)
        self.assertFalse(walkable.is_empty)

        spawns = sample_valid_robot_spawns(scene, robot_width=0.55, num_spawns=6)
        self.assertGreaterEqual(len(spawns), 4)
        for sp in spawns:
            # Must not land inside the table footprint + half robot width.
            inside_table_zone = abs(sp["x"]) < 0.85 and abs(sp["y"]) < 0.65
            self.assertFalse(inside_table_zone)
            self.assertGreaterEqual(sp["clearance_m"], 0.27)

    def test_generate_planning_manifest_multi_room_with_articulated_object(self) -> None:
        scene_dir = self.root / "scene_000"
        combined_dir = scene_dir / "combined_house"
        combined_dir.mkdir(parents=True, exist_ok=True)
        sdf_dir = scene_dir / "generated_assets" / "furniture" / "sdf" / "cabinet_0"
        sdf_dir.mkdir(parents=True, exist_ok=True)

        cabinet_sdf = sdf_dir / "cabinet.sdf"
        cabinet_sdf.write_text(
            """<?xml version="1.0"?>
<sdf version="1.7">
  <model name="cabinet">
    <link name="base_link">
      <inertial><mass>25.0</mass></inertial>
      <collision name="c0">
        <surface><friction><ode><mu>0.65</mu><mu2>0.55</mu2></ode></friction></surface>
      </collision>
    </link>
    <link name="door_link"><inertial><mass>3.0</mass></inertial></link>
    <joint name="door_hinge" type="revolute">
      <parent>base_link</parent>
      <child>door_link</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>0.0</lower><upper>1.57</upper><effort>10.0</effort></limit>
        <dynamics><damping>0.5</damping></dynamics>
      </axis>
    </joint>
  </model>
</sdf>
""",
            encoding="utf-8",
        )

        # Two rooms side-by-side sharing an interior door at x=4.0, y=2.0.
        state = {
            "layout": {
                "wall_height": 3.0,
                "house_prompt": "Two connected test rooms for mobile manipulation.",
                "placed_rooms": [
                    {"room_id": "room_a", "position": [0.0, 0.0], "width": 4.0, "depth": 4.0},
                    {"room_id": "room_b", "position": [4.0, 0.0], "width": 4.0, "depth": 4.0},
                ],
                "doors": [
                    {
                        "id": "door_ab",
                        "door_type": "interior",
                        "room_a": "room_a",
                        "room_b": "room_b",
                        "width": 1.1,
                        "height": 2.1,
                    }
                ],
            },
            "rooms": {
                "room_a": {
                    "room_geometry": {
                        "width": 4.0,
                        "length": 4.0,
                        "wall_thickness": 0.05,
                        "floor": {
                            "transform": {"translation": [0, 0, 0], "rotation_wxyz": [1, 0, 0, 0]},
                            "bbox_min": [-2.0, -2.0, -0.1],
                            "bbox_max": [2.0, 2.0, 0.0],
                        },
                        "openings": [
                            {
                                "opening_id": "door_ab",
                                "opening_type": "door",
                                "center_world": [2.0, 0.0, 1.05],
                                "width": 1.1,
                                "height": 2.1,
                                "wall_start": [2.0, -2.0],
                                "wall_end": [2.0, 2.0],
                            }
                        ],
                    },
                    "objects": {
                        "cabinet_0": {
                            "object_id": "cabinet_0",
                            "object_type": "furniture",
                            "name": "cabinet",
                            "description": "Wooden storage cabinet",
                            "transform": {
                                "translation": [-1.2, 0.0, 0.0],
                                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            },
                            "sdf_path": str(cabinet_sdf.relative_to(scene_dir)),
                            "bbox_min": [-0.4, -0.5, 0.0],
                            "bbox_max": [0.4, 0.5, 0.85],
                            "metadata": {"material": "wood", "is_articulated": True},
                            "support_surfaces": [
                                {
                                    "surface_id": "S_top",
                                    "transform": {
                                        "translation": [-1.2, 0.0, 0.85],
                                        "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                                    },
                                    "bounding_box_min": [-0.38, -0.48, 0.0],
                                    "bounding_box_max": [0.38, 0.48, 0.4],
                                }
                            ],
                        },
                        "mug_0": {
                            "object_id": "mug_0",
                            "object_type": "manipuland",
                            "name": "ceramic_mug",
                            "description": "White ceramic coffee mug",
                            "transform": {
                                "translation": [-1.2, 0.1, 0.85],
                                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            },
                            "bbox_min": [-0.05, -0.05, 0.0],
                            "bbox_max": [0.05, 0.05, 0.1],
                            "placement_info": {"parent_surface_id": "S_top"},
                            "metadata": {"material": "ceramic", "mass_kg": 0.35},
                        },
                    },
                },
                "room_b": {
                    "room_geometry": {
                        "width": 4.0,
                        "length": 4.0,
                        "wall_thickness": 0.05,
                        "floor": {
                            "transform": {"translation": [0, 0, 0], "rotation_wxyz": [1, 0, 0, 0]},
                            "bbox_min": [-2.0, -2.0, -0.1],
                            "bbox_max": [2.0, 2.0, 0.0],
                        },
                        "openings": [],
                    },
                    "objects": {},
                },
            },
        }
        (combined_dir / "house_state_settled.json").write_text(
            json.dumps(state), encoding="utf-8"
        )

        manifest_path = generate_planning_manifest(
            scene_dir=scene_dir,
            robot_preset="humanoid_g1",
            num_spawn_poses=6,
            occupancy_resolution_m=0.1,
        )
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertTrue(manifest["verified"])
        # Both rooms must connect into a single walkable region via door_ab bridge!
        self.assertEqual(manifest["verification"]["total_walkable_regions"], 1)
        self.assertGreaterEqual(len(manifest["navigation"]["robot_spawns"]), 2)
        self.assertEqual(len(manifest["navigation"]["portals"]), 1)
        self.assertTrue(manifest["navigation"]["portals"][0]["traversable"])

        # Occupancy grid file must exist and have free + occupied cells.
        occ_path = scene_dir / manifest["artifacts"]["occupancy_grid"]
        self.assertTrue(occ_path.exists())
        grid = np.load(occ_path)
        self.assertGreater(int(np.sum(grid == 0)), 0)
        self.assertGreater(int(np.sum(grid == 100)), 0)

        # Articulated cabinet & graspable mug metadata.
        objs_by_id = {o["object_id"]: o for o in manifest["objects"]}
        self.assertTrue(objs_by_id["cabinet_0"]["is_articulated"])
        self.assertEqual(len(objs_by_id["cabinet_0"]["joints"]), 1)
        self.assertEqual(objs_by_id["cabinet_0"]["joints"][0]["name"], "door_hinge")
        self.assertEqual(objs_by_id["cabinet_0"]["mass_kg"], 28.0)

        self.assertTrue(objs_by_id["mug_0"]["graspable_candidate"])
        self.assertEqual(objs_by_id["mug_0"]["parent_object_id"], "cabinet_0")

        # Support surface should have valid reachable approach poses.
        self.assertEqual(len(manifest["support_surfaces"]), 1)
        surf = manifest["support_surfaces"][0]
        self.assertTrue(surf["within_robot_reach_z"])
        self.assertGreater(len(surf["approach_poses"]), 0)
        self.assertEqual(surf["objects_on_surface"], ["mug_0"])


if __name__ == "__main__":
    unittest.main()
