"""Offline inventory generation, validation and placement checks."""

import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bpy  # noqa: F401
import numpy as np

from hydra import compose, initialize_config_dir
from pydrake.all import RigidTransform

from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID
from scenesmith.agent_utils.scene_inventory import (
    Inventory,
    plan_inventory,
    populate_room,
)


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.opening = SimpleNamespace(
            opening_id="passage",
            opening_type="door",
            wall_direction="east",
            center_world=[3, 0.2, 1.05],
            width=1.1,
            height=2.1,
            sill_height=0.0,
            clearance_bbox_min=[2, -0.35, 0],
            clearance_bbox_max=[3, 0.75, 2.1],
            to_dict=lambda: {"opening_id": "passage"},
        )
        self.geo = SimpleNamespace(
            length=6,
            width=4,
            wall_height=2.8,
            wall_thickness=0.05,
            openings=[self.opening],
        )
        geometries = {"hall": self.geo, "lab": self.geo}
        self.layout = SimpleNamespace(
            get_room_geometry=geometries.get, room_geometries=geometries, doors=[]
        )
        self.entries = dict(
            floor=[
                dict(
                    room="hall",
                    kind="rigid",
                    movable=True,
                    name="bin",
                    description="Bin",
                    dimensions=[0.6, 0.4, 0.5],
                    poses=[[0, 1.0, 90], [0, -1.0, 0]],
                )
            ],
            openings=[
                dict(
                    room="hall",
                    name="swing_panel",
                    opening_id="passage",
                    description="Hinged panel",
                    depth=0.18,
                )
            ],
        )
        self.manager = Mock()
        self.manager.generate_item.side_effect = self.make_object

    @staticmethod
    def make_object(item):
        return SceneObject(
            object_id=UniqueID(item.short_name),
            object_type=item.object_type,
            name=item.short_name,
            description=item.description,
            transform=RigidTransform(),
            bbox_min=np.zeros(3),
            bbox_max=np.array(item.dimensions),
        )

    def test_repeated_objects_and_one_shared_fixture(self):
        plan = Inventory.model_validate(self.entries)
        plan.check_layout(self.layout)
        hall = RoomScene(room_geometry=self.geo, scene_dir=Path("."), room_id="hall")
        lab = RoomScene(room_geometry=self.geo, scene_dir=Path("."), room_id="lab")
        for room in (hall, lab):
            populate_room(room, self.layout, plan, self.manager)
        self.assertEqual(len(hall.objects), 3)
        self.assertEqual(len(lab.objects), 0)
        self.assertEqual(self.manager.generate_item.call_count, 2)
        fixture, first, second = hall.objects.values()
        self.assertEqual(fixture.object_type, ObjectType.WALL_MOUNTED)
        self.assertEqual(fixture.metadata["opening_id"], "passage")
        self.assertEqual(first.object_type, ObjectType.MANIPULAND)
        self.assertNotEqual(first.object_id, second.object_id)
        np.testing.assert_allclose(
            fixture.transform @ (fixture.bbox_max / 2), [3, 0.2, 1.045]
        )
        np.testing.assert_allclose(
            first.transform @ (first.bbox_max / 2), [0, 1, 0.251], atol=1e-8
        )

    def test_all_wall_normals(self):
        for direction, normal in [
            ("west", [1, 0]),
            ("east", [-1, 0]),
            ("north", [0, -1]),
            ("south", [0, 1]),
        ]:
            self.opening.wall_direction = direction
            room = RoomScene(
                room_geometry=self.geo, scene_dir=Path("."), room_id="hall"
            )
            populate_room(
                room, self.layout, Inventory.model_validate(self.entries), self.manager
            )
            fixture = next(iter(room.objects.values()))
            np.testing.assert_allclose(
                fixture.transform.rotation().matrix()[:2, 1], normal, atol=1e-9
            )

    def test_invalid_bounds_overlap_and_blocked_clearance(self):
        for pose in [[3.5, 0, 0], [0, 1, 0], [2.5, 0, 0], [0, 1.8, 90]]:
            self.entries["floor"][0]["poses"][1] = pose
            with self.assertRaises(ValueError):
                Inventory.model_validate(self.entries).check_layout(self.layout)

    def test_measured_rotated_mesh_is_kept_inside_wall(self):
        self.entries["openings"] = []
        self.entries["floor"][0]["poses"] = [[-2.7, 0, 90]]
        plan = Inventory.model_validate(self.entries)
        plan.check_layout(self.layout)
        depth = 0.8

        def enlarged_asset(item):
            obj = self.make_object(item)
            obj.bbox_max[1] = depth
            return obj

        self.manager.generate_item.side_effect = enlarged_asset
        room = RoomScene(room_geometry=self.geo, scene_dir=Path("."), room_id="hall")
        populate_room(room, self.layout, plan, self.manager)
        (obj,) = room.objects.values()
        center = obj.transform @ (obj.bbox_max / 2)
        self.assertAlmostEqual(center[0] - 0.4, -2.95)

        # An asset wider than the room cannot be corrected by moving it.
        depth = 7.0
        with self.assertRaisesRegex(ValueError, "larger than the room"):
            populate_room(room, self.layout, plan, self.manager)

    def test_duplicate_shared_opening_is_rejected(self):
        self.entries["openings"].append(dict(self.entries["openings"][0], room="lab"))
        with self.assertRaisesRegex(ValueError, "only one"):
            Inventory.model_validate(self.entries).check_layout(self.layout)

    def test_articulation_and_free_base_are_independent(self):
        self.entries["floor"][0].update(kind="articulated", movable=True)
        room = RoomScene(room_geometry=self.geo, scene_dir=Path("."), room_id="hall")
        populate_room(
            room, self.layout, Inventory.model_validate(self.entries), self.manager
        )
        item = self.manager.generate_item.call_args.args[0]
        self.assertEqual(item.strategies, ["articulated"])
        self.assertEqual(item.object_type, ObjectType.MANIPULAND)

    @patch("scenesmith.agent_utils.scene_inventory.VLMService")
    def test_auto_retries_and_file_replay_needs_no_model(self, service):
        response = service.return_value.create_completion
        response.side_effect = ["{}", json.dumps(self.entries)]
        config = dict(model="model", reasoning_effort=dict(asset_analysis="medium"))
        plan = plan_inventory(self.layout, "example", "auto", config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inventory.json"
            path.write_text(plan.model_dump_json())
            self.assertEqual(plan, plan_inventory(self.layout, "", str(path), {}))
        self.assertEqual(response.call_count, 2)

    def test_configuration_is_opt_in(self):
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[2] / "configurations"),
            version_base=None,
        ):
            defaults = compose(config_name="config")
            self.assertIsNone(defaults.experiment.pipeline.inventory)
            self.assertEqual(defaults.mesh_execution.backend, "local")
            custom = compose(
                config_name="config",
                overrides=[
                    "+profile=inventory",
                    'experiment.prompts=["Three bins in a laboratory."]',
                ],
            )
            self.assertEqual(custom.experiment.pipeline.inventory, "auto")
            self.assertEqual(custom.mesh_execution.backend, "local")
            self.assertEqual(custom.experiment.prompts, ["Three bins in a laboratory."])
            cfg = compose(
                config_name="config",
                overrides=["+example=warehouse", "mesh_execution=rohan"],
            )
            self.assertEqual(cfg.experiment.pipeline.inventory, "auto")
            self.assertTrue(cfg.experiment.sim_export.enabled)
            self.assertEqual(cfg.mesh_execution.backend, "slurm")
            self.assertEqual(
                cfg.furniture_agent.asset_manager.articulated.sources.articraft.model,
                cfg.openai.scene_model,
            )
