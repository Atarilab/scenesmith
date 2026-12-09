"""Unit test for the photorealistic Cycles + AgX Blender assembly pipeline."""

import json
import tempfile
import unittest

from pathlib import Path

import bpy
import numpy as np
import trimesh

from PIL import Image

from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
from scenesmith.photoreal_blender.scene_assembler import build_photoreal_blend_for_scene


class TestPhotorealBlenderPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_minimal_scene(self, scene_dir: Path) -> None:
        (scene_dir / "combined_house").mkdir(parents=True, exist_ok=True)
        floor_dir = scene_dir / "floor_plans" / "main" / "floors"
        floor_dir.mkdir(parents=True, exist_ok=True)
        wall_dir = scene_dir / "floor_plans" / "main" / "walls"
        wall_dir.mkdir(parents=True, exist_ok=True)
        geom_dir = scene_dir / "room_geometry"
        geom_dir.mkdir(parents=True, exist_ok=True)
        furn_dir = scene_dir / "generated_assets" / "furniture" / "sdf" / "table_0"
        furn_dir.mkdir(parents=True, exist_ok=True)
        manip_dir = scene_dir / "generated_assets" / "manipuland" / "sdf" / "mug_0"
        manip_dir.mkdir(parents=True, exist_ok=True)

        # Floor GLTF (Y-up so Blender glTF import places it in Z-up [-2,2]x[-2,2]x[-0.1,0]).
        floor_mesh = trimesh.creation.box(extents=[4.0, 0.1, 4.0])
        floor_mesh.apply_translation([0.0, -0.05, 0.0])
        floor_gltf = floor_dir / "floor.gltf"
        floor_mesh.export(floor_gltf)

        # Simple north wall visual GLTF.
        wall_mesh = trimesh.creation.box(extents=[4.0, 2.8, 0.05])
        wall_mesh.apply_translation([0.0, 1.4, -1.975])
        wall_gltf = wall_dir / "north_wall.gltf"
        wall_mesh.export(wall_gltf)

        room_sdf = geom_dir / "room_geometry_main.sdf"
        room_sdf.write_text(
            f"""<?xml version="1.0"?>
<sdf version="1.7">
  <model name="room_geometry_main">
    <link name="room_geometry_body_link">
      <visual name="floor_visual">
        <geometry><mesh><uri>{floor_gltf}</uri></mesh></geometry>
      </visual>
      <visual name="north_wall_visual">
        <geometry><mesh><uri>{wall_gltf}</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
""",
            encoding="utf-8",
        )

        # Table visual GLTF (Y-up: height along Y, bottom at y=0).
        table_mesh = trimesh.creation.box(extents=[1.2, 0.75, 0.7])
        table_mesh.apply_translation([0.0, 0.375, 0.0])
        table_gltf = furn_dir / "table.gltf"
        table_mesh.export(table_gltf)
        table_sdf = furn_dir / "table.sdf"
        table_sdf.write_text(
            """<?xml version="1.0"?>
<sdf version="1.7"><model name="table"><link name="base_link">
  <visual name="v0"><geometry><mesh><uri>table.gltf</uri></mesh></geometry></visual>
</link></model></sdf>""",
            encoding="utf-8",
        )

        # Mug visual GLTF (Y-up: height along Y, bottom at y=0).
        mug_mesh = trimesh.creation.cylinder(radius=0.05, height=0.12)
        mug_mesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
        )
        mug_mesh.apply_translation([0.0, 0.06, 0.0])
        mug_gltf = manip_dir / "mug.gltf"
        mug_mesh.export(mug_gltf)
        mug_sdf = manip_dir / "mug.sdf"
        mug_sdf.write_text(
            """<?xml version="1.0"?>
<sdf version="1.7"><model name="mug"><link name="base_link">
  <visual name="v0"><geometry><mesh><uri>mug.gltf</uri></mesh></geometry></visual>
</link></model></sdf>""",
            encoding="utf-8",
        )

        state = {
            "layout": {
                "wall_height": 2.8,
                "house_prompt": "A sunny modern kitchen with a wooden table and ceramic mug.",
                "placed_rooms": [
                    {"room_id": "main", "position": [0.0, 0.0], "width": 4.0, "depth": 4.0}
                ],
                "doors": [],
                "windows": [],
                "room_materials": {},
            },
            "rooms": {
                "main": {
                    "room_geometry": {
                        "sdf_path": str(room_sdf),
                        "width": 4.0,
                        "length": 4.0,
                        "wall_height": 2.8,
                        "wall_thickness": 0.05,
                        "walls": [],
                        "openings": [],
                        "floor": {
                            "transform": {"translation": [0, 0, 0], "rotation_wxyz": [1, 0, 0, 0]},
                            "bbox_min": [-2.0, -2.0, -0.1],
                            "bbox_max": [2.0, 2.0, 0.0],
                        },
                    },
                    "objects": {
                        "table_0": {
                            "object_id": "table_0",
                            "object_type": "furniture",
                            "name": "oak_table",
                            "description": "Solid oak wooden dining table",
                            "transform": {
                                "translation": [0.0, 0.0, 0.0],
                                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            },
                            "geometry_path": str(table_gltf.relative_to(scene_dir)),
                            "sdf_path": str(table_sdf.relative_to(scene_dir)),
                            "bbox_min": [-0.6, -0.35, 0.0],
                            "bbox_max": [0.6, 0.35, 0.75],
                            "metadata": {"material": "wood"},
                        },
                        "mug_0": {
                            "object_id": "mug_0",
                            "object_type": "manipuland",
                            "name": "ceramic_mug",
                            "description": "Glazed ceramic mug",
                            "transform": {
                                "translation": [0.1, 0.0, 0.75],
                                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            },
                            "geometry_path": str(mug_gltf.relative_to(scene_dir)),
                            "sdf_path": str(mug_sdf.relative_to(scene_dir)),
                            "bbox_min": [-0.05, -0.05, 0.0],
                            "bbox_max": [0.05, 0.05, 0.12],
                            "metadata": {"material": "ceramic"},
                        },
                    },
                }
            },
        }
        (scene_dir / "combined_house" / "house_state_settled.json").write_text(
            json.dumps(state), encoding="utf-8"
        )

    def test_build_photoreal_blend_and_render_preview(self) -> None:
        scene_dir = self.root / "scene_000"
        self._write_minimal_scene(scene_dir)
        out_dir = scene_dir / "photoreal"

        cfg = PhotorealBlenderConfig(
            enabled=True,
            samples=16,
            preview_resolution=[320, 180],
            lighting_preset="daylight_sunny",
            render_previews=True,
        )
        report = build_photoreal_blend_for_scene(
            scene_dir=scene_dir, output_dir=out_dir, cfg=cfg
        )

        blend_path = Path(report["blend_path"])
        self.assertTrue(blend_path.exists())
        self.assertGreater(blend_path.stat().st_size, 10_000)

        # Inspect loaded Blender scene directly.
        self.assertEqual(bpy.context.scene.render.engine, "CYCLES")
        self.assertEqual(bpy.context.scene.view_settings.view_transform, "AgX")
        self.assertIn("Ceilings", bpy.data.collections)
        self.assertIn("Furniture", bpy.data.collections)
        self.assertIn("Manipulands", bpy.data.collections)
        self.assertGreater(len(bpy.data.collections["Ceilings"].objects), 0)
        self.assertIn("Lighting", bpy.data.collections)
        self.assertGreater(len(bpy.data.collections["Lighting"].objects), 0)

        # Verify at least one non-black, non-constant preview PNG was rendered.
        previews = [Path(p) for p in report["rendered_previews"]]
        self.assertGreaterEqual(len(previews), 1)
        for png in previews:
            self.assertTrue(png.exists())
            arr = np.asarray(Image.open(png).convert("RGB"), dtype=float)
            self.assertGreater(arr.mean(), 5.0, f"Preview {png.name} appears black")
            self.assertGreater(arr.std(), 2.0, f"Preview {png.name} appears uniform")


if __name__ == "__main__":
    unittest.main()
