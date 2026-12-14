"""CoACD through the normal agent configs, SDF upgrades and final MJCF audit."""

import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from pathlib import Path
from unittest.mock import patch

import bpy  # noqa: F401
import numpy as np
import trimesh

from hydra import compose, initialize_config_dir

from scenesmith.agent_utils.coacd_sdf import prepare_collisions
from scenesmith.agent_utils.convex_decomposition import decompose_coacd
from scenesmith.sim_export.collision_audit import audit_collisions


class TestCoacdCollisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, XDG_CACHE_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_all_agents_and_default_export(self):
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[2] / "configurations"),
            version_base=None,
        ):
            for overrides in (
                [],
                ["+profile=inventory"],
                ["experiment=robot_planning_generation"],
            ):
                cfg = compose(config_name="config", overrides=overrides)
                self.assertTrue(cfg.experiment.sim_export.enabled)
                for key in (
                    "furniture_agent",
                    "manipuland_agent",
                    "wall_agent",
                    "ceiling_agent",
                ):
                    self.assertEqual(cfg[key].collision_geometry.method, "coacd")
                    self.assertEqual(
                        cfg[key].collision_geometry.physx_max_vertices_per_hull, 64
                    )

    @staticmethod
    def concave():
        return trimesh.creation.extrude_triangulation(
            vertices=np.array([[0, 0], [1, 0], [1, 0.2], [0.2, 0.2], [0.2, 1], [0, 1]]),
            faces=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]),
            height=0.25,
        )

    def test_rebuild_legacy_collisions_once_in_link_frame(self):
        source = self.concave()
        source.export(self.root / "visual.obj")
        source.convex_hull.export(self.root / "old.obj")
        sdf = self.root / "sample.sdf"
        sdf.write_text(
            """<sdf version="1.7" xmlns:drake="drake.mit.edu"><model name="assembly">
            <link name="base"><collision name="floor"><geometry><box>
            <size>3 3 0.1</size></box></geometry></collision></link>
            <link name="arm"><visual name="shape"><pose>0 0 1 0 0 0</pose>
                <geometry><mesh><uri>visual.obj</uri><scale>2 2 2</scale></mesh></geometry>
            </visual><collision name="old"><geometry><mesh><uri>old.obj</uri></mesh></geometry>
                <surface><friction><ode><mu>0.45</mu></ode></friction></surface>
            </collision></link><joint name="swing" type="revolute">
            <parent>base</parent><child>arm</child></joint>
            <drake:collision_filter_group name="group" /></model></sdf>"""
        )
        meta = self.root / "physics_metadata.json"
        meta.write_text('{"collision_method":"vhacd","material":"steel"}')
        original = sdf.read_bytes()
        model = ET.parse(sdf).find("model")
        prepare_collisions(sdf, model=model, export_dir=self.root / "export")
        self.assertEqual(original, sdf.read_bytes())
        self.assertEqual(json.loads(meta.read_text())["collision_method"], "vhacd")
        self.assertTrue(
            Path(
                model.findtext("link[@name='arm']/collision/geometry/mesh/uri")
            ).is_absolute()
        )
        # A materialized asset uses the same cached decomposition, with relative paths.
        with patch(
            "scenesmith.agent_utils.convex_decomposition.subprocess.run"
        ) as worker:
            prepare_collisions(sdf)
            worker.assert_not_called()
        tree = ET.parse(sdf)
        self.assertIn("drake:collision_filter_group", sdf.read_text())
        self.assertEqual(tree.findtext(".//joint/child"), "arm")
        self.assertEqual(tree.findtext(".//collision/geometry/box/size"), "3 3 0.1")
        pieces = tree.findall(".//link[@name='arm']/collision")
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertEqual(piece.findtext("pose"), "0 0 1 0 0 0")
            self.assertEqual(piece.findtext("geometry/mesh/scale"), "2 2 2")
            self.assertEqual(piece.findtext("surface/friction/ode/mu"), "0.45")
            uri = Path(piece.findtext("geometry/mesh/uri"))
            self.assertFalse(uri.is_absolute())
            self.assertTrue(trimesh.load(self.root / uri, force="mesh").is_convex)
        info = json.loads(meta.read_text())
        self.assertEqual(info["num_collision_pieces"], len(pieces))
        self.assertEqual(info["collision_method"], "coacd")
        self.assertEqual(info["material"], "steel")
        with patch("scenesmith.agent_utils.coacd_sdf.decompose_parts") as rebuild:
            prepare_collisions(sdf)
            rebuild.assert_not_called()

    @patch("coacd.run_coacd", return_value=[])
    def test_empty_result_does_not_replace_a_cavity_with_one_hull(self, run):
        with self.assertRaisesRegex(ValueError, "no usable"):
            decompose_coacd(self.concave(), {})

    def test_export_checks_mesh_files_but_allows_concave_visuals(self):
        path = self.root / "scene.xml"
        path.write_text(
            """<mujoco><asset><mesh name="piece" file="a.obj"/></asset>
          <worldbody><body name="base"><geom group="3" type="box"/>
          <geom group="0" mesh="visual"/><geom group="3" mesh="piece"/>
          <geom group="3" mesh="piece"/></body></worldbody></mujoco>"""
        )
        self.concave().export(self.root / "a.obj")
        with self.assertRaisesRegex(ValueError, "convex"):
            audit_collisions(path)
        trimesh.creation.box().export(self.root / "a.obj")
        report = audit_collisions(path)
        self.assertEqual(report["mesh_instances_per_link"], {"base": 2})
        self.assertEqual(report["distinct_convex_meshes"], 1)
        self.assertEqual(report["primitives"], {"box": 1})
