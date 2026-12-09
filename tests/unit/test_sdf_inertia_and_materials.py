"""Unit tests for physics-grade SDF inertia fallback, contact materials, and hull conditioning."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET

from pathlib import Path

import numpy as np
import trimesh

from pydrake.all import MultibodyPlant, Parser

from scenesmith.agent_utils.convex_decomposition_server.server_app import (
    condition_convex_pieces,
)
from scenesmith.agent_utils.materials import (
    get_contact_properties,
    infer_material_from_name,
)
from scenesmith.agent_utils.mesh_physics_analyzer import MeshPhysicsAnalysis
from scenesmith.agent_utils.sdf_generator import (
    compute_inertia_from_convex_pieces,
    generate_drake_sdf,
)


class TestSdfInertiaAndMaterials(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_contact_material_inference_and_properties(self) -> None:
        self.assertEqual(infer_material_from_name("Concrete049"), "concrete")
        self.assertEqual(infer_material_from_name("WoodFloor051"), "wood_floor")
        self.assertEqual(infer_material_from_name("steel shelving rack"), "steel")
        self.assertEqual(infer_material_from_name("cardboard shipping carton"), "cardboard")

        props = get_contact_properties("steel")
        self.assertGreater(props.static_friction, 0.0)
        self.assertLessEqual(props.dynamic_friction, props.static_friction)
        self.assertGreaterEqual(props.restitution, 0.0)
        self.assertGreater(props.torsional_friction, 0.0)

    def test_condition_convex_pieces_caps_vertices_and_drops_slivers(self) -> None:
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.25)
        self.assertGreater(len(sphere.vertices), 64)

        # Degenerate flat triangle sliver (zero volume, rank 2).
        sliver = trimesh.Trimesh(
            vertices=np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], dtype=float),
            faces=np.array([[0, 1, 2]]),
            process=False,
        )

        conditioned = condition_convex_pieces(
            raw_pieces=[sphere, sliver],
            source_mesh=sphere,
            max_vertices_per_hull=48,
        )
        self.assertEqual(len(conditioned), 1)
        self.assertLessEqual(len(conditioned[0].vertices), 48)
        self.assertGreater(conditioned[0].volume, 1e-4)

        # Even if every piece is degenerate, fallback hull must be returned.
        fallback = condition_convex_pieces(
            raw_pieces=[sliver],
            source_mesh=trimesh.creation.box(extents=[0.2, 0.3, 0.4]),
            max_vertices_per_hull=64,
        )
        self.assertEqual(len(fallback), 1)
        self.assertGreater(fallback[0].volume, 1e-4)

    def test_non_watertight_visual_mesh_uses_convex_piece_inertia_fallback(self) -> None:
        # Build an open-top non-watertight shell mesh (missing top face).
        box = trimesh.creation.box(extents=[0.6, 0.4, 0.3])
        open_faces = [f for f in box.faces if not np.all(box.vertices[f, 1] > 0.14)]
        open_shell = trimesh.Trimesh(
            vertices=box.vertices.copy(), faces=np.array(open_faces), process=False
        )
        self.assertFalse(open_shell.is_watertight)

        visual_gltf = self.root / "open_crate.gltf"
        open_shell.export(visual_gltf)

        # Two solid convex pieces in Y-up coordinates (matches collision output).
        piece_a = trimesh.creation.box(extents=[0.3, 0.4, 0.3])
        piece_a.apply_translation([-0.15, 0.0, 0.0])
        piece_b = trimesh.creation.box(extents=[0.3, 0.4, 0.3])
        piece_b.apply_translation([0.15, 0.0, 0.0])

        # Verify parallel-axis helper directly.
        com, I_mat = compute_inertia_from_convex_pieces([piece_a, piece_b], mass=4.0)
        self.assertTrue(np.all(np.isfinite(I_mat)))
        eigvals = np.linalg.eigvalsh(I_mat)
        self.assertTrue(np.all(eigvals > 0.0))
        self.assertGreaterEqual(eigvals[0] + eigvals[1] + 1e-9, eigvals[2])
        self.assertLess(np.linalg.norm(com), 1e-3)

        physics = MeshPhysicsAnalysis(
            up_axis="+Y",
            front_axis="+Z",
            material="wood",
            mass_kg=4.0,
            mass_range_kg=(2.0, 6.0),
        )
        sdf_path = self.root / "open_crate.sdf"
        generate_drake_sdf(
            visual_mesh_path=visual_gltf,
            collision_pieces=[piece_a, piece_b],
            physics_analysis=physics,
            output_path=sdf_path,
            asset_name="open_crate",
        )

        # Check SDF XML contains <inertia>, <torsional>, and <bounce>.
        root = ET.parse(sdf_path).getroot()
        inertia_el = root.find(".//inertial/inertia")
        self.assertIsNotNone(inertia_el)
        ixx = float(inertia_el.findtext("ixx"))
        iyy = float(inertia_el.findtext("iyy"))
        izz = float(inertia_el.findtext("izz"))
        self.assertGreater(ixx, 0.0)
        self.assertGreater(iyy, 0.0)
        self.assertGreater(izz, 0.0)
        self.assertGreaterEqual(ixx + iyy + 1e-6, izz)
        self.assertGreaterEqual(ixx + izz + 1e-6, iyy)
        self.assertGreaterEqual(iyy + izz + 1e-6, ixx)

        self.assertIsNotNone(root.find(".//surface/friction/ode/mu"))
        self.assertIsNotNone(root.find(".//surface/friction/ode/mu2"))
        self.assertIsNotNone(root.find(".//surface/friction/torsional/coefficient"))
        self.assertIsNotNone(root.find(".//surface/bounce/restitution_coefficient"))

        # Companion physics_metadata.json exists with material & contact data.
        meta_path = sdf_path.parent / "physics_metadata.json"
        self.assertTrue(meta_path.exists())
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["material"], "wood")
        self.assertAlmostEqual(meta["mass_kg"], 4.0, places=3)
        self.assertIn("contact", meta)

        # Drake MultibodyPlant must parse the SDF cleanly with zero errors.
        plant = MultibodyPlant(time_step=0.001)
        models = Parser(plant).AddModels(str(sdf_path))
        plant.Finalize()
        self.assertEqual(len(models), 1)


if __name__ == "__main__":
    unittest.main()
