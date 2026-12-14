"""Unit tests for the persistent cross-scene asset library."""

import random
import tempfile
import unittest

from pathlib import Path

import numpy as np
import trimesh

from pydrake.all import RigidTransform

from scenesmith.agent_utils.asset_library import PersistentAssetLibrary
from scenesmith.agent_utils.mesh_physics_analyzer import MeshPhysicsAnalysis
from scenesmith.agent_utils.room import ObjectType, SceneObject, UniqueID
from scenesmith.agent_utils.sdf_generator import generate_drake_sdf


class TestPersistentAssetLibrary(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.lib = PersistentAssetLibrary(
            library_dir=self.root / "asset_library",
            max_variants_per_concept=2,
            similarity_threshold=0.75,
            reuse_probability=1.0,
            max_scale_ratio=1.35,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _create_sdf_object(
        self,
        name: str,
        description: str,
        extents: tuple[float, float, float],
        object_type: ObjectType = ObjectType.MANIPULAND,
        mass_kg: float = 1.2,
    ) -> SceneObject:
        asset_dir = self.root / "src_assets" / f"{name}_{abs(hash(description)) % 10000}"
        asset_dir.mkdir(parents=True, exist_ok=True)
        # Box in Y-up GLTF (x, height_y, depth_z).
        mesh = trimesh.creation.box(extents=[extents[0], extents[2], extents[1]])
        gltf_path = asset_dir / f"{name}.gltf"
        mesh.export(gltf_path)

        sdf_path = asset_dir / f"{name}.sdf"
        generate_drake_sdf(
            visual_mesh_path=gltf_path,
            collision_pieces=[mesh],
            physics_analysis=MeshPhysicsAnalysis(
                up_axis="+Y",
                front_axis="+Z",
                material="cardboard",
                mass_kg=mass_kg,
                mass_range_kg=(0.5, 2.0),
            ),
            output_path=sdf_path,
            asset_name=name,
        )
        half = np.array(extents, dtype=float) / 2.0
        return SceneObject(
            object_id=UniqueID(f"{name}_0"),
            object_type=object_type,
            name=name,
            description=description,
            transform=RigidTransform(),
            geometry_path=gltf_path,
            sdf_path=sdf_path,
            bbox_min=-half,
            bbox_max=half,
            metadata={"material": "cardboard", "mass_kg": mass_kg, "asset_source": "generated"},
        )

    def test_rigid_lookup_respects_source_and_articulation(self) -> None:
        carton = self._create_sdf_object("carton", "brown carton", (0.4, 0.3, 0.2))
        self.assertIsNotNone(self.lib.register_asset(carton))
        query = dict(
            description=carton.description,
            short_name=carton.name,
            object_type=carton.object_type,
            desired_dimensions=[0.4, 0.3, 0.2],
            target_sdf_dir=self.root / "copy",
        )
        self.assertIsNone(self.lib.lookup_and_materialize(**query, rigid_source="hssd"))
        self.assertIsNotNone(
            self.lib.lookup_and_materialize(**query, rigid_source="generated")
        )
        box = self._create_sdf_object("chest", "hinged chest", (0.4, 0.3, 0.2))
        box.metadata["is_articulated"] = True
        self.assertIsNotNone(self.lib.register_asset(box))
        query.update(description=box.description, short_name=box.name)
        self.assertIsNone(
            self.lib.lookup_and_materialize(**query, rigid_source="generated")
        )

    def test_register_lookup_rescale_and_variant_cap(self) -> None:
        carton_a = self._create_sdf_object(
            name="shipping_carton",
            description="Closed brown corrugated cardboard shipping carton box",
            extents=(0.40, 0.30, 0.25),
            mass_kg=1.5,
        )
        entry_a = self.lib.register_asset(carton_a)
        self.assertIsNotNone(entry_a)
        self.assertEqual(self.lib.count(), 1)

        # Registering a 2nd distinct variant under same concept succeeds.
        carton_b = self._create_sdf_object(
            name="shipping_carton",
            description="Closed brown corrugated cardboard shipping carton with tape",
            extents=(0.42, 0.31, 0.26),
            mass_kg=1.8,
        )
        entry_b = self.lib.register_asset(carton_b)
        self.assertIsNotNone(entry_b)
        self.assertEqual(self.lib.count(), 2)

        # 3rd variant hits max_variants_per_concept=2 cap.
        carton_c = self._create_sdf_object(
            name="shipping_carton",
            description="Closed brown corrugated cardboard shipping carton heavy duty",
            extents=(0.44, 0.32, 0.27),
            mass_kg=2.1,
        )
        entry_c = self.lib.register_asset(carton_c)
        self.assertIsNone(entry_c)
        self.assertEqual(self.lib.count(), 2)

        # Compatible lookup with ~1.2x larger desired dimensions triggers SDF rescaling.
        target_dir = self.root / "room_copy" / "carton_hit"
        hit = self.lib.lookup_and_materialize(
            description="Closed corrugated cardboard shipping carton box",
            short_name="shipping_carton",
            object_type=ObjectType.MANIPULAND,
            desired_dimensions=[0.48, 0.36, 0.30],
            target_sdf_dir=target_dir,
            rng=random.Random(0),
        )
        self.assertIsNotNone(hit)
        self.assertTrue(hit.sdf_path.exists())
        self.assertTrue(hit.gltf_path.exists())
        self.assertGreater(hit.scale_factor, 1.05)
        self.assertEqual(hit.metadata["asset_source"], "asset_library")

        # Wildly incompatible aspect ratio must return None (cache miss).
        miss_aspect = self.lib.lookup_and_materialize(
            description="Closed corrugated cardboard shipping carton box",
            short_name="shipping_carton",
            object_type=ObjectType.MANIPULAND,
            desired_dimensions=[2.50, 0.15, 0.15],
            target_sdf_dir=self.root / "room_copy" / "miss_aspect",
            rng=random.Random(0),
        )
        self.assertIsNone(miss_aspect)

        # Different object_type must return None.
        miss_type = self.lib.lookup_and_materialize(
            description="Closed corrugated cardboard shipping carton box",
            short_name="shipping_carton",
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[0.40, 0.30, 0.25],
            target_sdf_dir=self.root / "room_copy" / "miss_type",
            rng=random.Random(0),
        )
        self.assertIsNone(miss_type)


if __name__ == "__main__":
    unittest.main()
