"""Offline checks for SceneSmith's rigid and articulated acquisition paths."""

import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hydra import compose, initialize_config_dir

from scenesmith.agent_utils.articulated_retrieval_server.config import ArticulatedConfig
from scenesmith.agent_utils.articulated_retrieval_server.retrieval import (
    ArticulatedRetriever,
)
from scenesmith.agent_utils.asset_router import AssetRouter
from scenesmith.agent_utils.asset_router.dataclasses import AssetItem
from scenesmith.agent_utils.image_generation import create_image_generator
from scenesmith.agent_utils.room import AgentType, ObjectType
from scenesmith.experiments import exp_registry
from scenesmith.robot_planning.bayesian_assets import acquire_articraft_hero_asset

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configurations"
ARTICRAFT = "scenesmith.agent_utils.articraft_bridge.generate_articraft_asset"


class TestAssetRouting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            self.cfg = compose(config_name="config")
        self.manager = self.cfg.furniture_agent.asset_manager
        self.manager.router.strategies.articulated.max_retries = 0
        self.router = AssetRouter(AgentType.FURNITURE, Mock(), self.cfg.furniture_agent)
        self.item = AssetItem(
            "cabinet with a sliding drawer",
            "cabinet",
            [1, 0.4, 1],
            ObjectType.FURNITURE,
            ["articulated"],
        )

    def _candidate(self, source, kind="prismatic", upper=0.25):
        path = self.root / f"{source}_{kind}_{upper}.sdf"
        path.write_text(
            '<sdf version="1.7"><model name="cabinet">'
            '<link name="case"/><link name="tray"/>'
            f'<joint name="slide" type="{kind}"><parent>case</parent><child>tray</child>'
            f"<axis><limit><lower>0</lower><upper>{upper}</upper></limit></axis>"
            "</joint></model></sdf>"
        )
        return SimpleNamespace(
            sdf_path=path,
            source=source,
            asset_name="cabinet",
            object_id="7",
            joints=[{}],
            from_cache=False,
            bbox_min=[0] * 3,
            bbox_max=[1] * 3,
            bounding_box_min=[0] * 3,
            bounding_box_max=[1] * 3,
        )

    def _route(self, client):
        return self.router.generate_with_validation(
            self.item, None, None, None, self.root, self.root, articulated_client=client
        )

    def test_presets_enable_all_placement_agents(self):
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            for preset in ("indoor_scene_generation", "robot_planning_generation"):
                self.assertIn(preset, exp_registry)
                cfg = compose(config_name="config", overrides=[f"experiment={preset}"])
                for agent in ("furniture", "manipuland", "wall", "ceiling"):
                    manager = cfg[f"{agent}_agent"].asset_manager
                    with self.subTest(preset=preset, agent=agent):
                        self.assertTrue(manager.router.enabled)
                        self.assertTrue(manager.router.strategies.articulated.enabled)
                        self.assertEqual(manager.general_asset_source, "generated")
                        self.assertEqual(manager.backend, "sam3d")
                        self.assertIs(manager.sam3d.accelerated, True)
                        self.assertEqual(manager.image_generation.backend, "codex")
                        self.assertEqual(
                            manager.image_generation.codex.model, "gpt-6.3-astra"
                        )
                        for name in ("articraft", "artvip", "partnet_mobility"):
                            self.assertTrue(manager.articulated.sources[name].enabled)

    def test_floor_plan_only_starts_requested_services(self):
        self.cfg.experiment.pipeline.stop_stage = "floor_plan"
        self.cfg.experiment.num_workers = 1
        for retrieval in (False, True):
            with self.subTest(retrieval=retrieval):
                self.cfg.floor_plan_agent.materials.use_retrieval_server = retrieval
                experiment = Mock(cfg=self.cfg)
                exp_registry["indoor_scene_generation"].generate_scenes(experiment)
                experiment._start_geometry_server.assert_not_called()
                experiment._start_hssd_server.assert_not_called()
                experiment._start_objaverse_server.assert_not_called()
                experiment._start_articulated_server.assert_not_called()
                self.assertEqual(
                    experiment._start_materials_server.call_count, int(retrieval)
                )
                experiment._run_serial_generation.assert_called_once()

    @patch("scenesmith.agent_utils.image_generation.generate_codex_image")
    def test_rigid_image_is_forwarded_to_fast_sam3d(self, generate):
        item = AssetItem(
            "oak stool", "stool", [0.4] * 3, ObjectType.FURNITURE, ["generated"]
        )
        image = self.manager.image_generation
        client = Mock()
        response = SimpleNamespace(geometry_path=str(self.root / "stool.glb"))
        client.generate_geometries.return_value = [(0, response)]
        result = self.router._generate_geometry(
            item,
            client,
            create_image_generator(image.backend, image),
            self.root,
            self.root,
            self.root,
        )
        self.assertIsNotNone(result)
        self.assertEqual(generate.call_args.args[0], "gpt-6.3-astra")
        request = client.generate_geometries.call_args.args[0][0]
        self.assertEqual(request.image_path, str(generate.call_args.args[2]))
        self.assertEqual(request.backend, "sam3d")
        self.assertIs(request.sam3d_config["accelerated"], True)

    @patch(ARTICRAFT)
    def test_articraft_without_dataset_indexes(self, generate):
        for name in ("artvip", "partnet_mobility"):
            self.manager.articulated.sources[name].data_path = str(self.root / name)
        cfg = ArticulatedConfig.from_config(self.manager.articulated)
        self.assertFalse(cfg.has_enabled_sources)
        generate.return_value = self._candidate("articraft")
        result = self._route(None)
        self.assertEqual(result.source, "articraft")
        self.assertEqual(
            generate.call_args.kwargs["desired_dimensions"], self.item.dimensions
        )

    @patch(ARTICRAFT)
    def test_skip_disabled_and_immobile_results(self, generate):
        generate.return_value = self._candidate("articraft", kind="fixed")
        self.cfg.articulated_sources.artvip = False
        client = Mock()
        response = SimpleNamespace(
            results=[
                self._candidate("artvip"),
                self._candidate("partnet_mobility", upper=0),
                self._candidate("partnet_mobility"),
            ]
        )
        client.retrieve_objects.return_value = [(0, response)]
        result = self._route(client)
        self.assertEqual(result.sdf_path, response.results[-1].sdf_path)
        self.assertEqual(
            client.retrieve_objects.call_args.args[0][0].sources, ["partnet_mobility"]
        )

    @patch(ARTICRAFT, side_effect=RuntimeError("unavailable"))
    def test_articulated_failure_cannot_fall_back_to_rigid(self, generate):
        with patch.object(self.router, "_try_generated_strategy") as rigid:
            for strategies in (
                ["generated", "articulated"],
                ["articulated", "generated"],
            ):
                self.item.strategies = strategies
                self.assertIsNone(self._route(None))
            rigid.assert_not_called()

    @patch(
        "scenesmith.robot_planning.bayesian_assets.generate_articraft_asset",
        side_effect=RuntimeError("generation failed"),
    )
    def test_benchmark_failure_has_no_scripted_replacement(self, generate):
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            acquire_articraft_hero_asset("hinged_access_door", self.root)
        self.assertTrue(generate.call_args.kwargs["force_regenerate"])
        self.assertEqual(list(self.root.iterdir()), [])

    @patch(
        "scenesmith.agent_utils.articulated_retrieval_server.retrieval.get_text_embedding"
    )
    def test_overlapping_ids_filtered_before_ranking(self, embed):
        embed.return_value = np.array([1.0, 0.0])
        for name, vector in (("artvip", [1.0, 0.0]), ("partnet_mobility", [0.0, 1.0])):
            folder = self.root / name
            folder.mkdir()
            source = self.manager.articulated.sources[name]
            source.data_path = source.embeddings_path = str(folder)
            np.save(folder / "clip_embeddings.npy", [vector])
            (folder / "embedding_index.yaml").write_text('["7"]')
            (folder / "metadata_index.yaml").write_text(
                json.dumps(
                    {
                        "7": {
                            "bounding_box_min": [0] * 3,
                            "bounding_box_max": [1] * 3,
                            "sdf_path": str(self._candidate(name).sdf_path),
                        }
                    }
                )
            )
        cfg = ArticulatedConfig.from_config(self.manager.articulated)
        cfg.use_top_k = 1
        retriever = ArticulatedRetriever(cfg)
        self.assertTrue(retriever.initialize())
        for sources, expected in (
            (None, "artvip"),
            (["partnet_mobility"], "partnet_mobility"),
        ):
            result = retriever.retrieve("cabinet", "FURNITURE", sources=sources)
            self.assertEqual(
                [(r.source, r.object_id) for r in result], [(expected, "7")]
            )
