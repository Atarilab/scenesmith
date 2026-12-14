"""Compiler discovery must work before importing torch or starting a GPU."""

import os
import unittest

from pathlib import Path
from unittest.mock import patch

from scenesmith.agent_utils.geometry_generation_server import cuda_env_setup as cuda


class TestCudaCompilerDiscovery(unittest.TestCase):
    def test_detect_major_from_torch_dependencies(self):
        for requirement, major in [
            ("nvidia-cuda-runtime-cu12 (==12.4.127)", 12),
            ("nvidia-cuda-runtime==13.0.88", 13),
        ]:
            with (
                self.subTest(requirement=requirement),
                patch.object(cuda.metadata, "requires", return_value=[requirement]),
            ):
                self.assertEqual(cuda._torch_cuda_major(), major)

    def test_override_and_newest_compatible_toolkit(self):
        prefix = Path("/test/venv")
        versions = {
            prefix / "cuda-12.9": (12, 9),
            prefix / "cuda-12.10": (12, 10),
            prefix / "cuda-13.5": (13, 5),
        }
        with (
            patch.object(cuda.sys, "prefix", str(prefix)),
            patch.object(cuda, "_torch_cuda_major", return_value=12),
            patch.object(cuda, "_nvcc_version", side_effect=versions.get),
            patch.object(Path, "glob", return_value=list(versions)),
            patch.dict(os.environ, CUDA_HOME=str(prefix / "cuda-13.5")),
        ):
            self.assertEqual(cuda.detect_cuda_home(), prefix / "cuda-12.10")
            os.environ["CUDA_HOME"] = str(prefix / "cuda-12.9")
            self.assertEqual(cuda.detect_cuda_home(), prefix / "cuda-12.9")

    def test_no_matching_toolkit(self):
        with (
            patch.object(cuda, "_torch_cuda_major", return_value=12),
            patch.object(cuda, "_nvcc_version", return_value=(13, 5)),
        ):
            self.assertIsNone(cuda.detect_cuda_home())
