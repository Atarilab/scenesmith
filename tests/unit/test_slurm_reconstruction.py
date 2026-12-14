"""Offline checks for the split SAM3 and Fast-SAM3D backend."""

import base64
import io
import socket
import subprocess
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

import bpy  # noqa: F401
import numpy as np
from PIL import Image

from scenesmith.agent_utils.geometry_generation_server import slurm
from scenesmith.agent_utils.geometry_generation_server.gpu_worker import (
    _process_request,
)
from scenesmith.agent_utils.geometry_generation_server import server_manager


class TestSlurmReconstruction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "control"

    @patch.object(subprocess, "run")
    def test_missing_master_never_attempts_login(self, run):
        with self.assertRaises(RuntimeError):
            slurm.existing_master("node", str(self.path))
        run.assert_not_called()

    @patch.object(subprocess, "run")
    def test_master_is_required_at_connection_time(self, run):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(self.path))
            ssh = slurm.existing_master("node", str(self.path))
            self.assertIn("ProxyCommand=false", ssh)
            self.assertIn("ControlMaster=no", ssh)
            self.assertIn("BatchMode=yes", ssh)
            self.assertEqual(run.call_args.args[0], ssh[:-1] + ["-O", "check", "node"])
            run.side_effect = subprocess.CalledProcessError(255, "ssh")
            with self.assertRaises(subprocess.CalledProcessError):
                slurm.existing_master("node", str(self.path))
            self.assertEqual(run.call_count, 2)

    def test_streams_mask_and_reuses_allocation(self):
        worker = slurm.SlurmReconstruction({})
        fake = Mock(stdin=io.BytesIO())
        fake.poll.return_value = None
        worker._start = Mock(side_effect=lambda: setattr(worker, "process", fake))
        glb = b"glTF" + (2).to_bytes(4, "little") + (12).to_bytes(4, "little")
        worker._receive = Mock(return_value=b"GLB " + base64.b64encode(glb))
        mask = np.array([[1, 0]], dtype=np.uint8)
        out = self.root / "test.glb"
        for _ in range(2):
            worker.reconstruct(Image.new("RGB", (2, 1)), mask, out)
        worker._start.assert_called_once()
        rgba = Image.open(
            io.BytesIO(base64.b64decode(fake.stdin.getvalue().splitlines()[0]))
        )
        np.testing.assert_array_equal(np.asarray(rgba)[:, :, 3], mask * 255)
        self.assertEqual(out.read_bytes(), glb)
        worker.close()
        fake.wait.assert_called_once()

    def test_truncated_result_is_not_written(self):
        worker = slurm.SlurmReconstruction({})
        worker.process = Mock(stdin=io.BytesIO())
        worker.process.poll.return_value = None
        worker._receive = Mock(return_value=b"GLB " + base64.b64encode(b"glTF"))
        out = self.root / "test.glb"
        with self.assertRaisesRegex(ValueError, "invalid GLB"):
            worker.reconstruct(Image.new("RGB", (1, 1)), np.ones((1, 1)), out)
        self.assertFalse(out.exists())

    def test_request_cannot_supply_remote_execution_policy(self):
        request = Mock(
            image_path=str(self.root / "image.png"),
            output_dir=str(self.root),
            output_filename="item.glb",
            debug_folder=None,
            backend="sam3d",
            sam3d_config={"slurm": {"host": "not-selected"}},
        )
        generate = Mock()
        _process_request(request, generate, False)
        self.assertIsNone(generate.call_args.kwargs["remote"])

    def test_server_releases_port_without_werkzeug_shutdown_endpoint(self):
        from flask import Flask

        app = Flask(__name__)
        app.add_url_rule("/health", "health", lambda: "ok")
        app.start_processing = Mock()
        app.stop_processing = Mock()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with patch.object(server_manager, "GeometryGenerationApp", return_value=app):
            for _ in range(2):
                with server_manager.GeometryGenerationServer(port=port) as server:
                    self.assertTrue(server.is_running())
                self.assertFalse(server.is_running())
        self.assertEqual(app.stop_processing.call_count, 2)
