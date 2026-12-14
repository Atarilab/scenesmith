"""Run Fast-SAM3D under Slurm through an existing SSH multiplex socket."""

import base64
import io
import logging
import os
import re
import shlex
import subprocess
import tarfile

from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from PIL import Image

logger = logging.getLogger(__name__)


def existing_master(host: str, control_path: str | None) -> list[str]:
    """Fail closed even if the SSH master disappears between check and use."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("Invalid SSH host")
    if control_path:
        path = Path(control_path).expanduser()
    else:
        hostname = host.split("@")[-1]
        paths = [
            p
            for p in Path("/tmp").glob(f"ssh_cm_*@{hostname}*:22")
            if p.is_socket()
            and p.stat().st_uid == os.getuid()
            and p.name.split("@")[-1].split(":")[0].split(".")[0] == hostname
        ]
        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one open SSH control socket for {host}. "
                "Set SCENESMITH_SSH_CONTROL_PATH to the existing socket."
            )
        path = paths[0]
    if not path.is_socket() or path.stat().st_uid != os.getuid():
        raise RuntimeError(f"No owned SSH control socket at {path}")
    ssh = [
        "ssh",
        "-T",
        "-S",
        str(path.resolve()),
        "-o",
        "ControlMaster=no",
        "-o",
        "ProxyCommand=false",
        "-o",
        "BatchMode=yes",
    ]
    subprocess.run([*ssh, "-O", "check", host], check=True, timeout=10)
    return [*ssh, host]


def _bundle() -> bytes:
    """Stage only the inference sources and Fast-SAM3D configuration."""
    here = Path(__file__).resolve().parent
    repo = here.parents[2] / "external" / "Fast-SAM3D"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name in ("slurm_worker.py", "sam3d_reconstruction.py"):
            archive.add(here / name, arcname=name)
        for directory in (
            "sam3d_objects",
            "fft",
            "faster_utils_slat",
            "faster_utils_ss",
            "taylor_utils_slat",
            "taylor_utils_ss",
            "token_slat",
            "patching",
        ):
            for source in sorted((repo / directory).rglob("*.py")):
                archive.add(source, arcname=source.relative_to(repo.parent))
        for stage in ("ss", "slat"):
            source = repo / "checkpoints" / "hf" / f"{stage}_generator_faster.yaml"
            archive.add(source, arcname=source.relative_to(repo.parent))
    return buf.getvalue()


def _launch_command(cfg: dict, size: int) -> str:
    # Run paths relative to the remote home. Only the server config controls
    # SSH and Slurm arguments, never a request from a geometry client.
    resources = shlex.join(
        [
            "srun",
            "--nodes=1",
            "--ntasks=1",
            "--gres=gpu:1",
            "--job-name=scenesmith",
            f"--partition={cfg['partition']}",
            f"--time={int(cfg['minutes'])}",
            f"--mem={int(cfg['memory_gb'])}G",
            f"--cpus-per-task={int(cfg['cpus'])}",
        ]
    )
    return "bash -c " + shlex.quote(
        f"""
set -eo pipefail
cd "$HOME"
source {shlex.quote(cfg['conda_init'])}
conda activate {shlex.quote(cfg['environment'])}
checkpoint=$(realpath -e {shlex.quote(cfg['checkpoint'])})
extra={shlex.quote(cfg.get('extra_packages') or '')}
if [[ -n "$extra" ]]; then export PYTHONPATH="$(realpath -e "$extra")"; fi
export CUDA_HOME="$CONDA_PREFIX" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${{LD_LIBRARY_PATH:-}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAX_JOBS={int(cfg['cpus'])}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS={int(cfg['cpus'])}
work=$(mktemp -d "$HOME/.scenesmith.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
head -c {size} | tar xzf -
{resources} python -Bu slurm_worker.py "$checkpoint"
"""
    )


class SlurmReconstruction:
    """One lazy Slurm allocation per GPU worker, reused across sequential requests."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.process = None

    def _start(self) -> None:
        ssh = existing_master(self.cfg["host"], self.cfg.get("control_path"))
        bundle = _bundle()
        command = _launch_command(self.cfg, len(bundle))
        logger.info("Starting Fast-SAM3D on %s using the open master", self.cfg["host"])
        self.process = subprocess.Popen(
            [*ssh, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.responses = Queue()
        Thread(
            target=self._read, args=(self.process.stdout, self.responses), daemon=True
        ).start()
        self.process.stdin.write(bundle)
        self.process.stdin.flush()
        if self._receive() != b"READY":
            raise RuntimeError("Invalid Fast-SAM3D worker handshake")

    @staticmethod
    def _read(pipe, responses: Queue) -> None:
        try:
            for line in pipe:
                if line.startswith((b"GLB ", b"ERROR ", b"READY")):
                    responses.put(line.strip())
                else:
                    logger.info(
                        "Slurm: %s", line[:500].decode(errors="replace").strip()
                    )
        finally:
            responses.put(None)

    def _receive(self) -> bytes:
        try:
            line = self.responses.get(timeout=self.cfg.get("timeout_s", 2400))
        except Empty as exc:
            raise TimeoutError("Slurm reconstruction timed out") from exc
        if line is None:
            raise RuntimeError("Slurm worker exited. Check SSH, Slurm and model logs.")
        return line

    def reconstruct(self, image: Image.Image, mask, output_path: Path) -> None:
        rgba = image.convert("RGBA")
        rgba.putalpha(Image.fromarray(mask.astype("uint8") * 255))
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self._start()
            self.process.stdin.write(base64.b64encode(buf.getvalue()) + b"\n")
            self.process.stdin.flush()
            kind, payload = self._receive().split(b" ", 1)
            data = base64.b64decode(payload, validate=True)
            if kind == b"ERROR":
                raise RuntimeError(data.decode(errors="replace"))
            if (
                kind != b"GLB"
                or data[:4] != b"glTF"
                or int.from_bytes(data[8:12], "little") != len(data)
            ):
                raise ValueError("Slurm worker returned an invalid GLB")
            output_path.write_bytes(data)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        process, self.process = self.process, None
        if process is not None:
            try:
                process.stdin.close()
                process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.terminate()
                process.wait(timeout=3)
            finally:
                process.stdout.close()
