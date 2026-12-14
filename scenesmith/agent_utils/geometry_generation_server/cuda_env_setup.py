"""CUDA environment setup for nvdiffrast JIT compilation.

This module MUST be imported before any code that uses nvdiffrast or
SAM 3D Objects. It configures environment variables needed for PyTorch
JIT compilation of CUDA kernels.

Usage:
    # At the top of any module that uses SAM3D (before other imports)
    from scenesmith.agent_utils.geometry_generation_server import cuda_env_setup
    cuda_env_setup.ensure_cuda_env()
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys

from importlib import metadata
from pathlib import Path

console_logger = logging.getLogger(__name__)

_cuda_env_configured = False


def _torch_cuda_major() -> int:
    """Read PyTorch's CUDA dependency without importing torch in a GPU worker."""
    try:
        requirements = metadata.requires("torch") or []
    except metadata.PackageNotFoundError:
        requirements = []
    for requirement in requirements:
        match = re.match(r"nvidia-cuda-runtime(?:-cu|\s*\(?==)(\d+)", requirement)
        if match:
            return int(match[1])
    # Default used by the project's pinned Linux PyTorch wheel.
    return 12


def _nvcc_version(home: Path) -> tuple[int, int] | None:
    """Return the toolkit version, including for unversioned CUDA symlinks."""
    compiler = home / "bin" / "nvcc"
    if not compiler.is_file():
        return None
    try:
        output = subprocess.check_output(
            [str(compiler), "--version"], text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"release (\d+)\.(\d+)", output)
    return (int(match[1]), int(match[2])) if match else None


def detect_cuda_home() -> Path | None:
    """Honor compatible CUDA_HOME, otherwise use the newest matching toolkit."""
    major = _torch_cuda_major()
    if os.environ.get("CUDA_HOME"):
        override = Path(os.environ["CUDA_HOME"]).expanduser()
        version = _nvcc_version(override)
        if version and version[0] == major:
            return override
        console_logger.info("Ignoring %s, PyTorch needs CUDA %d.x", override, major)

    prefix = Path(sys.prefix)
    candidates = [
        *prefix.glob("cuda-*"),
        prefix / "cuda",
        prefix,
        Path.home() / "miniforge3/envs/sam3d-objects",
        *Path("/usr/local").glob("cuda-*"),
        Path("/usr/local/cuda"),
        Path("/opt/cuda"),
    ]
    compiler = shutil.which("nvcc")
    if compiler:
        candidates.append(Path(compiler).resolve().parent.parent)

    best_home = None
    best_minor = -1
    for home in dict.fromkeys(candidate.resolve() for candidate in candidates):
        version = _nvcc_version(home)
        if version and version[0] == major and version[1] > best_minor:
            best_home, best_minor = home, version[1]
    return best_home


def detect_gpu_compute_capability() -> str | None:
    """Detect GPU compute capability using nvidia-smi.

    Returns:
        Compute capability string (e.g., "8.9"), or None if detection fails.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            # Parse first GPU's compute capability (e.g., "8.9").
            compute_cap = result.stdout.strip().split("\n")[0]
            return compute_cap
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def ensure_cuda_env() -> bool:
    """Ensure CUDA environment variables are configured for JIT compilation.

    This function should be called before importing any nvdiffrast or
    SAM 3D Objects code. It is idempotent - multiple calls are safe.

    CRITICAL: All environment variables MUST be set BEFORE importing warp,
    because warp imports torch internally. If TORCH_CUDA_ARCH_LIST is not
    set before torch initializes, nvdiffrast JIT compilation will fail.

    Sets the following environment variables:
    - CUDA_HOME: Base CUDA installation directory
    - CPATH: CUDA include headers path (for GCC during JIT)
    - PATH: Add CUDA bin directory
    - CUDACXX: Path to nvcc compiler
    - TORCH_CUDA_ARCH_LIST: GPU architecture for compilation

    Then configures Warp to disable CUDA mempool for nvdiffrast compatibility.

    Returns:
        True if CUDA environment was configured successfully, False if CUDA
        is not available. When False, SAM3D features will not work.
    """
    global _cuda_env_configured

    if _cuda_env_configured:
        console_logger.debug("CUDA environment already configured, skipping.")
        return True

    # =========================================================================
    # STEP 1: Set ALL environment variables BEFORE any library imports.
    # This is critical because warp imports torch, and torch reads these
    # environment variables during initialization.
    # =========================================================================

    cuda_home = detect_cuda_home()
    if cuda_home is None:
        console_logger.warning(
            "CUDA installation not found. SAM3D features will be unavailable. "
            "Install CUDA toolkit or set CUDA_HOME to enable SAM3D."
        )
        return False

    cuda_home_str = str(cuda_home)

    # Set CUDA_HOME.
    os.environ["CUDA_HOME"] = cuda_home_str
    console_logger.info(f"Set CUDA_HOME to {cuda_home_str}")

    # Set CPATH for GCC to find headers during JIT compilation.
    # We need multiple paths:
    # 1. CUDA headers from the conda environment or system CUDA
    # 2. Python multiarch headers (required for nvdiffrast JIT compilation)
    #    The system /usr/include/python3.10/pyconfig.h includes
    #    <x86_64-linux-gnu/python3.10/pyconfig.h> which needs the multiarch path.
    cpath_entries = []

    # Add CUDA include path.
    cuda_include = cuda_home / "targets" / "x86_64-linux" / "include"
    if not cuda_include.exists():
        cuda_include = cuda_home / "include"

    if cuda_include.exists():
        cpath_entries.append(str(cuda_include))
    else:
        console_logger.warning(f"CUDA include directory not found at {cuda_include}")

    # Add Python multiarch include path for nvdiffrast JIT compilation.
    # The system /usr/include/python3.10/pyconfig.h includes:
    #   <x86_64-linux-gnu/python3.10/pyconfig.h>
    # We need this header available, BUT we cannot add /usr/include/x86_64-linux-gnu
    # directly to CPATH because it causes glibc header conflicts with conda's sysroot.
    # Solution: Create a minimal directory structure with only the Python header.
    python_multiarch_header = Path(
        "/usr/include/x86_64-linux-gnu/python3.10/pyconfig.h"
    )
    if python_multiarch_header.exists():
        # Create minimal include directory structure.
        multiarch_shim = Path("/tmp/python_multiarch_headers")
        target_dir = multiarch_shim / "x86_64-linux-gnu" / "python3.10"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_link = target_dir / "pyconfig.h"
        if not target_link.exists():
            target_link.symlink_to(python_multiarch_header)
        cpath_entries.append(str(multiarch_shim))
        console_logger.info(f"Created Python multiarch header shim at {multiarch_shim}")

    if cpath_entries:
        os.environ["CPATH"] = ":".join(cpath_entries)
        console_logger.info(f"Set CPATH to {os.environ['CPATH']}")

    # Ensure nvcc is in PATH.
    cuda_bin = cuda_home / "bin"
    nvvm_bin = cuda_home / "nvvm" / "bin"
    # CUDA_HOME/bin may already appear behind a different nvcc on PATH.
    paths = [str(cuda_bin)]
    if nvvm_bin.is_dir():
        paths.append(str(nvvm_bin))
    paths.extend(os.environ.get("PATH", "").split(os.pathsep))
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(paths))

    # Set CUDACXX to force correct nvcc.
    nvcc_path = cuda_bin / "nvcc"
    os.environ["CUDACXX"] = str(nvcc_path)
    console_logger.info(f"Set CUDACXX to {nvcc_path}")

    # Detect and set GPU architecture BEFORE importing torch (via warp).
    # This is critical for nvdiffrast JIT compilation to work correctly.
    compute_cap = detect_gpu_compute_capability()
    if compute_cap:
        os.environ["TORCH_CUDA_ARCH_LIST"] = compute_cap
        console_logger.info(f"Set TORCH_CUDA_ARCH_LIST to {compute_cap}")
    else:
        # Fallback for L40S GPU (common in this environment).
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
        console_logger.warning(
            "Could not detect GPU architecture, using default 8.9 (L40S)"
        )

    # =========================================================================
    # STEP 2: Now that all env vars are set, configure Warp.
    # Warp imports torch internally, so this must happen AFTER env var setup.
    # =========================================================================

    # Disable Warp's CUDA mempool to prevent conflicts with nvdiffrast.
    # When Warp's mempool is enabled, it can interfere with nvdiffrast's CUDA
    # context during texture baking, causing hangs or crashes.
    try:
        import warp as wp

        wp.config.enable_mempools_at_init = False
        wp.init()
        console_logger.info(
            "Initialized Warp with CUDA mempool disabled for nvdiffrast compatibility"
        )
    except ImportError:
        console_logger.debug("Warp not installed - skipping mempool configuration")

    _cuda_env_configured = True
    console_logger.info("CUDA environment configured successfully for nvdiffrast")
    return True


if __name__ == "__main__":
    print(detect_cuda_home() or "")
