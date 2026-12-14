"""Shared inference for masked images. Runs independently of SAM3 and Blender."""

from __future__ import annotations

import logging
import os
import sys
import time

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from PIL import Image

console_logger = logging.getLogger(__name__)


def _configure_fast_sam3d() -> None:
    """Make the pinned Fast-SAM3D fork usable outside its authors' environment."""
    from sam3d_objects.model.backbone.dit.embedder import dino
    from sam3d_objects.model.backbone.generator.flow_matching import solver

    # The fork imports this missing solver from an unused comparison baseline.
    if not hasattr(solver, "Euler_easy_ss"):

        class EulerEasySS(solver.ODESolver):
            def __init__(self, *args, **kwargs):
                raise NotImplementedError(
                    "The Fast-SAM3D comparison solver is unavailable"
                )

        solver.Euler_easy_ss = EulerEasySS

    original_init = dino.Dino.__init__
    if getattr(original_init, "_scenesmith_dino_defaults", False):
        return

    def init_with_public_dino(self, *args, **kwargs):
        if len(args) < 2:
            kwargs.setdefault("repo_or_dir", "facebookresearch/dinov2:main")
        if len(args) < 4:
            kwargs.setdefault("source", "github")
        original_init(self, *args, **kwargs)

    init_with_public_dino._scenesmith_dino_defaults = True
    dino.Dino.__init__ = init_with_public_dino

    from fft.fft3d import analyze_voxel_frequency, package_to_tensor
    from sam3d_objects.pipeline import inference_pipeline

    def score_voxels(values, *, filter_radius=8, **_):
        spatial, frequency = analyze_voxel_frequency(values, filter_radius)
        return package_to_tensor(spatial), frequency["hfer"]

    # The upstream helper writes every worker's plots to the same filenames.
    inference_pipeline.process_and_visualize = score_voxels


def _patch_gsplat_backend() -> None:
    """Monkey-patch SAM3D render_utils to use gsplat backend.

    The SAM3D code defaults to "inria" backend for Gaussian rendering, which
    requires the diff_gaussian_rasterization package (not available on PyPI,
    must be built from source). We have gsplat installed instead, so we patch
    render_multiview to pass backend="gsplat" to render_frames.

    This patch only affects render_multiview which is called during texture
    baking. It wraps the original function to inject the backend option.
    """
    try:
        from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

        # Check if already patched.
        if hasattr(render_utils, "_original_render_multiview"):
            console_logger.debug("render_utils already patched for gsplat backend")
            return

        # Store original function.
        original_render_multiview = render_utils.render_multiview

        def patched_render_multiview(sample, resolution=512, nviews=30):
            """Patched render_multiview that uses gsplat backend."""
            r = 2
            fov = 40
            cams = [
                render_utils.sphere_hammersley_sequence(i, nviews)
                for i in range(nviews)
            ]
            yaws = [cam[0] for cam in cams]
            pitchs = [cam[1] for cam in cams]
            extrinsics, intrinsics = (
                render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
                    yaws, pitchs, r, fov
                )
            )
            # Use gsplat backend instead of default inria.
            res = render_utils.render_frames(
                sample,
                extrinsics,
                intrinsics,
                {
                    "resolution": resolution,
                    "bg_color": (0, 0, 0),
                    "backend": "gsplat",
                },
            )
            return res["color"], extrinsics, intrinsics

        # Apply patch.
        render_utils._original_render_multiview = original_render_multiview
        render_utils.render_multiview = patched_render_multiview
        # The postprocessor may have imported the original function by name.
        from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils

        postprocessing_utils.render_multiview = patched_render_multiview

        console_logger.info(
            "Patched render_utils.render_multiview to use gsplat backend"
        )

    except ImportError:
        console_logger.warning(
            "Could not patch render_utils - SAM3D modules not yet imported"
        )


def load_reconstruction(
    repositories: Path, sam3d_checkpoint: Path, *, accelerated: bool
) -> Any:
    """Load one reconstruction model from the selected checkout and checkpoints."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    os.environ["LIDRA_SKIP_INIT"] = "1"
    # Both repositories export the same sam3d_objects package.
    repository = "Fast-SAM3D" if accelerated else "sam-3d-objects"
    sam3d_path = (repositories / repository).resolve()
    if accelerated and not (sam3d_path / "faster_utils_ss").is_dir():
        raise ImportError(
            f"Fast-SAM3D is missing at {sam3d_path}. "
            "See the Fast-SAM3D setup in README.md."
        )
    loaded_package = sys.modules.get("sam3d_objects")
    loaded_file = getattr(loaded_package, "__file__", None)
    if loaded_file:
        fast_path = (repositories / "Fast-SAM3D").resolve()
        loaded_fast = Path(loaded_file).resolve().is_relative_to(fast_path)
        if loaded_fast != accelerated:
            raise RuntimeError(
                "SAM3D and Fast-SAM3D cannot share a GPU worker. "
                "Use the same acceleration setting for all agents."
            )
    if str(sam3d_path) not in sys.path:
        sys.path.insert(0, str(sam3d_path))
    console_logger.debug(f"Added SAM3D path: {sam3d_path}")

    if accelerated:
        _configure_fast_sam3d()
    _patch_gsplat_backend()
    # Initialize SAM 3D Objects pipeline from Hydra config.
    console_logger.debug(f"Loading SAM 3D Objects from {sam3d_checkpoint}")

    # Load the pipeline config.
    checkpoint_dir = Path(sam3d_checkpoint).resolve().parent
    console_logger.debug(f"Loading config from {sam3d_checkpoint}")
    config = OmegaConf.load(sam3d_checkpoint)
    console_logger.debug("Config loaded")

    # Disable model compilation to avoid warmup bug (missing run_layout_model
    # method). This follows the official demo.py pattern.
    config.compile_model = False

    # Use nvdiffrast rendering engine for full quality (matches demo_text_to_3d.py).
    # Pre-initializing nvdiffrast before Warp (via _pre_init_nvdiffrast) ensures
    # CUDA context compatibility between the two libraries.
    config.rendering_engine = "nvdiffrast"
    if accelerated:
        fast_configs = sam3d_path / "checkpoints" / "hf"
        config.ss_generator_config_path = str(fast_configs / "ss_generator_faster.yaml")
        config.slat_generator_config_path = str(
            fast_configs / "slat_generator_faster.yaml"
        )

    # Update paths to be absolute from checkpoint directory.
    for key in config.keys():
        if key.endswith(("_path", "_ckpt_path", "_config_path")):
            if config[key] and not Path(config[key]).is_absolute():
                config[key] = str(checkpoint_dir / config[key])
    console_logger.debug("Config paths updated")

    # Use Hydra to instantiate the entire pipeline with all nested configs.
    # This properly handles depth_model, preprocessors, and other nested components.
    console_logger.debug("Instantiating SAM3D pipeline (this may take a while)...")
    instantiate_start = time.time()
    pipeline = instantiate(config)
    if accelerated:
        # Match the parameters used by the upstream single-object example.
        pipeline.ss_params = {
            "ss_faster_stride": 3,
            "ss_warmup": 2,
            "ss_order": 1,
            "ss_momentum_beta": 0.5,
        }
        pipeline.slat_params = {
            "slat_thresh": 1.5,
            "slat_warmup": 3,
            "slat_token_ratio": 0.1,
        }
        pipeline.mesh_params = {
            "mesh_spectral_threshold_low": 0.5,
            "mesh_spectral_threshold_high": 0.7,
        }
        pipeline.enable_mesh = True
    console_logger.debug(
        f"SAM3D pipeline instantiated in {time.time() - instantiate_start:.2f}s"
    )

    return pipeline


def generate_3d_from_mask(
    image: Image.Image,
    mask: np.ndarray,
    sam3d_pipeline: Any,
    output_path: Path,
    *,
    accelerated: bool = False,
) -> None:
    """Generate 3D mesh from image and mask using SAM 3D Objects.

    Args:
        image: Input image (PIL Image).
        mask: Binary segmentation mask (H, W) with values in {0, 1}.
        sam3d_pipeline: SAM 3D Objects pipeline instance.
        output_path: Path where the generated 3D mesh will be saved.
        accelerated: Compute the per-object spectrum for Fast-SAM3D.
    """
    # Convert image to numpy array (H, W, 3).
    image_np = np.array(image)

    # Convert mask to uint8 with values 0-255.
    mask_uint8 = (mask * 255).astype(np.uint8)

    # Merge mask into RGBA image (H, W, 4).
    # Mask becomes the alpha channel (0=transparent/background, 255=opaque/foreground).
    rgba_image = np.concatenate([image_np, mask_uint8[..., None]], axis=-1)

    if accelerated:
        from fft.fft2d import calculate_hfer_robust

        # Fast-SAM3D uses the foreground mask spectrum to set mesh aggregation.
        with TemporaryDirectory() as directory:
            # Use an uncompressed image so OpenCV can preserve alpha without libpng.
            crop_path = Path(directory) / "masked_object.tiff"
            Image.fromarray(rgba_image).save(crop_path)
            sam3d_pipeline.hfer_2d = float(calculate_hfer_robust(str(crop_path)))

    # Generate 3D mesh using SAM 3D Objects pipeline.
    # Pass RGBA image with mask=None (mask is in alpha channel).
    output = sam3d_pipeline.run(
        rgba_image,
        mask=None,
        with_mesh_postprocess=True,
        with_texture_baking=True,
        with_layout_postprocess=True,
        use_vertex_color=False,  # Use UV-mapped textures from texture baking
    )

    # Export GLB mesh.
    output["glb"].export(str(output_path))
