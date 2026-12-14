from __future__ import annotations

# Configure CUDA environment BEFORE any CUDA-dependent imports.
# This is required for nvdiffrast JIT compilation used by SAM 3D Objects.
# Must be called before importing torch to ensure environment is set up.
from scenesmith.agent_utils.geometry_generation_server.cuda_env_setup import (
    ensure_cuda_env,
)

ensure_cuda_env()

# Now safe to import CUDA-dependent code.
import gc
import logging
import threading
import time

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from PIL import Image
from scipy import ndimage

from scenesmith.agent_utils.mesh_utils import load_mesh_as_trimesh

from .sam3d_reconstruction import generate_3d_from_mask, load_reconstruction

console_logger = logging.getLogger(__name__)


class SAM3DPipelineManager:
    """Singleton manager for SAM3D generation pipelines to avoid repeated
    initialization.
    """

    _instance: SAM3DPipelineManager | None = None
    _sam3_model: Any | None = None
    _sam3d_pipeline: Any | None = None
    _current_config: dict | None = None
    _initialization_lock = threading.Lock()

    def __new__(cls) -> SAM3DPipelineManager:
        """Ensure singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_pipelines(
        cls, sam3_checkpoint: Path, sam3d_checkpoint: Path, *, accelerated: bool = False
    ) -> tuple[Any, Any]:
        """Get or create SAM3D pipeline instances.

        Args:
            sam3_checkpoint: Path to SAM3 model checkpoint.
            sam3d_checkpoint: Path to SAM 3D Objects model checkpoint.
            accelerated: Use Fast-SAM3D reconstruction.

        Returns:
            Tuple of (sam3_model, sam3d_pipeline).
        """
        config = {
            "sam3_checkpoint": str(sam3_checkpoint),
            "sam3d_checkpoint": str(sam3d_checkpoint),
            "accelerated": accelerated,
        }

        with cls._initialization_lock:
            if cls._sam3_model is None or cls._current_config != config:
                console_logger.info("Initializing SAM3D pipelines...")
                cls._initialize_pipelines(
                    sam3_checkpoint=sam3_checkpoint,
                    sam3d_checkpoint=sam3d_checkpoint,
                    accelerated=accelerated,
                )
                cls._current_config = config

        return cls._sam3_model, cls._sam3d_pipeline

    @classmethod
    def _initialize_pipelines(
        cls, sam3_checkpoint: Path, sam3d_checkpoint: Path, *, accelerated: bool = False
    ) -> None:
        """Initialize all SAM3D pipelines.

        Args:
            sam3_checkpoint: Path to SAM3 model checkpoint.
            sam3d_checkpoint: Path to SAM 3D Objects model checkpoint.
        """

        if cls._sam3_model is not None:
            cls._cleanup_existing_pipelines()
        cls._sam3_model = load_segmentation(sam3_checkpoint)
        cls._sam3d_pipeline = load_reconstruction(
            Path(__file__).resolve().parents[3] / "external",
            sam3d_checkpoint,
            accelerated=accelerated,
        )

    @classmethod
    def _cleanup_existing_pipelines(cls) -> None:
        """Clean up existing pipeline instances."""
        cls._sam3_model = None
        cls._sam3d_pipeline = None

        # Force garbage collection and clear CUDA cache.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def _pre_init_nvdiffrast(cls) -> None:
        """Pre-initialize nvdiffrast CUDA context before Warp.

        This MUST be called before any code that imports Warp (e.g., gsplat
        rendering). Warp's CUDA mempool initialization conflicts with nvdiffrast
        if nvdiffrast is initialized after Warp. Pre-initializing nvdiffrast
        ensures its CUDA context is created first, allowing both libraries to
        coexist.

        This follows the initialization pattern from the working demo_text_to_3d.py
        which implicitly initializes nvdiffrast before Warp through import order.
        """
        try:
            import utils3d.torch

            # Create a dummy RastContext to trigger nvdiffrast CUDA initialization.
            # This initializes nvdiffrast's CUDA backend before Warp gets a chance
            # to set up its mempool.
            console_logger.info("Pre-initializing nvdiffrast CUDA context...")
            dummy_ctx = utils3d.torch.RastContext(backend="cuda")
            del dummy_ctx
            console_logger.info("nvdiffrast CUDA context initialized successfully")

        except ImportError:
            console_logger.warning(
                "Could not pre-initialize nvdiffrast - utils3d not available"
            )
        except Exception as e:
            console_logger.warning(f"nvdiffrast pre-initialization failed: {e}")

    @classmethod
    def reset_pipelines(cls) -> None:
        """Clear all SAM3D pipelines and free GPU memory.

        Call this when you're done with asset generation to free up VRAM.
        The next call to get_pipelines() will reinitialize everything.
        """
        if cls._sam3_model is not None:
            console_logger.info("Clearing SAM3D pipelines and freeing GPU memory...")
            cls._cleanup_existing_pipelines()

            cls._sam3_model = None
            cls._sam3d_pipeline = None
            cls._current_config = None

            console_logger.info("SAM3D pipelines cleared successfully")

    @classmethod
    def are_pipelines_loaded(cls) -> bool:
        """Check if pipelines are currently loaded."""
        return cls._sam3_model is not None


def load_segmentation(checkpoint: Path) -> Any:
    """Initialize just the foreground segmenter on this worker's GPU."""
    import sys

    sam3_path = Path(__file__).resolve().parents[3] / "external" / "SAM3"
    if str(sam3_path) not in sys.path:
        sys.path.insert(0, str(sam3_path))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    return Sam3Processor(
        build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False)
    )


def generate_mask(
    image: Image.Image,
    sam3_processor: Any,
    mode: Literal["foreground", "object_description"],
    object_description: str | None = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """Generate segmentation mask using SAM3.

    Args:
        image: Input image (PIL Image).
        sam3_processor: SAM3 processor instance (Sam3Processor).
        mode: Segmentation mode.
            - "foreground": Detect background and invert.
            - "object_description": Use the object description that generated the
              image. This provides semantic context about what object to segment.
        object_description: Object description for segmentation (required if
            mode="object_description"). Uses the same description that was used
            to generate the image for better segmentation accuracy.
        threshold: Confidence threshold for mask generation.

    Returns:
        Binary mask as numpy array (H, W) with values in {0, 1}.
    """
    if mode == "object_description" and object_description is None:
        raise ValueError(
            "object_description is required when mode='object_description'"
        )

    if mode == "object_description":
        mask = _predict_mask(image, sam3_processor, object_description, threshold)
        if mask is None:
            raise ValueError(
                f"No instances detected with prompt '{object_description}'"
            )
        return mask.astype(np.uint8)

    # A thin border artifact can join a subject near the image edge. Retry
    # with a margin if removing edge components leaves only speckles.
    for margin in (0, max(1, round(0.08 * min(image.size)))):
        padded = image
        if margin:
            pixels = np.pad(
                np.asarray(image),
                ((margin, margin), (margin, margin), (0, 0)),
                mode="edge",
            )
            padded = Image.fromarray(pixels)
        background = _predict_mask(padded, sam3_processor, "background", threshold)
        if background is None:
            continue
        # Keep only foreground components enclosed by detected background.
        foreground = ndimage.binary_fill_holes(background) & ~background
        if margin:
            foreground = foreground[margin:-margin, margin:-margin]
        if foreground.size and foreground.mean() >= 0.001:
            return foreground.astype(np.uint8)
    raise ValueError("SAM3 found no usable foreground, including with padding")


def _predict_mask(image, sam3_processor, prompt, threshold) -> np.ndarray | None:
    """Return the highest-confidence SAM3 detection as a boolean array."""
    inference_state = sam3_processor.set_text_prompt(
        state=sam3_processor.set_image(image), prompt=prompt
    )
    masks = inference_state["masks"]
    scores = inference_state["scores"]

    # Convert tensors to numpy (move from GPU to CPU if needed).
    if torch.is_tensor(scores):
        # CUDA autocast can produce bfloat16 scores, which NumPy cannot read.
        if scores.dtype == torch.bfloat16:
            scores = scores.float()
        scores = scores.cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.cpu().numpy()

    if len(scores) == 0:
        return None

    mask = masks[np.argmax(scores)]
    while mask.ndim > 2:
        mask = np.squeeze(mask, axis=0)
    return mask > threshold


def generate_with_sam3d(
    image_path: Path,
    output_path: Path,
    sam3_checkpoint: Path,
    sam3d_checkpoint: Path,
    mode: Literal["foreground", "object_description"] = "foreground",
    object_description: str | None = None,
    threshold: float = 0.5,
    debug_folder: Path | None = None,
    use_pipeline_caching: bool = True,
    *,
    accelerated: bool = False,
    remote=None,
) -> None:
    """Generate 3D geometry from a 2D image using SAM3D pipeline.

    Args:
        image_path: Path to the input image file.
        output_path: Path where the generated 3D mesh will be saved.
        sam3_checkpoint: Path to SAM3 model checkpoint.
        sam3d_checkpoint: Path to SAM 3D Objects model checkpoint.
        mode: Segmentation mode.
            - "foreground": Automatic foreground detection (default).
            - "object_description": Use the object description that generated
              the image for semantic-aware segmentation.
        object_description: Object description used to generate the image
            (required if mode="object_description"). Provides semantic context
            for better segmentation accuracy.
        threshold: Confidence threshold for mask generation.
        debug_folder: Path to folder where debug images will be saved. If None, no
            debug images will be saved. Must exist.
        use_pipeline_caching: Whether to cache pipelines for faster subsequent
            generations.
        accelerated: Use Fast-SAM3D reconstruction.

    Raises:
        RuntimeError: If CUDA is not available (required for SAM3D).
    """
    # Verify CUDA is available before attempting SAM3D generation.
    from .cuda_env_setup import ensure_cuda_env

    if remote is None and not ensure_cuda_env():
        raise RuntimeError(
            "SAM3D requires CUDA 12.x for nvdiffrast JIT compilation. "
            "Please install CUDA toolkit or set CUDA_HOME environment variable."
        )

    start_time = time.time()

    if remote is None:
        sam3_processor, sam3d_pipeline = SAM3DPipelineManager.get_pipelines(
            sam3_checkpoint=sam3_checkpoint,
            sam3d_checkpoint=sam3d_checkpoint,
            accelerated=accelerated,
        )
    else:
        if not accelerated:
            raise ValueError("Remote reconstruction requires Fast-SAM3D")
        sam3_processor = load_segmentation(sam3_checkpoint)

    # Load image.
    image = Image.open(image_path).convert("RGB")

    # Generate mask.
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=remote is not None),
    ):
        mask = generate_mask(
            image=image,
            sam3_processor=sam3_processor,
            mode=mode,
            object_description=object_description,
            threshold=threshold,
        )

    if any(np.count_nonzero(mask.any(axis=axis)) < 2 for axis in (0, 1)):
        raise ValueError("SAM3 mask needs at least two occupied rows and columns")

    if debug_folder:
        # Save mask visualization.
        mask_vis = Image.fromarray((mask * 255).astype(np.uint8))
        mask_vis.save(debug_folder / f"{image_path.stem}_mask.png")

        # Save masked image.
        image_np = np.array(image)
        masked_image_np = image_np.copy()
        masked_image_np[mask == 0] = 0
        masked_image = Image.fromarray(masked_image_np)
        masked_image.save(debug_folder / f"{image_path.stem}_masked.png")

    # Generate 3D mesh.
    if remote is None:
        generate_3d_from_mask(
            image=image,
            mask=mask,
            sam3d_pipeline=sam3d_pipeline,
            output_path=output_path,
            accelerated=accelerated,
        )
    else:
        # Leave room for Blender while the cluster computes the mesh.
        del sam3_processor
        gc.collect()
        torch.cuda.empty_cache()
        remote.reconstruct(image, mask, output_path)

    # Validate output mesh file.
    if not output_path.exists():
        raise RuntimeError(f"SAM3D mesh export failed: {output_path} does not exist")

    if output_path.stat().st_size == 0:
        raise RuntimeError(f"SAM3D mesh export failed: {output_path} is empty")

    # Verify the file is a valid GLB by attempting to load it.
    # Use load_mesh_as_trimesh which properly handles Scene objects (GLB files
    # with multiple meshes) by extracting and merging all mesh components.
    try:
        mesh = load_mesh_as_trimesh(output_path)
        console_logger.debug(
            f"Validated SAM3D output: {len(mesh.vertices)} vertices, "
            f"{len(mesh.faces)} faces"
        )
    except ValueError as e:
        raise RuntimeError(
            f"SAM3D mesh export failed: {output_path} is not a valid GLB file: {e}"
        ) from e

    # Clean up pipelines if caching is disabled.
    if not use_pipeline_caching:
        SAM3DPipelineManager.reset_pipelines()

    end_time = time.time()
    console_logger.info(
        f"Generated geometry from {image_path} using SAM3D "
        f"in {end_time - start_time:.2f} seconds."
    )
