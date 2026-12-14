#!/usr/bin/env python3
"""Build pose-locked photorealistic Cycles/AgX Blender scenes from SceneSmith outputs.

Usage:
    python scripts/build_photoreal_blend.py outputs/YYYY-MM-DD/HH-MM-SS/scene_000
    python scripts/build_photoreal_blend.py outputs/.../scene_000 --samples 128 --lighting-preset golden_hour
    python scripts/build_photoreal_blend.py outputs/.../scene_000 --no-render
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scenesmith.photoreal_blender.config import PhotorealBlenderConfig
from scenesmith.photoreal_blender.scene_assembler import build_photoreal_blend_for_scene


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path, help="Scene directory (e.g. scene_000)")
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument("--state-path", type=Path, default=None)
    defaults = PhotorealBlenderConfig()
    parser.add_argument("--samples", type=int, default=defaults.samples)
    parser.add_argument("--width", type=int, default=defaults.preview_resolution[0])
    parser.add_argument("--height", type=int, default=defaults.preview_resolution[1])
    parser.add_argument("--exposure", type=float, default=defaults.exposure)
    parser.add_argument(
        "--noise-threshold", type=float, default=defaults.noise_threshold
    )
    parser.add_argument("--no-denoising", action="store_true")
    parser.add_argument("--no-adaptive-sampling", action="store_true")
    parser.add_argument(
        "--lighting-preset",
        default="auto",
        choices=(
            "auto",
            "daylight_sunny",
            "daylight_overcast",
            "golden_hour",
            "evening_interior",
            "industrial_bright",
            "random",
        ),
    )
    parser.add_argument("--hdri-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ceilings", action="store_true")
    parser.add_argument("--no-baseboards", action="store_true")
    parser.add_argument("--no-material-upgrade", action="store_true")
    parser.add_argument("--no-pack", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)

    cfg = PhotorealBlenderConfig(
        samples=args.samples,
        exposure=args.exposure,
        noise_threshold=args.noise_threshold,
        use_denoising=not args.no_denoising,
        use_adaptive_sampling=not args.no_adaptive_sampling,
        lighting_preset=args.lighting_preset,
        hdri_dir=args.hdri_dir,
        seed=args.seed,
        add_ceilings=not args.no_ceilings,
        add_baseboards=not args.no_baseboards,
        upgrade_materials=not args.no_material_upgrade,
        pack_textures=not args.no_pack,
        render_previews=not args.no_render,
        preview_resolution=[args.width, args.height],
    )

    summary = build_photoreal_blend_for_scene(
        scene_dir=args.scene_dir,
        cfg=cfg,
        output_dir=args.output,
        state_path=args.state_path,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
