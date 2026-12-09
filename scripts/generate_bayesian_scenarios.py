#!/usr/bin/env python3
"""Generate 5 Agentic Bayesian World-Belief Scenarios with Articraft + SceneSmith.

Each scenario builds articulated hero mechanisms via Articraft (no pre-existing
articulated datasets), materializes 3 visually-identical latent physical/causal
worlds, validates every world in MuJoCo + Isaac Lab USD + Unitree G1 standing
stability, renders Cycles OptiX photoreal views, and emits ``bayesian_task.json``
+ ``planning_manifest.json``.

Example usage:
    python scripts/generate_bayesian_scenarios.py \\
        --output-dir outputs/bayesian_scenarios \\
        --articraft-provider claude-code \\
        --articraft-model claude-opus-5-5 \\
        --photoreal-samples 64
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scenesmith.agent_utils.articraft_bridge import ArticraftConfig
from scenesmith.robot_planning.bayesian_scenarios import (
    ALL_SCENARIO_IDS,
    generate_all_bayesian_scenarios,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 5 Agentic Bayesian World-Belief benchmark scenarios."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/bayesian_scenarios"),
        help="Destination directory for generated scenarios and benchmark_index.json",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        choices=ALL_SCENARIO_IDS,
        help=f"Subset of scenarios to build (default: all 5: {ALL_SCENARIO_IDS})",
    )
    parser.add_argument(
        "--articraft-dir",
        type=str,
        default=None,
        help="Path to Articraft repository (default: auto-detected)",
    )
    parser.add_argument(
        "--articraft-provider",
        type=str,
        default="claude-code",
        help="Articraft LLM provider (e.g. claude-code, anthropic, gemini, codex)",
    )
    parser.add_argument(
        "--articraft-model",
        type=str,
        default="claude-opus-5-5",
        help="Articraft model name (default: claude-opus-5-5)",
    )
    parser.add_argument(
        "--articraft-effort",
        type=str,
        default="medium",
        choices=("low", "medium", "high", "max"),
        help="Articraft reasoning effort level (default: medium)",
    )
    parser.add_argument(
        "--articraft-timeout-s",
        type=float,
        default=900.0,
        help="Per-asset Articraft generation timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--articraft-cache-dir",
        type=str,
        default="data/articraft_cache",
        help="Persistent cache directory for compiled Articraft canonical SDFs",
    )
    parser.add_argument(
        "--fast-sdk-only",
        action="store_true",
        help="Compile Articraft build123d SDK templates directly without LLM calls (for fast CI/testing)",
    )
    parser.add_argument(
        "--num-latent-worlds",
        type=int,
        default=3,
        help="Number of visually-identical latent worlds per scenario (1..3, default: 3)",
    )
    parser.add_argument(
        "--no-g1-preview",
        action="store_true",
        help="Skip building scene_with_g1.xml and running Unitree G1 standing verification",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip Cycles OptiX photoreal Blender assembly and rendering",
    )
    parser.add_argument(
        "--render-all-worlds",
        action="store_true",
        help="Render photoreal views for every latent world instead of world_0 only",
    )
    parser.add_argument(
        "--photoreal-samples",
        type=int,
        default=64,
        help="Cycles render samples per preview image (default: 64)",
    )
    parser.add_argument(
        "--no-usd",
        action="store_true",
        help="Skip Isaac Lab OpenUSD export and validation",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose INFO/DEBUG logging",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    articraft_cfg = ArticraftConfig(
        articraft_dir=args.articraft_dir,
        provider=args.articraft_provider,
        model=args.articraft_model,
        effort=args.articraft_effort,
        timeout_s=args.articraft_timeout_s,
        cache_dir=args.articraft_cache_dir,
    )

    index = generate_all_bayesian_scenarios(
        output_root=args.output_dir,
        scenario_ids=args.scenarios,
        articraft_cfg=articraft_cfg,
        fast_sdk_only=args.fast_sdk_only,
        num_latent_worlds=args.num_latent_worlds,
        include_g1_preview=not args.no_g1_preview,
        render_photoreal=not args.no_render,
        render_all_worlds=args.render_all_worlds,
        photoreal_samples=args.photoreal_samples,
        export_usd=not args.no_usd,
    )

    print(json.dumps(index, indent=2))
    return 0 if index.get("all_passed", False) else 1


if __name__ == "__main__":
    sys.exit(main())
