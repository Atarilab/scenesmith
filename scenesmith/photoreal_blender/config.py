"""Configuration for the photorealistic Blender Cycles/AgX pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PhotorealBlenderConfig:
    """Settings for pose-locked photorealistic Blender assembly & rendering."""

    enabled: bool = True
    engine: str = "CYCLES"
    samples: int = 128
    use_adaptive_sampling: bool = True
    noise_threshold: float = 0.012
    use_denoising: bool = True
    color_transform: str = "AgX"
    color_look: str = "AgX - Medium High Contrast"
    exposure: float = 0.0
    lighting_preset: str = (
        "auto"  # auto | daylight_sunny | daylight_overcast | golden_hour | evening_interior | industrial_bright | random
    )
    hdri_dir: str | None = None
    seed: int = 42
    add_ceilings: bool = True
    add_baseboards: bool = True
    add_architectural_bevels: bool = True
    upgrade_materials: bool = True
    pack_textures: bool = True
    render_previews: bool = True
    preview_resolution: list[int] = field(default_factory=lambda: [1920, 1200])
    render_depth: bool = False
    state_filename: str = "house_state_settled.json"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PhotorealBlenderConfig":
        if not data:
            return cls()
        res = data.get("preview_resolution", cls().preview_resolution)
        return cls(
            enabled=bool(data.get("enabled", True)),
            engine=str(data.get("engine", "CYCLES")),
            samples=int(data.get("samples", cls.samples)),
            use_adaptive_sampling=bool(data.get("use_adaptive_sampling", True)),
            noise_threshold=float(data.get("noise_threshold", cls.noise_threshold)),
            use_denoising=bool(data.get("use_denoising", True)),
            color_transform=str(data.get("color_transform", "AgX")),
            color_look=str(data.get("color_look", "AgX - Medium High Contrast")),
            exposure=float(data.get("exposure", 0.0)),
            lighting_preset=str(data.get("lighting_preset", "auto")),
            hdri_dir=data.get("hdri_dir"),
            seed=int(data.get("seed", 42)),
            add_ceilings=bool(data.get("add_ceilings", True)),
            add_baseboards=bool(data.get("add_baseboards", True)),
            add_architectural_bevels=bool(data.get("add_architectural_bevels", True)),
            upgrade_materials=bool(data.get("upgrade_materials", True)),
            pack_textures=bool(data.get("pack_textures", True)),
            render_previews=bool(data.get("render_previews", True)),
            preview_resolution=[int(res[0]), int(res[1])],
            render_depth=bool(data.get("render_depth", False)),
            state_filename=str(data.get("state_filename", "house_state_settled.json")),
        )
