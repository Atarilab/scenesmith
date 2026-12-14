"""Configuration for articulated object retrieval system."""

import logging

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

console_logger = logging.getLogger(__name__)

RETRIEVAL_SOURCES = ("artvip", "partnet_mobility")
INDEX_FILES = ("clip_embeddings.npy", "embedding_index.yaml", "metadata_index.yaml")


@dataclass
class ArticulatedSourceConfig:
    """Configuration for a single articulated data source."""

    name: str
    """Source name (e.g., 'partnet_mobility', 'artvip')."""

    enabled: bool
    """Whether this source is enabled for retrieval."""

    data_path: Path
    """Path to processed SDF assets directory."""

    embeddings_path: Path
    """Path to precomputed CLIP embeddings directory."""

    def __post_init__(self) -> None:
        """Validate configuration."""
        self.data_path = Path(self.data_path)
        self.embeddings_path = Path(self.embeddings_path)

        if self.enabled and not (
            self.data_path.is_dir()
            and all((self.embeddings_path / name).is_file() for name in INDEX_FILES)
        ):
            console_logger.info(
                "Skipping %s, missing SDF directory or retrieval index in %s",
                self.name,
                self.embeddings_path,
            )
            self.enabled = False

    @classmethod
    def from_config(cls, name: str, cfg: DictConfig) -> "ArticulatedSourceConfig":
        """Create config from Hydra/OmegaConf nested structure.

        Args:
            name: Source name.
            cfg: Source config subtree.

        Returns:
            ArticulatedSourceConfig instance.
        """
        return cls(
            name=name,
            enabled=cfg.enabled,
            data_path=Path(cfg.data_path),
            embeddings_path=Path(cfg.embeddings_path),
        )


@dataclass
class ArticulatedConfig:
    """Configuration for articulated object retrieval."""

    sources: dict[str, ArticulatedSourceConfig]
    """Map of source name to source config."""

    use_top_k: int = 5
    """Number of top CLIP candidates before bbox ranking."""

    def __post_init__(self) -> None:
        """Log configuration summary."""
        enabled_sources = [name for name, cfg in self.sources.items() if cfg.enabled]
        disabled_sources = [
            name for name, cfg in self.sources.items() if not cfg.enabled
        ]

        console_logger.info(
            f"Articulated config initialized:\n"
            f"  enabled sources: {enabled_sources}\n"
            f"  disabled sources: {disabled_sources}"
        )

    @property
    def enabled_sources(self) -> dict[str, ArticulatedSourceConfig]:
        """Get only enabled sources."""
        return {name: cfg for name, cfg in self.sources.items() if cfg.enabled}

    @property
    def has_enabled_sources(self) -> bool:
        """Check if any sources are enabled."""
        return len(self.enabled_sources) > 0

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "ArticulatedConfig":
        """Create config from Hydra/OmegaConf nested structure.

        Args:
            cfg: Articulated config subtree (cfg.asset_manager.articulated).

        Returns:
            ArticulatedConfig instance.
        """
        sources = {}
        # Articraft runs in the requesting agent and has no CLIP index.
        for name in RETRIEVAL_SOURCES:
            source = cfg.sources.get(name)
            if source and source.get("enabled", False):
                sources[name] = ArticulatedSourceConfig.from_config(name, source)
        return cls(sources=sources, use_top_k=cfg.get("use_top_k", 5))
