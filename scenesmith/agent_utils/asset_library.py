"""Persistent cross-scene asset library for fast, physics-verified asset reuse.

Stores canonical, simulation-ready SceneSmith SDF packages (GLTF visual mesh,
textures, conditioned convex collision OBJs, Drake SDF, and companion
``physics_metadata.json``) in a shared directory with ``fcntl.flock`` locking
so parallel scene generation jobs can safely read and register assets.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import random
import re
import shutil
import time

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from scenesmith.agent_utils.room import ObjectType, SceneObject
from scenesmith.agent_utils.sdf_generator import rescale_sdf

console_logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "with",
        "and",
        "or",
        "of",
        "for",
        "in",
        "on",
        "at",
        "to",
        "by",
        "from",
        "made",
        "style",
        "empty",
        "entirely",
        "realistic",
        "detailed",
        "modern",
        "standard",
        "simple",
        "m",
        "cm",
        "mm",
        "wide",
        "deep",
        "high",
        "tall",
        "long",
    }
)


def _tokenize(text: str) -> list[str]:
    """Extract normalized lowercase semantic tokens, stripping measurements."""
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:m|cm|mm|kg|lb|in|ft)?\b", " ", text.lower())
    raw_tokens = re.findall(r"[a-z]+", cleaned)
    return [t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS]


def _concept_key(short_name: str, description: str) -> str:
    """Derive a stable concept grouping key (e.g., 'dining_chair' or 'shipping_carton')."""
    tokens = _tokenize(short_name.replace("_", " "))
    if not tokens:
        tokens = _tokenize(description)[:4]
    return "_".join(tokens[:4]) if tokens else "asset"


def _text_similarity(
    query_short: str,
    query_desc: str,
    entry_short: str,
    entry_desc: str,
    entry_tokens: list[str],
) -> float:
    """Compute a bounded [0, 1] semantic similarity score between two asset specs."""
    q_concept = _concept_key(query_short, query_desc)
    e_concept = _concept_key(entry_short, entry_desc)
    if q_concept == e_concept and q_concept != "asset":
        base_concept_bonus = 0.35
    else:
        base_concept_bonus = 0.0

    q_tokens = set(_tokenize(f"{query_short.replace('_', ' ')} {query_desc}"))
    e_tokens = set(entry_tokens) if entry_tokens else set(
        _tokenize(f"{entry_short.replace('_', ' ')} {entry_desc}")
    )
    if not q_tokens or not e_tokens:
        return base_concept_bonus

    inter = len(q_tokens & e_tokens)
    union = len(q_tokens | e_tokens)
    jaccard = inter / union if union > 0 else 0.0
    dice = (2.0 * inter) / (len(q_tokens) + len(e_tokens))

    q_short_toks = set(_tokenize(query_short.replace("_", " ")))
    e_short_toks = set(_tokenize(entry_short.replace("_", " ")))
    short_overlap = (
        len(q_short_toks & e_short_toks) / max(len(q_short_toks | e_short_toks), 1)
        if q_short_toks and e_short_toks
        else 0.0
    )

    score = 0.45 * dice + 0.25 * jaccard + 0.30 * short_overlap + base_concept_bonus
    return min(1.0, score)


def _compute_compatible_scale(
    stored_dims: list[float] | None,
    desired_dims: list[float] | None,
    max_scale_ratio: float = 1.35,
    max_aspect_distortion: float = 1.5,
) -> float | None:
    """Return uniform scale factor if dimensions are aspect-compatible, else None."""
    if not desired_dims or len(desired_dims) != 3:
        return 1.0
    if not stored_dims or len(stored_dims) != 3:
        return None
    if any(float(d) <= 1e-4 for d in stored_dims) or any(
        float(d) <= 1e-4 for d in desired_dims
    ):
        return None

    ratios = [float(d) / float(s) for d, s in zip(desired_dims, stored_dims)]
    # Geometric mean uniform scale minimizes max relative log distortion.
    scale = (ratios[0] * ratios[1] * ratios[2]) ** (1.0 / 3.0)
    if scale > max_scale_ratio or scale < (1.0 / max_scale_ratio):
        return None

    max_dist = max(max(r / scale, scale / r) for r in ratios)
    if max_dist > max_aspect_distortion:
        return None
    return float(scale)


@dataclass
class MaterializedLibraryAsset:
    """Result of materializing an asset from the persistent cross-scene library."""

    entry_id: str
    sdf_path: Path
    gltf_path: Path
    image_path: Path | None
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    scale_factor: float
    similarity: float
    metadata: dict[str, Any]


class PersistentAssetLibrary:
    """Concurrency-safe persistent asset library shared across generated scenes."""

    def __init__(
        self,
        library_dir: Path | str = "data/asset_library",
        max_variants_per_concept: int = 3,
        similarity_threshold: float = 0.80,
        reuse_probability: float = 0.70,
        max_scale_ratio: float = 1.35,
    ) -> None:
        self.library_dir = Path(library_dir).resolve()
        self.assets_dir = self.library_dir / "assets"
        self.index_path = self.library_dir / "index.json"
        self.lock_path = self.library_dir / "index.lock"
        self.max_variants_per_concept = max(1, int(max_variants_per_concept))
        self.similarity_threshold = float(similarity_threshold)
        self.reuse_probability = float(reuse_probability)
        self.max_scale_ratio = float(max_scale_ratio)

        self.assets_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            with self._locked(exclusive=True):
                if not self.index_path.exists():
                    self._write_index({"schema_version": "1.0", "entries": {}})

    @contextmanager
    def _locked(self, exclusive: bool = True) -> Iterator[None]:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH,
            )
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"schema_version": "1.0", "entries": {}}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                return data
        except Exception as exc:
            console_logger.warning(f"Failed to parse asset library index: {exc}")
        return {"schema_version": "1.0", "entries": {}}

    def _write_index(self, data: dict[str, Any]) -> None:
        tmp_path = self.index_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.index_path)

    def count(self) -> int:
        with self._locked(exclusive=False):
            return len(self._read_index().get("entries", {}))

    def register_asset(
        self,
        scene_obj: SceneObject,
        allow_overwrite: bool = False,
    ) -> str | None:
        """Persist a verified SceneObject's SDF package into the shared library."""
        if scene_obj.sdf_path is None or not scene_obj.sdf_path.exists():
            return None
        if scene_obj.geometry_path is None or not scene_obj.geometry_path.exists():
            return None
        if scene_obj.bbox_min is None or scene_obj.bbox_max is None:
            return None
        if (scene_obj.metadata or {}).get("asset_source") in (
            "thin_covering",
            "asset_library",
        ):
            return None

        src_sdf_dir = scene_obj.sdf_path.parent
        concept = _concept_key(scene_obj.name, scene_obj.description)
        otype = scene_obj.object_type.value
        dims = (scene_obj.bbox_max - scene_obj.bbox_min).tolist()

        # Content-derived ID so identical SDFs deduplicate cleanly.
        hasher = hashlib.sha256()
        hasher.update(scene_obj.sdf_path.read_bytes())
        hasher.update(f"{otype}:{concept}".encode("utf-8"))
        short_hash = hasher.hexdigest()[:10]
        entry_id = f"{concept}_{short_hash}"

        with self._locked(exclusive=True):
            index = self._read_index()
            entries: dict[str, Any] = index.setdefault("entries", {})

            if entry_id in entries and not allow_overwrite:
                return entry_id

            existing_variants = [
                e
                for e in entries.values()
                if e.get("object_type") == otype and e.get("concept_key") == concept
            ]
            if (
                len(existing_variants) >= self.max_variants_per_concept
                and entry_id not in entries
            ):
                console_logger.debug(
                    f"Asset library cap reached ({self.max_variants_per_concept}) for "
                    f"({otype}, {concept}); skipping registration"
                )
                return None

            dest_dir = self.assets_dir / entry_id
            tmp_dir = self.assets_dir / f".tmp_{entry_id}_{int(time.time() * 1000)}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            shutil.copytree(src_sdf_dir, tmp_dir)

            # Copy visual GLTF if it lives outside sdf_dir (e.g. articulated combined mesh).
            gltf_filename = scene_obj.geometry_path.name
            if not (tmp_dir / gltf_filename).exists():
                shutil.copy2(scene_obj.geometry_path, tmp_dir / gltf_filename)
                bin_cand = scene_obj.geometry_path.with_suffix(".bin")
                if bin_cand.exists():
                    shutil.copy2(bin_cand, tmp_dir / bin_cand.name)

            image_filename = None
            if scene_obj.image_path is not None and scene_obj.image_path.exists():
                image_filename = f"preview{scene_obj.image_path.suffix}"
                shutil.copy2(scene_obj.image_path, tmp_dir / image_filename)

            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            tmp_dir.replace(dest_dir)

            meta = scene_obj.metadata or {}
            tokens = sorted(
                set(_tokenize(f"{scene_obj.name.replace('_', ' ')} {scene_obj.description}"))
            )
            entries[entry_id] = {
                "entry_id": entry_id,
                "concept_key": concept,
                "object_type": otype,
                "short_name": scene_obj.name,
                "description": scene_obj.description,
                "tokens": tokens,
                "dimensions_m": [round(float(d), 5) for d in dims],
                "bbox_min": [round(float(v), 5) for v in scene_obj.bbox_min.tolist()],
                "bbox_max": [round(float(v), 5) for v in scene_obj.bbox_max.tolist()],
                "sdf_filename": scene_obj.sdf_path.name,
                "gltf_filename": gltf_filename,
                "image_filename": image_filename,
                "material": meta.get("material"),
                "mass_kg": meta.get("mass_kg"),
                "contact": meta.get("contact"),
                "is_articulated": bool(meta.get("is_articulated", False)),
                "original_asset_source": meta.get("asset_source", "generated"),
                "created_at": time.time(),
            }
            self._write_index(index)

        console_logger.info(
            f"Registered asset '{entry_id}' into persistent library ({self.library_dir})"
        )
        return entry_id

    def lookup_and_materialize(
        self,
        description: str,
        short_name: str,
        object_type: ObjectType,
        desired_dimensions: list[float] | None,
        target_sdf_dir: Path,
        similarity_threshold: float | None = None,
        reuse_probability: float | None = None,
        max_scale_ratio: float | None = None,
        rng: random.Random | None = None,
        rigid_source: str | None = None,
    ) -> MaterializedLibraryAsset | None:
        """Find a matching library asset and copy/rescale it into ``target_sdf_dir``."""
        prob = (
            self.reuse_probability
            if reuse_probability is None
            else float(reuse_probability)
        )
        rand = rng or random
        if prob <= 0.0 or (prob < 1.0 and rand.random() > prob):
            return None

        thresh = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        scale_cap = (
            self.max_scale_ratio if max_scale_ratio is None else float(max_scale_ratio)
        )

        otype = object_type.value
        with self._locked(exclusive=False):
            entries = self._read_index().get("entries", {})
            candidates: list[tuple[float, float, dict[str, Any]]] = []
            for entry in entries.values():
                if entry.get("object_type") != otype:
                    continue
                if rigid_source is not None and (
                    entry.get("is_articulated")
                    or entry.get("original_asset_source") != rigid_source
                ):
                    continue
                sim = _text_similarity(
                    query_short=short_name,
                    query_desc=description,
                    entry_short=str(entry.get("short_name", "")),
                    entry_desc=str(entry.get("description", "")),
                    entry_tokens=entry.get("tokens") or [],
                )
                if sim < thresh:
                    continue
                scale = _compute_compatible_scale(
                    stored_dims=entry.get("dimensions_m"),
                    desired_dims=desired_dimensions,
                    max_scale_ratio=scale_cap,
                )
                if scale is None:
                    continue
                # Verify asset directory still exists on disk.
                entry_dir = self.assets_dir / str(entry["entry_id"])
                if not (entry_dir / str(entry["sdf_filename"])).exists():
                    continue
                candidates.append((sim, scale, entry))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_sim = candidates[0][0]
        # Randomly choose among near-tied variants so datasets stay visually diverse.
        top_band = [c for c in candidates if c[0] >= best_sim - 0.05]
        sim, scale, chosen = rand.choice(top_band)

        entry_id = str(chosen["entry_id"])
        src_dir = self.assets_dir / entry_id
        target_sdf_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, target_sdf_dir, dirs_exist_ok=True)

        sdf_path = target_sdf_dir / str(chosen["sdf_filename"])
        gltf_path = target_sdf_dir / str(chosen["gltf_filename"])
        img_name = chosen.get("image_filename")
        image_path = (target_sdf_dir / img_name) if img_name else None
        if image_path is not None and not image_path.exists():
            image_path = None

        bbox_min = np.asarray(chosen["bbox_min"], dtype=float)
        bbox_max = np.asarray(chosen["bbox_max"], dtype=float)

        applied_scale = 1.0
        if abs(scale - 1.0) > 0.03 and not chosen.get("is_articulated", False):
            try:
                rescale_sdf(sdf_path=sdf_path, scale_factor=scale)
                bbox_min = bbox_min * scale
                bbox_max = bbox_max * scale
                applied_scale = float(scale)
            except Exception as exc:
                console_logger.warning(
                    f"Could not rescale library asset '{entry_id}' by {scale:.3f}: {exc}"
                )

        metadata: dict[str, Any] = {
            "asset_source": "asset_library",
            "library_entry_id": entry_id,
            "library_similarity": round(float(sim), 4),
            "original_asset_source": chosen.get("original_asset_source", "generated"),
            "is_articulated": bool(chosen.get("is_articulated", False)),
        }
        if chosen.get("material") is not None:
            metadata["material"] = chosen["material"]
        if chosen.get("mass_kg") is not None:
            metadata["mass_kg"] = float(chosen["mass_kg"]) * (applied_scale ** 3)
        if chosen.get("contact") is not None:
            metadata["contact"] = chosen["contact"]

        console_logger.info(
            f"Asset library HIT for '{short_name}' -> '{entry_id}' "
            f"(sim={sim:.2f}, scale={applied_scale:.2f}x)"
        )
        return MaterializedLibraryAsset(
            entry_id=entry_id,
            sdf_path=sdf_path,
            gltf_path=gltf_path,
            image_path=image_path,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            scale_factor=applied_scale,
            similarity=float(sim),
            metadata=metadata,
        )
