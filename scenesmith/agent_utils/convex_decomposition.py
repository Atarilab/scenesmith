"""Convex collision processing shared by asset generation and simulator export.

Keep this module independent of Blender, Flask, and Drake. CoACD runs only in
the dedicated server or in an isolated process for a batch of link meshes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

from importlib.metadata import version
from pathlib import Path

import numpy as np
import trimesh


def _hull_surface_samples(mesh: trimesh.Trimesh, max_samples: int = 128) -> np.ndarray:
    """Sample representative surface points on a convex hull for surface-fit checks."""
    pts = [mesh.vertices, mesh.triangles_center]
    if len(mesh.faces) > 0 and max_samples > 0:
        sampled, _ = trimesh.sample.sample_surface(mesh, max_samples, seed=18)
        pts.append(sampled)
    return np.vstack(pts)


def _signed_distance_batched(
    mesh: trimesh.Trimesh, points: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    """Compute signed distances in batches (positive inside, negative outside)."""
    return np.concatenate(
        [
            trimesh.proximity.signed_distance(mesh, points[i : i + batch_size])
            for i in range(0, len(points), batch_size)
        ]
    )


def _is_valid_3d_hull(hull: trimesh.Trimesh, min_volume: float = 1e-8) -> bool:
    """Return True if a convex hull is finite, rank-3, and above minimum volume."""
    vertices = np.asarray(hull.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
        return False
    if not np.isfinite(vertices).all():
        return False
    centered = vertices - vertices.mean(axis=0, keepdims=True)
    extents = np.ptp(vertices, axis=0)
    scale = max(float(np.max(extents)), 1.0)
    if np.linalg.matrix_rank(centered, tol=max(scale * 1e-6, 1e-9)) < 3:
        return False
    return float(abs(hull.volume)) >= min_volume


def _cap_hull_vertices(hull: trimesh.Trimesh, max_vertices: int) -> trimesh.Trimesh:
    """Cap convex hull vertex count for PhysX/MuJoCo compatibility."""
    if max_vertices <= 0 or len(hull.vertices) <= max_vertices:
        return hull
    # Farthest-point sampling from centroid preserves extremal hull corners.
    verts = np.asarray(hull.vertices, dtype=float)
    centroid = verts.mean(axis=0)
    selected = [int(np.argmax(np.linalg.norm(verts - centroid, axis=1)))]
    min_dists = np.linalg.norm(verts - verts[selected[0]], axis=1)
    while len(selected) < max_vertices:
        nxt = int(np.argmax(min_dists))
        if min_dists[nxt] <= 1e-12:
            break
        selected.append(nxt)
        min_dists = np.minimum(min_dists, np.linalg.norm(verts - verts[nxt], axis=1))
    reduced = trimesh.Trimesh(vertices=verts[selected]).convex_hull
    return reduced if _is_valid_3d_hull(reduced) else hull


def condition_convex_pieces(
    source_mesh: trimesh.Trimesh,
    raw_pieces: list[trimesh.Trimesh],
    max_vertices_per_hull: int = 64,
    min_hull_volume: float = 1e-8,
    surface_fit_tolerance_m: float | None = None,
    allow_fallback: bool = True,
) -> list[trimesh.Trimesh]:
    """Sanitize and condition convex decomposition hulls for MuJoCo & PhysX.

    1. Converts each piece to a clean outward-wound convex hull and drops
       rank-deficient or tiny-volume slivers that fail MuJoCo qhull or PhysX.
    2. Caps per-hull vertex count (default 64) for fast, valid PhysX cooking.
    3. Optionally applies conservative inward skin-insetting on watertight source
       meshes when a hull protrudes outside the visual surface beyond
       ``surface_fit_tolerance_m``.
    4. Optionally falls back to one convex hull for legacy callers.
    """
    can_audit_surface = (
        surface_fit_tolerance_m is not None
        and surface_fit_tolerance_m > 0
        and source_mesh.is_watertight
        and source_mesh.is_volume
        and len(source_mesh.faces) <= 50000
    )

    conditioned: list[trimesh.Trimesh] = []
    for piece in raw_pieces:
        if len(piece.vertices) < 4:
            continue
        try:
            hull = piece.convex_hull
        except Exception:
            continue
        if not _is_valid_3d_hull(hull, min_volume=min_hull_volume):
            continue

        hull = _cap_hull_vertices(hull, max_vertices=max_vertices_per_hull)

        if can_audit_surface and surface_fit_tolerance_m is not None:
            centroid = hull.center_mass.copy()
            original = hull.vertices.copy()
            hull_extents = np.maximum(hull.extents.copy(), 1e-5)
            keep_below = 0.85 * surface_fit_tolerance_m
            for inset in (0.0, 0.0005, 0.001, 0.002, 0.0035, 0.005):
                axis_scale = np.maximum(0.5, 1.0 - 2.0 * inset / hull_extents)
                candidate_verts = centroid + axis_scale * (original - centroid)
                candidate = trimesh.Trimesh(
                    vertices=candidate_verts, faces=hull.faces.copy()
                )
                try:
                    sd = _signed_distance_batched(
                        source_mesh, _hull_surface_samples(candidate, max_samples=64)
                    )
                    observed_outside = max(0.0, float(-sd.min()))
                except Exception:
                    break
                hull = candidate
                if observed_outside <= keep_below:
                    break

        if _is_valid_3d_hull(hull, min_volume=min_hull_volume):
            conditioned.append(hull)

    if allow_fallback and not conditioned and len(source_mesh.vertices) >= 4:
        try:
            fallback = _cap_hull_vertices(
                source_mesh.convex_hull, max_vertices=max_vertices_per_hull
            )
            if _is_valid_3d_hull(fallback, min_volume=1e-12):
                conditioned.append(fallback)
        except Exception:
            pass

    return conditioned


# Only forward algorithm options, never HTTP request fields such as mesh_path.
_COACD_OPTIONS = {
    "threshold",
    "max_convex_hull",
    "preprocess_mode",
    "preprocess_resolution",
    "resolution",
    "mcts_nodes",
    "mcts_iterations",
    "mcts_max_depth",
    "pca",
    "merge",
    "decimate",
    "max_ch_vertex",
    "extrude",
    "extrude_margin",
    "apx_mode",
    "seed",
}


def decompose_coacd(mesh: trimesh.Trimesh, options: dict) -> list[trimesh.Trimesh]:
    """Run CoACD on one part and reject empty or unusable decompositions."""
    import coacd

    params = {k: options[k] for k in _COACD_OPTIONS if k in options}
    result = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **params)
    hulls = condition_convex_pieces(
        source_mesh=mesh,
        raw_pieces=[trimesh.Trimesh(vertices=v, faces=f) for v, f in result],
        max_vertices_per_hull=int(options.get("physx_max_vertices_per_hull") or 64),
        surface_fit_tolerance_m=options.get("surface_fit_tolerance_m"),
        min_hull_volume=min(1e-8, max(1e-12, float(np.prod(mesh.extents)) * 1e-4)),
        allow_fallback=False,
    )
    if not hulls:
        raise ValueError("CoACD produced no usable convex pieces")
    return hulls


def _write_meshes(path: Path, meshes: list[trimesh.Trimesh]) -> None:
    arrays = {}
    for i, mesh in enumerate(meshes):
        arrays[f"v{i}"] = mesh.vertices
        arrays[f"f{i}"] = mesh.faces
    np.savez(path, **arrays)


def _read_meshes(path: Path) -> list[trimesh.Trimesh]:
    with np.load(path, allow_pickle=False) as arrays:
        return [
            trimesh.Trimesh(arrays[f"v{i}"], arrays[f"f{i}"], process=False)
            for i in range(len(arrays.files) // 2)
        ]


def decompose_parts(
    meshes: list[trimesh.Trimesh], max_vertices: int = 64, *, multipart: bool = False
) -> list[list[trimesh.Trimesh]]:
    """Decompose separately posed parts without merging across links or materials.

    Cache only geometry, keyed by input, method version and settings. The parent
    never imports CoACD's OpenMP runtime. One child handles all cache misses.
    """
    options = dict(
        threshold=0.03,
        mcts_iterations=36,
        mcts_nodes=8,
        physx_max_vertices_per_hull=max_vertices,
        seed=0,
    )
    # A separate budget per authored shape keeps small fittings from adding
    # hundreds of contacts. A single whole-object mesh retains its full budget.
    if multipart:
        options.update(threshold=0.05, max_convex_hull=12)
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = root / "scenesmith" / "coacd"
    cache.mkdir(parents=True, exist_ok=True)
    identity = f"1-{version('coacd')}-{json.dumps(options, sort_keys=True)}"
    paths = []
    missing = {}
    for mesh in meshes:
        key = hashlib.sha256(identity.encode())
        key.update(np.ascontiguousarray(mesh.vertices, dtype="<f8"))
        key.update(np.ascontiguousarray(mesh.faces, dtype="<i8"))
        path = cache / f"{key.hexdigest()}.npz"
        paths.append(path)
        if not path.is_file():
            missing[path] = mesh

    if missing:
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            src = Path(tmp) / "sources.npz"
            _write_meshes(src, list(missing.values()))
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(src),
                    json.dumps(options),
                ],
                env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"},
                check=True,
            )
            for index, dest in enumerate(missing):
                (src.parent / f"{index}.npz").replace(dest)
    return [_read_meshes(path) for path in paths]


if __name__ == "__main__":
    import coacd

    coacd.set_log_level("error")
    source = Path(sys.argv[1])
    for index, part in enumerate(_read_meshes(source)):
        pieces = decompose_coacd(part, json.loads(sys.argv[2]))
        _write_meshes(source.parent / f"{index}.npz", pieces)
