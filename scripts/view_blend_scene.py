#!/usr/bin/env python3
"""Interactive browser 3D visualizer for SceneSmith Blender (``.blend``) scenes.

Converts any ``.blend`` file into an optimized, PBR-accurate ``.glb`` (preserving
Cycles tint/hue/roughness/normal maps, world-scale box-projected UVs, transparent
architectural glass, cameras, lights, Blender collections, and articulated hinge
pivots) and serves a modern interactive Three.js WebGL visualizer locally.

Usage:
    .venv/bin/python scripts/view_blend_scene.py \\
        path/to/scene.blend

Options:
    --port 8765           HTTP port to serve on (default: 8765, auto-picks free port if busy)
    --max-tex-size 1024   Max texture dimension in GLB for fast browser loading (default: 1024)
    --rebuild             Force re-exporting the GLB even if cached export is up to date
    --export-only         Export the GLB + metadata without starting the web server
    --no-browser          Start the server without auto-opening a browser tab
"""

from __future__ import annotations

import argparse
import colorsys
import http.server
import json
import logging
import math
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
VIEWER_HTML_PATH = REPO_ROOT / "scenesmith" / "photoreal_blender" / "viewer_ui.html"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("view_blend_scene")


# ---------------------------------------------------------------------------
# Coordinate conversion helpers (Blender Z-up -> glTF / Three.js Y-up)
# ---------------------------------------------------------------------------
def _bl_to_gltf_vec(v: tuple[float, float, float] | list[float]) -> list[float]:
    return [float(v[0]), float(v[2]), float(-v[1])]


# ---------------------------------------------------------------------------
# Blender -> glTF PBR preparation helpers
# ---------------------------------------------------------------------------
def _image_to_numpy_rgba(img: Any, max_dim: int) -> np.ndarray:
    """Convert a Blender Image datablock to a float32 RGBA numpy array (H, W, 4), top-down."""
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return np.ones((4, 4, 4), dtype=np.float32)
    pixels = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(pixels)
    arr = pixels.reshape((h, w, 4))
    # Blender stores images bottom-up; flip vertically for standard PIL/UV top-down processing
    arr = np.flipud(arr)
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        nw = max(4, int(round(w * scale)))
        nh = max(4, int(round(h * scale)))
        pil_u8 = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
        pil_resized = pil_u8.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
    return arr


def _numpy_rgba_to_blender_image(
    name: str,
    arr_rgba: np.ndarray,
    is_non_color: bool = False,
    jpeg_quality: int | None = None,
    tmp_dir: Path | None = None,
) -> Any:
    """Save a top-down float32 RGBA array to a clean packed Blender Image."""
    import bpy

    arr_u8 = np.clip(arr_rgba * 255.0, 0.0, 255.0).astype(np.uint8)
    has_alpha = bool(np.min(arr_u8[..., 3]) < 252)

    if tmp_dir is not None:
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)
        if jpeg_quality is not None and not has_alpha and not is_non_color:
            out_path = tmp_dir / f"{safe}.jpg"
            Image.fromarray(arr_u8[..., :3], mode="RGB").save(
                out_path, format="JPEG", quality=jpeg_quality, optimize=True
            )
        else:
            out_path = tmp_dir / f"{safe}.png"
            mode = "RGBA" if has_alpha else "RGB"
            Image.fromarray(arr_u8 if has_alpha else arr_u8[..., :3], mode=mode).save(
                out_path, format="PNG", compress_level=3
            )
        img = bpy.data.images.load(str(out_path), check_existing=False)
        img.name = name
    else:
        h, w = arr_u8.shape[:2]
        img = bpy.data.images.new(name=name, width=w, height=h, alpha=has_alpha)
        arr_bottom_up = np.flipud(arr_rgba).astype(np.float32).ravel()
        img.pixels.foreach_set(arr_bottom_up)
        img.pack()

    if is_non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    else:
        try:
            img.colorspace_settings.name = "sRGB"
        except Exception:
            pass
    return img


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power(np.clip((c + 0.055) / 1.055, 0.0, 1e6), 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _apply_hsv_linear(rgb_lin: np.ndarray, hue: float, sat: float, val: float) -> np.ndarray:
    """Apply Blender ShaderNodeHueSaturation (Hue, Saturation, Value) to linear RGB array."""
    if abs(hue - 0.5) < 1e-4 and abs(sat - 1.0) < 1e-4 and abs(val - 1.0) < 1e-4:
        return rgb_lin
    # Fast vectorized approximation matching Blender HSV node on linear RGB
    r, g, b = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    if abs(hue - 0.5) > 1e-4:
        # Full HSV shift when hue is altered
        h_s = np.zeros_like(maxc)
        nz = delta > 1e-6
        rm = nz & (maxc == r)
        gm = nz & (maxc == g) & (~rm)
        bm = nz & (~rm) & (~gm)
        h_s[rm] = (((g[rm] - b[rm]) / delta[rm]) % 6.0) / 6.0
        h_s[gm] = (((b[gm] - r[gm]) / delta[gm]) + 2.0) / 6.0
        h_s[bm] = (((r[bm] - g[bm]) / delta[bm]) + 4.0) / 6.0
        s_s = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)
        h_new = (h_s + (hue - 0.5)) % 1.0
        s_new = np.clip(s_s * sat, 0.0, 1.0)
        v_new = np.clip(maxc * val, 0.0, 10.0)
        i = np.floor(h_new * 6.0).astype(np.int32) % 6
        f = h_new * 6.0 - np.floor(h_new * 6.0)
        p = v_new * (1.0 - s_new)
        q = v_new * (1.0 - f * s_new)
        t = v_new * (1.0 - (1.0 - f) * s_new)
        out = np.empty_like(rgb_lin)
        for idx, (c0, c1, c2) in enumerate(
            [
                (v_new, t, p),
                (q, v_new, p),
                (p, v_new, t),
                (p, q, v_new),
                (t, p, v_new),
                (v_new, p, q),
            ]
        ):
            m = i == idx
            out[m, 0] = c0[m]
            out[m, 1] = c1[m]
            out[m, 2] = c2[m]
        return np.clip(out, 0.0, 1.0)

    # Saturation + Value without hue rotation (exact & ultra-fast)
    out = rgb_lin.copy()
    if abs(sat - 1.0) > 1e-4:
        luma = maxc[..., None]
        out = luma + (out - luma) * sat
        # Keep non-negative
        out = np.maximum(out, 0.0)
    if abs(val - 1.0) > 1e-4:
        out = out * val
    return np.clip(out, 0.0, 1.0)


def _eval_color_socket_on_image(
    socket: Any,
    img_cache: dict[str, np.ndarray],
    max_tex_size: int,
    depth: int = 0,
) -> tuple[np.ndarray | None, tuple[float, float, float, float]]:
    """Evaluate a Cycles color node tree into either a linear RGB array (H,W,3) or a constant RGBA.

    Gracefully skips purely procedural micro-noise/AO variations so sharp tiled PBR textures
    retain their exact Cycles tint, saturation, brightness, and AO map multiplication.
    """
    if depth > 24 or socket is None:
        return None, (0.5, 0.5, 0.5, 1.0)

    if not socket.is_linked:
        dv = socket.default_value
        if hasattr(dv, "__len__") and len(dv) >= 3:
            a = float(dv[3]) if len(dv) >= 4 else 1.0
            return None, (float(dv[0]), float(dv[1]), float(dv[2]), a)
        v = float(dv)
        return None, (v, v, v, 1.0)

    node = socket.links[0].from_node
    ntype = node.type

    if ntype == "TEX_IMAGE" and node.image is not None:
        img = node.image
        key = f"{img.name}@{max_tex_size}"
        if key not in img_cache:
            arr = _image_to_numpy_rgba(img, max_tex_size)
            cs = getattr(img.colorspace_settings, "name", "sRGB")
            rgb = arr[..., :3]
            if cs == "sRGB":
                rgb = _srgb_to_linear(rgb)
            img_cache[key] = rgb.astype(np.float32)
        return img_cache[key].copy(), (1.0, 1.0, 1.0, 1.0)

    if ntype == "HUE_SAT":
        hue = float(node.inputs["Hue"].default_value) if "Hue" in node.inputs else 0.5
        sat = float(node.inputs["Saturation"].default_value) if "Saturation" in node.inputs else 1.0
        val = float(node.inputs["Value"].default_value) if "Value" in node.inputs else 1.0
        arr, col = _eval_color_socket_on_image(node.inputs["Color"], img_cache, max_tex_size, depth + 1)
        if arr is not None:
            return _apply_hsv_linear(arr, hue, sat, val), col
        c_arr = np.array([[col[:3]]], dtype=np.float32)
        c_out = _apply_hsv_linear(c_arr, hue, sat, val)[0, 0]
        return None, (float(c_out[0]), float(c_out[1]), float(c_out[2]), col[3])

    if ntype == "AMBIENT_OCCLUSION":
        # Pass through the Color input of AO (AO darkening is baked/subtle; real-time IBL handles crevice shading)
        if "Color" in node.inputs:
            return _eval_color_socket_on_image(node.inputs["Color"], img_cache, max_tex_size, depth + 1)
        return None, (1.0, 1.0, 1.0, 1.0)

    if ntype == "MIX" and getattr(node, "data_type", "RGBA") == "RGBA":
        fac_sock = node.inputs[0]
        sock_a = node.inputs[6] if len(node.inputs) > 6 else node.inputs[1]
        sock_b = node.inputs[7] if len(node.inputs) > 7 else node.inputs[2]

        # If factor is driven by purely procedural geometry/noise/AO, evaluate carefully:
        fac_is_procedural = fac_sock.is_linked
        fac = float(fac_sock.default_value) if not fac_is_procedural else 0.35

        # If factor comes from Ambient Occlusion, keep input A (the base color/texture) at low AO weight
        if fac_is_procedural:
            src_type = fac_sock.links[0].from_node.type
            if src_type == "AMBIENT_OCCLUSION":
                return _eval_color_socket_on_image(sock_a, img_cache, max_tex_size, depth + 1)
            if src_type in ("TEX_NOISE", "MAP_RANGE", "MATH"):
                # Noise/height variation mix: evaluate A & B; if B is just a slightly darkened A, keep A
                arr_a, col_a = _eval_color_socket_on_image(sock_a, img_cache, max_tex_size, depth + 1)
                if arr_a is not None:
                    return arr_a, col_a
                return None, col_a

        arr_a, col_a = _eval_color_socket_on_image(sock_a, img_cache, max_tex_size, depth + 1)
        arr_b, col_b = _eval_color_socket_on_image(sock_b, img_cache, max_tex_size, depth + 1)
        blend = getattr(node, "blend_type", "MIX")

        def _combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            if blend == "MULTIPLY":
                return np.clip(a * (1.0 - fac) + (a * b) * fac, 0.0, 1.0)
            if blend == "ADD":
                return np.clip(a + b * fac, 0.0, 1.0)
            if blend == "SCREEN":
                scr = 1.0 - (1.0 - a) * (1.0 - b)
                return np.clip(a * (1.0 - fac) + scr * fac, 0.0, 1.0)
            return np.clip(a * (1.0 - fac) + b * fac, 0.0, 1.0)

        if arr_a is not None and arr_b is not None:
            if arr_a.shape != arr_b.shape:
                pil_b = Image.fromarray(
                    np.clip(_linear_to_srgb(arr_b) * 255.0, 0, 255).astype(np.uint8), mode="RGB"
                ).resize((arr_a.shape[1], arr_a.shape[0]), Image.Resampling.BILINEAR)
                arr_b = _srgb_to_linear(np.asarray(pil_b, dtype=np.float32) / 255.0)
            return _combine(arr_a, arr_b), (1.0, 1.0, 1.0, 1.0)
        if arr_a is not None:
            b_vec = np.array(col_b[:3], dtype=np.float32).reshape((1, 1, 3))
            return _combine(arr_a, b_vec), (1.0, 1.0, 1.0, 1.0)
        if arr_b is not None:
            a_vec = np.array(col_a[:3], dtype=np.float32).reshape((1, 1, 3))
            return _combine(a_vec, arr_b), (1.0, 1.0, 1.0, 1.0)
        a_vec = np.array(col_a[:3], dtype=np.float32)
        b_vec = np.array(col_b[:3], dtype=np.float32)
        res = _combine(a_vec, b_vec)
        return None, (float(res[0]), float(res[1]), float(res[2]), 1.0)

    if ntype == "RGB":
        dv = node.outputs[0].default_value
        return None, (float(dv[0]), float(dv[1]), float(dv[2]), float(dv[3]))

    # Fallback: traverse first linked color-like input
    for inp in node.inputs:
        if inp.is_linked:
            return _eval_color_socket_on_image(inp, img_cache, max_tex_size, depth + 1)
    return None, (0.5, 0.5, 0.5, 1.0)


def _eval_roughness_socket(
    socket: Any,
    img_cache: dict[str, np.ndarray],
    max_tex_size: int,
    depth: int = 0,
) -> tuple[np.ndarray | None, float]:
    """Evaluate a Cycles Roughness socket into either a float32 (H,W) array or scalar float."""
    if depth > 20 or socket is None:
        return None, 0.5
    if not socket.is_linked:
        return None, float(np.clip(socket.default_value, 0.04, 1.0))

    node = socket.links[0].from_node
    ntype = node.type

    if ntype == "TEX_IMAGE" and node.image is not None:
        img = node.image
        key = f"GRAY:{img.name}@{max_tex_size}"
        if key not in img_cache:
            arr = _image_to_numpy_rgba(img, max_tex_size)
            img_cache[key] = arr[..., 0].astype(np.float32)
        return img_cache[key].copy(), 0.5

    if ntype == "MAP_RANGE":
        fmin = float(node.inputs["From Min"].default_value)
        fmax = float(node.inputs["From Max"].default_value)
        tmin = float(node.inputs["To Min"].default_value)
        tmax = float(node.inputs["To Max"].default_value)
        arr, val = _eval_roughness_socket(node.inputs["Value"], img_cache, max_tex_size, depth + 1)
        denom = fmax - fmin if abs(fmax - fmin) > 1e-6 else 1.0
        if arr is not None:
            t = np.clip((arr - fmin) / denom, 0.0, 1.0) if node.clamp else (arr - fmin) / denom
            return np.clip(tmin + t * (tmax - tmin), 0.04, 1.0).astype(np.float32), 0.5
        t = (val - fmin) / denom
        if node.clamp:
            t = max(0.0, min(1.0, t))
        return None, float(np.clip(tmin + t * (tmax - tmin), 0.04, 1.0))

    if ntype == "MATH":
        # Usually adds small procedural noise variation to roughness texture; keep the image branch
        for inp in node.inputs:
            if inp.is_linked and inp.links[0].from_node.type not in ("TEX_NOISE",):
                arr, val = _eval_roughness_socket(inp, img_cache, max_tex_size, depth + 1)
                if arr is not None:
                    return arr, val
        return None, 0.5

    for inp in node.inputs:
        if inp.is_linked:
            return _eval_roughness_socket(inp, img_cache, max_tex_size, depth + 1)
    return None, 0.5


def _find_normal_map_image_and_strength(bsdf: Any) -> tuple[Any | None, float]:
    """Walk upstream from BSDF Normal input to find a Normal Map image and its strength."""
    visited: set[int] = set()
    stack = [bsdf.inputs["Normal"]] if "Normal" in bsdf.inputs else []
    while stack:
        sock = stack.pop()
        if not sock.is_linked:
            continue
        node = sock.links[0].from_node
        if id(node) in visited:
            continue
        visited.add(id(node))
        if node.type == "NORMAL_MAP":
            strength = float(node.inputs["Strength"].default_value) if "Strength" in node.inputs else 1.0
            col_in = node.inputs.get("Color")
            if col_in and col_in.is_linked and col_in.links[0].from_node.type == "TEX_IMAGE":
                return col_in.links[0].from_node.image, strength
        for inp in node.inputs:
            if inp.is_linked:
                stack.append(inp)
    return None, 1.0


def _detect_mapping_info(mat: Any) -> tuple[bool, tuple[float, float, float]]:
    """Return (needs_world_box_uv, (sx, sy, sz)) from a material's TexCoord + Mapping nodes."""
    if not mat.use_nodes or mat.node_tree is None:
        return False, (1.0, 1.0, 1.0)
    uses_obj_or_box = False
    scale = (1.0, 1.0, 1.0)
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and getattr(node, "projection", "FLAT") == "BOX":
            uses_obj_or_box = True
        if node.type == "MAPPING":
            s = node.inputs["Scale"].default_value
            scale = (float(s[0]), float(s[1]), float(s[2]))
            vec_in = node.inputs.get("Vector")
            if vec_in and vec_in.is_linked:
                from_sock = vec_in.links[0].from_socket
                if from_sock.node.type == "TEX_COORD" and from_sock.name in ("Object", "Generated"):
                    uses_obj_or_box = True
    return uses_obj_or_box, scale


def _has_world_z_stripe_shader(mat: Any) -> bool:
    """Detect procedural height-band shaders."""
    if not mat.use_nodes or mat.node_tree is None:
        return False
    node_types = [n.type for n in mat.node_tree.nodes]
    return (
        "NEW_GEOMETRY" in node_types
        and "SEPXYZ" in node_types
        and node_types.count("MAP_RANGE") >= 5
    )


def _apply_world_box_uvs(obj: Any, uv_scale: tuple[float, float, float]) -> None:
    """Assign clean world-space triplanar/box-projected UVs to a Blender mesh object."""
    mesh = obj.data
    if mesh is None or len(mesh.polygons) == 0:
        return
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data

    M = obj.matrix_world
    M_rot = M.to_3x3()
    sx, sy, sz = uv_scale
    verts = mesh.vertices

    for poly in mesh.polygons:
        wn = (M_rot @ poly.normal).normalized()
        ax, ay, az = abs(wn.x), abs(wn.y), abs(wn.z)
        for li in poly.loop_indices:
            vidx = mesh.loops[li].vertex_index
            wp = M @ verts[vidx].co
            if az >= ax and az >= ay:
                u, v = wp.x * sx, wp.y * sy
            elif ay >= ax and ay >= az:
                u, v = wp.x * sx, wp.z * sz
            else:
                u, v = wp.y * sy, wp.z * sz
            uv_layer[li].uv = (float(u), float(v))


def _bake_procedural_diffuse_color(obj: Any, mat: Any, tex_size: int, tmp_dir: Path) -> Any | None:
    """Fast 1-sample Cycles DIFFUSE (Color-only) bake for procedural world-Z stripe materials."""
    import bpy

    scene = bpy.context.scene
    orig_engine = scene.render.engine
    orig_samples = getattr(scene.cycles, "samples", 64) if hasattr(scene, "cycles") else 64

    try:
        mesh = obj.data
        if mesh is None or len(mesh.polygons) == 0:
            return None
        # Create dedicated non-overlapping UV map for the baked diffuse color
        bake_uv = mesh.uv_layers.new(name="BakeUV")
        mesh.uv_layers.active = bake_uv

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        # Smart UV project with clean margins
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")

        bake_img = bpy.data.images.new(
            name=f"Baked_{obj.name}", width=tex_size, height=tex_size, alpha=False
        )
        nt = mat.node_tree
        bake_node = nt.nodes.new("ShaderNodeTexImage")
        bake_node.image = bake_img
        for n in nt.nodes:
            n.select = False
        bake_node.select = True
        nt.nodes.active = bake_node

        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.bake.use_pass_direct = False
        scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True
        scene.render.bake.margin = 8

        bpy.ops.object.bake(type="DIFFUSE")
        out_path = tmp_dir / f"baked_{obj.name}.jpg"
        bake_img.filepath_raw = str(out_path)
        bake_img.file_format = "JPEG"
        scene.render.image_settings.quality = 90
        bake_img.save()
        nt.nodes.remove(bake_node)
        loaded = bpy.data.images.load(str(out_path), check_existing=False)
        loaded.colorspace_settings.name = "sRGB"
        return loaded
    except Exception as exc:
        logger.warning(f"Procedural diffuse bake skipped for {obj.name}: {exc}")
        return None
    finally:
        scene.render.engine = orig_engine
        if hasattr(scene, "cycles"):
            scene.cycles.samples = orig_samples


def _prepare_materials_and_uvs_for_gltf(max_tex_size: int, tmp_dir: Path) -> None:
    """Convert Cycles node graphs into crisp, glTF-native Principled BSDF materials + UVs."""
    import bpy

    img_cache: dict[str, np.ndarray] = {}
    normal_img_cache: dict[str, Any] = {}

    # 1. Inspect which materials need world-space box UVs vs procedural Z-stripe bakes
    mat_box_uv: dict[str, tuple[float, float, float]] = {}
    stripe_mats: set[str] = set()
    for mat in bpy.data.materials:
        if mat is None:
            continue
        needs_box, scale = _detect_mapping_info(mat)
        if needs_box:
            mat_box_uv[mat.name] = scale
        if _has_world_z_stripe_shader(mat):
            stripe_mats.add(mat.name)

    # 2. For procedural world-Z stripe materials, clone & bake per mesh
    #    so the yellow horizontal safety stripe exports 100% faithfully into WebGL!
    baked_mat_names: set[str] = set()
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.data is None or not obj.data.materials:
            continue
        mat = obj.data.materials[0]
        if mat is None or mat.name not in stripe_mats:
            continue
        # Ensure unique mesh data if shared before Smart UV projecting
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        baked_img = _bake_procedural_diffuse_color(obj, mat, min(1024, max_tex_size), tmp_dir)
        if baked_img is None:
            continue
        new_mat = bpy.data.materials.new(name=f"{mat.name}_{obj.name}_glTF")
        new_mat.use_nodes = True
        nt = new_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = baked_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.72
        bsdf.inputs["Metallic"].default_value = 0.0
        obj.data.materials[0] = new_mat
        baked_mat_names.add(new_mat.name)

    # 3. Assign world-space box UVs to meshes using box-projected / Object-coord materials
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None or not obj.data.materials:
            continue
        mat = obj.data.materials[0]
        if mat is None or mat.name in baked_mat_names:
            continue
        if mat.name in mat_box_uv:
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            _apply_world_box_uvs(obj, mat_box_uv[mat.name])

    # 4. Rebuild every non-baked material into clean glTF-native Principled BSDF
    for mat in list(bpy.data.materials):
        if mat is None or not mat.use_nodes or mat.node_tree is None or mat.name in baked_mat_names:
            continue

        nt = mat.node_tree
        nodes = nt.nodes

        # Find output node
        out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_node is None or not out_node.inputs["Surface"].is_linked:
            continue
        surf_src = out_node.inputs["Surface"].links[0].from_node

        # Case A: Custom architectural glass (Mix Shader of Transparent + Glossy)
        if surf_src.type == "MIX_SHADER":
            types = {n.type for n in nodes}
            if "BSDF_TRANSPARENT" in types or "BSDF_GLASS" in types:
                nodes.clear()
                out = nodes.new("ShaderNodeOutputMaterial")
                bsdf = nodes.new("ShaderNodeBsdfPrincipled")
                nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
                bsdf.inputs["Base Color"].default_value = (0.72, 0.86, 0.94, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.06
                bsdf.inputs["Metallic"].default_value = 0.0
                if "Alpha" in bsdf.inputs:
                    bsdf.inputs["Alpha"].default_value = 0.18
                if hasattr(mat, "blend_method"):
                    mat.blend_method = "BLEND"
                if hasattr(mat, "surface_render_method"):
                    mat.surface_render_method = "BLENDED"
                continue

        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        # Simple direct single-image decal (already glTF-ready): just downscale if > max_tex_size
        if len(nodes) <= 4 and any(n.type == "TEX_IMAGE" for n in nodes):
            for n in nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    if max(n.image.size[0], n.image.size[1]) > max_tex_size:
                        arr = _image_to_numpy_rgba(n.image, max_tex_size)
                        n.image = _numpy_rgba_to_blender_image(
                            f"{mat.name}_decal", arr, is_non_color=False, tmp_dir=tmp_dir
                        )
            continue

        # Complex Cycles PBR graph -> evaluate exact albedo, roughness, normal, metallic, coat, emission
        albedo_lin, const_col = _eval_color_socket_on_image(
            bsdf.inputs["Base Color"], img_cache, max_tex_size
        )
        rough_arr, rough_val = _eval_roughness_socket(
            bsdf.inputs["Roughness"], img_cache, max_tex_size
        )
        normal_img, normal_str = _find_normal_map_image_and_strength(bsdf)

        metallic = float(bsdf.inputs["Metallic"].default_value) if "Metallic" in bsdf.inputs else 0.0
        coat_w = float(bsdf.inputs["Coat Weight"].default_value) if "Coat Weight" in bsdf.inputs else 0.0
        coat_r = float(bsdf.inputs["Coat Roughness"].default_value) if "Coat Roughness" in bsdf.inputs else 0.1
        emis_col = (
            tuple(float(c) for c in bsdf.inputs["Emission Color"].default_value)
            if "Emission Color" in bsdf.inputs
            else (0.0, 0.0, 0.0, 1.0)
        )
        emis_str = (
            float(bsdf.inputs["Emission Strength"].default_value)
            if "Emission Strength" in bsdf.inputs
            else 0.0
        )

        # Build clean glTF-native node tree
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        new_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(new_bsdf.outputs["BSDF"], out.inputs["Surface"])

        if albedo_lin is not None:
            srgb = _linear_to_srgb(albedo_lin)
            rgba = np.concatenate([srgb, np.ones((*srgb.shape[:2], 1), dtype=np.float32)], axis=-1)
            baked_col_img = _numpy_rgba_to_blender_image(
                f"{mat.name}_BaseColor", rgba, is_non_color=False, jpeg_quality=88, tmp_dir=tmp_dir
            )
            tex_c = nodes.new("ShaderNodeTexImage")
            tex_c.image = baked_col_img
            nt.links.new(tex_c.outputs["Color"], new_bsdf.inputs["Base Color"])
        else:
            new_bsdf.inputs["Base Color"].default_value = const_col

        if rough_arr is not None:
            h, w = rough_arr.shape
            # Pack roughness into G channel (glTF MetallicRoughness convention)
            r_rgba = np.ones((h, w, 4), dtype=np.float32)
            r_rgba[..., 0] = 1.0
            r_rgba[..., 1] = rough_arr
            r_rgba[..., 2] = metallic
            baked_r_img = _numpy_rgba_to_blender_image(
                f"{mat.name}_Roughness", r_rgba, is_non_color=True, tmp_dir=tmp_dir
            )
            tex_r = nodes.new("ShaderNodeTexImage")
            tex_r.image = baked_r_img
            sep = nodes.new("ShaderNodeSeparateColor")
            nt.links.new(tex_r.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], new_bsdf.inputs["Roughness"])
        else:
            new_bsdf.inputs["Roughness"].default_value = rough_val

        new_bsdf.inputs["Metallic"].default_value = metallic
        if "Coat Weight" in new_bsdf.inputs:
            new_bsdf.inputs["Coat Weight"].default_value = coat_w
        if "Coat Roughness" in new_bsdf.inputs:
            new_bsdf.inputs["Coat Roughness"].default_value = coat_r
        if "Emission Color" in new_bsdf.inputs and emis_str > 0.0:
            new_bsdf.inputs["Emission Color"].default_value = emis_col
            new_bsdf.inputs["Emission Strength"].default_value = min(emis_str, 6.0)

        if normal_img is not None and normal_str > 0.01:
            n_key = f"{normal_img.name}@{max_tex_size}"
            if n_key not in normal_img_cache:
                n_arr = _image_to_numpy_rgba(normal_img, max_tex_size)
                normal_img_cache[n_key] = _numpy_rgba_to_blender_image(
                    f"SharedNormal_{normal_img.name}", n_arr, is_non_color=True, tmp_dir=tmp_dir
                )
            tex_n = nodes.new("ShaderNodeTexImage")
            tex_n.image = normal_img_cache[n_key]
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = min(normal_str, 1.2)
            nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], new_bsdf.inputs["Normal"])


def _extract_scene_metadata(blend_path: Path) -> dict[str, Any]:
    """Extract cameras, lights, collections, articulated pivots, bounds, and renders."""
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    aspect = float(scene.render.resolution_x) / max(1.0, float(scene.render.resolution_y))

    # 1. Bounding box of all visible meshes in glTF Y-up coordinates
    mins = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    mesh_count = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_viewport:
            continue
        mesh_count += 1
        for corner in obj.bound_box:
            wp = obj.matrix_world @ Vector(corner)
            gp = _bl_to_gltf_vec((wp.x, wp.y, wp.z))
            mins = np.minimum(mins, gp)
            maxs = np.maximum(maxs, gp)
    if mesh_count == 0:
        mins = np.array([-3.0, 0.0, -3.0])
        maxs = np.array([3.0, 3.0, 3.0])
    center = ((mins + maxs) * 0.5).tolist()
    size = (maxs - mins).tolist()

    # 2. Cameras
    cameras: list[dict[str, Any]] = []
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type != "CAMERA" or obj.data is None:
            continue
        cam_data = obj.data
        pos_bl = obj.matrix_world.translation
        fwd_bl = (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        up_bl = (obj.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()

        # Focus target distance (from DoF if configured, else projection onto scene center!)
        center_bl = Vector((center[0], -center[2], center[1]))
        if cam_data.dof.use_dof and cam_data.dof.focus_distance > 0.2:
            dist = float(cam_data.dof.focus_distance)
        else:
            proj = float((center_bl - pos_bl).dot(fwd_bl))
            dist = proj if proj > 1.0 else 4.0
        tgt_bl = pos_bl + fwd_bl * dist

        # Vertical FOV in degrees matching Blender's horizontal sensor fit
        sensor_w = float(cam_data.sensor_width)
        lens = max(1.0, float(cam_data.lens))
        hfov_rad = 2.0 * math.atan(sensor_w / (2.0 * lens))
        vfov_deg = math.degrees(2.0 * math.atan(math.tan(hfov_rad * 0.5) / max(0.5, aspect)))

        label = obj.name.replace("_", " ").strip()
        cameras.append(
            {
                "name": obj.name,
                "label": label,
                "position": _bl_to_gltf_vec((pos_bl.x, pos_bl.y, pos_bl.z)),
                "target": _bl_to_gltf_vec((tgt_bl.x, tgt_bl.y, tgt_bl.z)),
                "up": _bl_to_gltf_vec((up_bl.x, up_bl.y, up_bl.z)),
                "fov": round(vfov_deg, 2),
                "is_cutaway": "cutaway" in obj.name.lower() or "overview" in obj.name.lower(),
                "is_active": scene.camera is not None and scene.camera.name == obj.name,
            }
        )

    # 3. Lights
    lights: list[dict[str, Any]] = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.data is None:
            continue
        ld = obj.data
        if getattr(ld, "is_portal", False):
            continue
        pos_bl = obj.matrix_world.translation
        dir_bl = (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        lights.append(
            {
                "name": obj.name,
                "type": ld.type,
                "position": _bl_to_gltf_vec((pos_bl.x, pos_bl.y, pos_bl.z)),
                "direction": _bl_to_gltf_vec((dir_bl.x, dir_bl.y, dir_bl.z)),
                "color": [float(ld.color[0]), float(ld.color[1]), float(ld.color[2])],
                "energy": float(ld.energy),
                "size": float(getattr(ld, "size", 0.5)),
            }
        )

    # Also detect Nishita Sky sun elevation/rotation if present in World shader
    sun_info: dict[str, Any] | None = None
    if scene.world and scene.world.use_nodes and scene.world.node_tree:
        for n in scene.world.node_tree.nodes:
            if n.type == "TEX_SKY":
                elev = float(getattr(n, "sun_elevation", math.radians(24.0)))
                rot = float(getattr(n, "sun_rotation", math.radians(152.0)))
                # Direction towards sun in Blender Z-up
                sx = math.cos(elev) * math.sin(rot)
                sy = math.cos(elev) * math.cos(rot)
                sz = math.sin(elev)
                sun_info = {
                    "direction_to_sun": _bl_to_gltf_vec((sx, sy, sz)),
                    "elevation_deg": round(math.degrees(elev), 1),
                    "rotation_deg": round(math.degrees(rot), 1),
                }
                break

    # 4. Collections & Cutaway Tags
    collections_map: dict[str, list[str]] = {}
    object_meta: dict[str, dict[str, Any]] = {}
    cutaway_objects: list[str] = []

    def _collect_recursive(coll: Any, prefix: str = "") -> None:
        cname = f"{prefix}/{coll.name}" if prefix else coll.name
        if coll.name != "Scene Collection":
            names = [o.name for o in coll.objects if o.type in ("MESH", "EMPTY")]
            if names:
                collections_map[cname] = sorted(names)
            for o in coll.objects:
                if o.type not in ("MESH", "EMPTY"):
                    continue
                low = o.name.lower()
                is_ceiling = "ceiling" in cname.lower() or "roof" in low or "truss" in low or "hvac" in low
                is_cutaway_wall = (
                    "south_wall" in low
                    or "west_wall" in low
                    or "column_south" in low
                    or "col_base_south" in low
                    or "sign_bay01" in low
                )
                if is_ceiling or is_cutaway_wall:
                    cutaway_objects.append(o.name)
                mats = [m.name for m in o.data.materials if m] if (o.type == "MESH" and o.data) else []
                dims = [round(float(d), 3) for d in o.dimensions] if o.type == "MESH" else [0.0, 0.0, 0.0]
                object_meta[o.name] = {
                    "collection": cname,
                    "materials": mats,
                    "dimensions_m": dims,
                }
        for child in coll.children:
            _collect_recursive(child, "" if coll.name == "Scene Collection" else cname)

    _collect_recursive(scene.collection)

    # 5. Articulated pivots
    pivots: list[dict[str, Any]] = []
    for obj in bpy.data.objects:
        if obj.type != "EMPTY":
            continue
        low = obj.name.lower()
        has_children = any(o.parent == obj for o in bpy.data.objects)
        if has_children and any(k in low for k in ("hinge", "pivot", "door", "joint", "lid", "drawer")):
            pivots.append(
                {
                    "node_name": obj.name,
                    "label": obj.get("label", obj.name.replace("_", " ")),
                    "axis": "y",  # Blender Z-up revolute hinge becomes Y-up in glTF!
                    "min_deg": 0.0,
                    "max_deg": float(obj.get("max_deg", 90.0)),
                    "sign": float(obj.get("sign", 1.0)),
                    "default_deg": 0.0,
                }
            )

    # 6. Discover sibling renders for side-by-side comparison gallery
    renders: list[dict[str, str]] = []
    render_dirs = [blend_path.parent / "renders", blend_path.parent]
    seen_files: set[Path] = set()
    for rdir in render_dirs:
        if not rdir.is_dir():
            continue
        for p in sorted(rdir.iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and p not in seen_files:
                seen_files.add(p)
                rel = p.relative_to(blend_path.parent).as_posix()
                renders.append(
                    {
                        "name": p.stem.replace("_", " "),
                        "file": p.name,
                        "url": f"/renders/{urllib.parse.quote(rel)}",
                    }
                )

    return {
        "blend_name": blend_path.name,
        "blend_path": str(blend_path),
        "bounds": {"min": mins.tolist(), "max": maxs.tolist(), "center": center, "size": size},
        "cameras": cameras,
        "lights": lights,
        "sun": sun_info,
        "collections": collections_map,
        "cutaway_objects": sorted(set(cutaway_objects)),
        "object_meta": object_meta,
        "pivots": pivots,
        "renders": renders,
    }


def export_blend_for_viewer(
    blend_path: Path,
    cache_dir: Path,
    max_tex_size: int = 1024,
    rebuild: bool = False,
) -> tuple[Path, Path]:
    """Export a ``.blend`` file into a browser-ready ``.glb`` + ``scene_meta.json`` in ``cache_dir``."""
    blend_path = blend_path.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    glb_path = cache_dir / f"{blend_path.stem}.glb"
    meta_path = cache_dir / f"{blend_path.stem}_meta.json"

    blend_mtime = blend_path.stat().st_mtime
    if (
        not rebuild
        and glb_path.exists()
        and meta_path.exists()
        and glb_path.stat().st_mtime >= blend_mtime
        and meta_path.stat().st_mtime >= blend_mtime
    ):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("max_tex_size") == max_tex_size and meta.get("exporter_version") == 1:
                logger.info(f"Using cached GLB export: {glb_path}")
                return glb_path, meta_path
        except Exception:
            pass

    t0 = time.perf_counter()
    logger.info(f"Opening {blend_path.name} and preparing PBR materials for WebGL...")
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    # Extract scene metadata BEFORE mutating materials
    meta = _extract_scene_metadata(blend_path)
    meta["max_tex_size"] = max_tex_size
    meta["exporter_version"] = 1

    tmp_tex_dir = cache_dir / "_tmp_textures"
    if tmp_tex_dir.exists():
        shutil.rmtree(tmp_tex_dir)
    tmp_tex_dir.mkdir(parents=True, exist_ok=True)

    try:
        _prepare_materials_and_uvs_for_gltf(max_tex_size=max_tex_size, tmp_dir=tmp_tex_dir)

        logger.info(f"Exporting textured GLB -> {glb_path} ...")
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            use_selection=False,
            export_yup=True,
            export_apply=False,  # Preserve articulated Empty pivot transforms!
            export_texcoords=True,
            export_normals=True,
            export_tangents=False,
            export_materials="EXPORT",
            export_image_format="AUTO",
            export_jpeg_quality=88,
            export_cameras=False,
            export_lights=False,
            export_extras=True,
        )
    finally:
        shutil.rmtree(tmp_tex_dir, ignore_errors=True)

    meta["glb_url"] = f"/scene/{urllib.parse.quote(glb_path.name)}"
    meta["glb_size_mb"] = round(glb_path.stat().st_size / (1024.0 * 1024.0), 2)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    logger.info(
        f"Exported {glb_path.name} ({meta['glb_size_mb']} MB, "
        f"{len(meta['cameras'])} cameras, {len(meta['pivots'])} pivots, "
        f"{len(meta['renders'])} renders) in {elapsed:.1f}s"
    )
    return glb_path, meta_path


# ---------------------------------------------------------------------------
# Local HTTP Server
# ---------------------------------------------------------------------------
def _pick_free_port(preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 25), 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


def serve_viewer(
    blend_path: Path,
    glb_path: Path,
    meta_path: Path,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Serve the interactive Three.js viewer UI and scene assets on localhost."""
    if not VIEWER_HTML_PATH.exists():
        raise FileNotFoundError(f"Viewer UI template missing: {VIEWER_HTML_PATH}")

    blend_dir = blend_path.parent.resolve()
    cache_dir = glb_path.parent.resolve()

    class ViewerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal output crisp

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self._send_bytes(b"Not Found", "text/plain", status=404)
                return
            data = path.read_bytes()
            self._send_bytes(data, content_type, status=200)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path

            if route in ("/", "/index.html"):
                self._send_file(VIEWER_HTML_PATH, "text/html; charset=utf-8")
                return

            if route == "/api/meta":
                self._send_file(meta_path, "application/json; charset=utf-8")
                return

            if route.startswith("/scene/"):
                rel = urllib.parse.unquote(route[len("/scene/") :])
                target = (cache_dir / rel).resolve()
                if cache_dir in target.parents and target.is_file():
                    self._send_file(target, "model/gltf-binary")
                    return
                self._send_bytes(b"Not Found", "text/plain", status=404)
                return

            if route.startswith("/renders/"):
                rel = urllib.parse.unquote(route[len("/renders/") :])
                target = (blend_dir / rel).resolve()
                if blend_dir in target.parents and target.is_file():
                    ext = target.suffix.lower()
                    ctype = (
                        "image/png"
                        if ext == ".png"
                        else ("image/webp" if ext == ".webp" else "image/jpeg")
                    )
                    self._send_file(target, ctype)
                    return
                self._send_bytes(b"Not Found", "text/plain", status=404)
                return

            self._send_bytes(b"Not Found", "text/plain", status=404)

    class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    actual_port = _pick_free_port(port)
    url = f"http://127.0.0.1:{actual_port}/"

    with ReusableTCPServer(("127.0.0.1", actual_port), ViewerHandler) as httpd:
        print(f"\n  SceneSmith 3D Blend Visualizer running at:  {url}")
        print(f"  Scene: {blend_path}")
        print("  Press Ctrl+C to stop.\n", flush=True)
        if open_browser:
            def _open() -> None:
                time.sleep(0.35)
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            threading.Thread(target=_open, daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down visualizer.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and visualize any Blender (.blend) scene in an interactive local 3D web viewer."
    )
    parser.add_argument("blend_file", type=Path, help="Path to the .blend file to visualize.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765).")
    parser.add_argument(
        "--max-tex-size",
        type=int,
        default=1024,
        help="Maximum texture resolution in pixels for browser GLB (default: 1024; try 2048 for sharper zoom).",
    )
    parser.add_argument("--rebuild", action="store_true", help="Force re-exporting cached GLB.")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only export the GLB + metadata without starting the HTTP server.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the server without automatically opening a browser tab.",
    )
    args = parser.parse_args()

    blend_path = args.blend_file.resolve()
    if not blend_path.exists():
        parser.error(f"Blend file not found: {blend_path}")

    cache_dir = blend_path.parent / ".viewer_cache"
    glb_path, meta_path = export_blend_for_viewer(
        blend_path=blend_path,
        cache_dir=cache_dir,
        max_tex_size=args.max_tex_size,
        rebuild=args.rebuild,
    )
    if args.export_only:
        print(json.dumps({"glb": str(glb_path), "meta": str(meta_path)}, indent=2))
        return

    serve_viewer(
        blend_path=blend_path,
        glb_path=glb_path,
        meta_path=meta_path,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
