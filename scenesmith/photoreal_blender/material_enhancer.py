"""Photorealistic Blender Cycles shader enhancement for AmbientCG & generated meshes.

Upgrades materials imported from glTF/AmbientCG to photographic Cycles shaders:
1. Full AmbientCG PBR wiring (Color sRGB + AmbientOcclusion multiply + Roughness
   with macro anti-tiling noise breakup + NormalGL + Metalness + Displacement bump).
2. VLM-material-guided Principled BSDF look-dev for SAM3D / Hunyuan3D assets
   (realistic metallic, roughness range, IOR, coat, sheen, subsurface, procedural
   micro-bump, and Cycles Ambient Occlusion crevice grounding).
3. Physically clean thin architectural glass (shadow-ray transparent pass-through
   so Nishita sunlight illuminates interiors without caustics noise).
4. Blender 4.5–safe smooth shading & subtle edge bevels.
"""

from __future__ import annotations

import logging
import math
import re

from pathlib import Path
from typing import Any

import bpy

from scenesmith.agent_utils.materials import infer_material_from_name

console_logger = logging.getLogger(__name__)


# Material presets for generated meshes whose glTF only carries baked RGB albedo.
MATERIAL_LOOKDEV_PRESETS: dict[str, dict[str, Any]] = {
    "wood": {
        "metallic": 0.0,
        "roughness_min": 0.38,
        "roughness_max": 0.68,
        "ior": 1.5,
        "coat_weight": 0.12,
        "coat_roughness": 0.25,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.08,
        "bump_scale": 45.0,
    },
    "wood_floor": {
        "metallic": 0.0,
        "roughness_min": 0.28,
        "roughness_max": 0.55,
        "ior": 1.5,
        "coat_weight": 0.18,
        "coat_roughness": 0.22,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.06,
        "bump_scale": 30.0,
    },
    "metal": {
        "metallic": 0.90,
        "roughness_min": 0.18,
        "roughness_max": 0.38,
        "ior": 1.5,
        "coat_weight": 0.0,
        "coat_roughness": 0.1,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.03,
        "bump_scale": 90.0,
    },
    "painted_metal": {
        "metallic": 0.0,
        "roughness_min": 0.32,
        "roughness_max": 0.54,
        "ior": 1.5,
        "coat_weight": 0.16,
        "coat_roughness": 0.26,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.04,
        "bump_scale": 380.0,
    },
    "steel": {
        "metallic": 0.94,
        "roughness_min": 0.16,
        "roughness_max": 0.34,
        "ior": 1.5,
        "coat_weight": 0.0,
        "coat_roughness": 0.1,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.025,
        "bump_scale": 100.0,
    },
    "aluminum": {
        "metallic": 0.94,
        "roughness_min": 0.18,
        "roughness_max": 0.36,
        "ior": 1.5,
        "coat_weight": 0.0,
        "coat_roughness": 0.1,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.025,
        "bump_scale": 100.0,
    },
    "plastic": {
        "metallic": 0.0,
        "roughness_min": 0.28,
        "roughness_max": 0.50,
        "ior": 1.49,
        "coat_weight": 0.15,
        "coat_roughness": 0.20,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.03,
        "bump_strength": 0.03,
        "bump_scale": 80.0,
    },
    "hdpe_plastic": {
        "metallic": 0.0,
        "roughness_min": 0.32,
        "roughness_max": 0.52,
        "ior": 1.52,
        "coat_weight": 0.10,
        "coat_roughness": 0.25,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.04,
        "bump_strength": 0.04,
        "bump_scale": 75.0,
    },
    "ceramic": {
        "metallic": 0.0,
        "roughness_min": 0.10,
        "roughness_max": 0.26,
        "ior": 1.52,
        "coat_weight": 0.50,
        "coat_roughness": 0.08,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.02,
        "bump_strength": 0.02,
        "bump_scale": 60.0,
    },
    "glass": {
        "metallic": 0.0,
        "roughness_min": 0.02,
        "roughness_max": 0.08,
        "ior": 1.52,
        "coat_weight": 0.2,
        "coat_roughness": 0.02,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.0,
        "bump_scale": 50.0,
    },
    "fabric": {
        "metallic": 0.0,
        "roughness_min": 0.80,
        "roughness_max": 0.96,
        "ior": 1.45,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.65,
        "subsurface_weight": 0.02,
        "bump_strength": 0.14,
        "bump_scale": 160.0,
    },
    "carpet": {
        "metallic": 0.0,
        "roughness_min": 0.85,
        "roughness_max": 0.98,
        "ior": 1.45,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.55,
        "subsurface_weight": 0.0,
        "bump_strength": 0.20,
        "bump_scale": 180.0,
    },
    "leather": {
        "metallic": 0.0,
        "roughness_min": 0.35,
        "roughness_max": 0.60,
        "ior": 1.5,
        "coat_weight": 0.15,
        "coat_roughness": 0.25,
        "sheen_weight": 0.20,
        "subsurface_weight": 0.02,
        "bump_strength": 0.10,
        "bump_scale": 120.0,
    },
    "cardboard": {
        "metallic": 0.0,
        "roughness_min": 0.78,
        "roughness_max": 0.94,
        "ior": 1.48,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.08,
        "subsurface_weight": 0.0,
        "bump_strength": 0.12,
        "bump_scale": 110.0,
    },
    "paper": {
        "metallic": 0.0,
        "roughness_min": 0.80,
        "roughness_max": 0.95,
        "ior": 1.48,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.05,
        "subsurface_weight": 0.02,
        "bump_strength": 0.05,
        "bump_scale": 140.0,
    },
    "concrete": {
        "metallic": 0.0,
        "roughness_min": 0.65,
        "roughness_max": 0.88,
        "ior": 1.52,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.14,
        "bump_scale": 40.0,
    },
    "plaster": {
        "metallic": 0.0,
        "roughness_min": 0.78,
        "roughness_max": 0.92,
        "ior": 1.5,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.06,
        "bump_scale": 65.0,
    },
    "stone": {
        "metallic": 0.0,
        "roughness_min": 0.52,
        "roughness_max": 0.82,
        "ior": 1.55,
        "coat_weight": 0.05,
        "coat_roughness": 0.3,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.15,
        "bump_scale": 45.0,
    },
    "tile": {
        "metallic": 0.0,
        "roughness_min": 0.20,
        "roughness_max": 0.42,
        "ior": 1.52,
        "coat_weight": 0.35,
        "coat_roughness": 0.12,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.05,
        "bump_scale": 35.0,
    },
    "rubber": {
        "metallic": 0.0,
        "roughness_min": 0.62,
        "roughness_max": 0.84,
        "ior": 1.52,
        "coat_weight": 0.0,
        "coat_roughness": 0.5,
        "sheen_weight": 0.0,
        "subsurface_weight": 0.0,
        "bump_strength": 0.08,
        "bump_scale": 100.0,
    },
    "fruit": {
        "metallic": 0.0,
        "roughness_min": 0.30,
        "roughness_max": 0.55,
        "ior": 1.45,
        "coat_weight": 0.25,
        "coat_roughness": 0.22,
        "sheen_weight": 0.08,
        "subsurface_weight": 0.15,
        "bump_strength": 0.07,
        "bump_scale": 110.0,
    },
}


def _set_input_if_present(node: bpy.types.Node, name: str, value: Any) -> None:
    if name in node.inputs:
        node.inputs[name].default_value = value


def _load_image_cached(path: Path, colorspace: str = "sRGB") -> bpy.types.Image | None:
    if not path.exists():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def _find_texture_in_dir(mat_dir: Path, keywords: tuple[str, ...]) -> Path | None:
    if not mat_dir.exists() or not mat_dir.is_dir():
        return None
    for kw in keywords:
        for ext in (".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"):
            matches = list(mat_dir.glob(f"*_{kw}{ext}"))
            if matches:
                return matches[0]
    for f in sorted(mat_dir.iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        low = f.stem.lower()
        if any(kw.lower() in low for kw in keywords):
            return f
    return None


def apply_smooth_shading_and_bevel(
    obj: bpy.types.Object,
    is_architectural: bool = False,
    add_bevel: bool = False,
    bevel_width_m: float = 0.004,
) -> None:
    """Apply clean Blender 4.5 smooth shading and optional micro-bevel."""
    if obj.type != "MESH" or obj.data is None:
        return
    mesh: bpy.types.Mesh = obj.data
    if len(mesh.polygons) == 0:
        return

    if is_architectural:
        # Architectural boxes look cleanest with flat faces + tiny edge bevel so
        # light catches corners realistically without curved-wall shading artifacts.
        mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
    else:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    # Round sharp edges on simple hard surfaces before splitting normals. Avoid
    # beveling dense reconstructions, where triangle edges are surface detail.
    if add_bevel and len(mesh.edges) <= 2000:
        bev = obj.modifiers.new(name="PhotorealBevel", type="BEVEL")
        bev.width = bevel_width_m / max(1e-6, *map(abs, obj.scale))
        bev.segments = 3
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(40.0)
        bev.harden_normals = not is_architectural
    if not is_architectural and len(mesh.polygons) >= 12:
        split = obj.modifiers.new(name="AutoSmoothSplit", type="EDGE_SPLIT")
        split.use_edge_angle = True
        split.split_angle = math.radians(35.0)
    mesh.update()


def build_full_ambientcg_material(
    name: str,
    material_dir: Path,
    uv_scale_multiplier: float = 1.0,
    anti_tiling_strength: float = 0.10,
    concrete_floor: bool = False,
    coated_wall: bool = False,
) -> bpy.types.Material:
    """Build a Cycles Principled BSDF shader wiring all AmbientCG maps + breakup."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (550, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-800, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-600, 0)
    mapping.inputs["Scale"].default_value = (
        uv_scale_multiplier,
        uv_scale_multiplier,
        uv_scale_multiplier,
    )
    links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    color_path = _find_texture_in_dir(material_dir, ("Color", "Albedo", "Diffuse"))
    ao_path = _find_texture_in_dir(material_dir, ("AmbientOcclusion", "AO"))
    rough_path = _find_texture_in_dir(material_dir, ("Roughness",))
    normal_path = _find_texture_in_dir(material_dir, ("NormalGL", "Normal"))
    metal_path = _find_texture_in_dir(material_dir, ("Metalness", "Metallic"))
    disp_path = _find_texture_in_dir(material_dir, ("Displacement", "Height"))

    # Macro-scale noise breakup (world/object coords) eliminates tiling seams on large rooms.
    macro_noise = nodes.new("ShaderNodeTexNoise")
    macro_noise.location = (-450, -450)
    macro_noise.inputs["Scale"].default_value = 0.65
    macro_noise.inputs["Detail"].default_value = 4.0
    macro_noise.inputs["Roughness"].default_value = 0.6
    links.new(tex_coord.outputs["Object"], macro_noise.inputs["Vector"])

    # Color + AO + subtle macro tonal variation.
    if color_path:
        color_tex = nodes.new("ShaderNodeTexImage")
        color_tex.location = (-250, 320)
        color_tex.image = _load_image_cached(color_path, "sRGB")
        links.new(mapping.outputs["Vector"], color_tex.inputs["Vector"])
        color_socket = color_tex.outputs["Color"]

        if ao_path:
            ao_tex = nodes.new("ShaderNodeTexImage")
            ao_tex.location = (-250, 560)
            ao_tex.image = _load_image_cached(ao_path, "Non-Color")
            links.new(mapping.outputs["Vector"], ao_tex.inputs["Vector"])
            mix_ao = nodes.new("ShaderNodeMix")
            mix_ao.data_type = "RGBA"
            mix_ao.blend_type = "MULTIPLY"
            mix_ao.location = (80, 380)
            mix_ao.inputs["Factor"].default_value = 0.35
            links.new(color_socket, mix_ao.inputs[6])
            links.new(ao_tex.outputs["Color"], mix_ao.inputs[7])
            color_socket = mix_ao.outputs[2]

        # Subtle macro value variation (~5%) to break up large-surface repetition.
        if anti_tiling_strength > 0:
            hsv = nodes.new("ShaderNodeHueSaturation")
            hsv.location = (280, 320)
            map_val = nodes.new("ShaderNodeMapRange")
            map_val.location = (60, -420)
            map_val.inputs["To Min"].default_value = 1.0 - anti_tiling_strength * 0.5
            map_val.inputs["To Max"].default_value = 1.0 + anti_tiling_strength * 0.5
            links.new(macro_noise.outputs["Fac"], map_val.inputs["Value"])
            links.new(map_val.outputs["Result"], hsv.inputs["Value"])
            links.new(color_socket, hsv.inputs["Color"])
            color_socket = hsv.outputs["Color"]

        links.new(color_socket, bsdf.inputs["Base Color"])

    # Roughness + macro sheen breakup.
    if rough_path:
        rough_tex = nodes.new("ShaderNodeTexImage")
        rough_tex.location = (-250, 40)
        rough_tex.image = _load_image_cached(rough_path, "Non-Color")
        links.new(mapping.outputs["Vector"], rough_tex.inputs["Vector"])
        if anti_tiling_strength > 0:
            map_r = nodes.new("ShaderNodeMapRange")
            map_r.location = (60, -240)
            map_r.inputs["To Min"].default_value = -anti_tiling_strength * 0.8
            map_r.inputs["To Max"].default_value = anti_tiling_strength * 0.8
            links.new(macro_noise.outputs["Fac"], map_r.inputs["Value"])
            add_r = nodes.new("ShaderNodeMath")
            add_r.operation = "ADD"
            add_r.use_clamp = True
            add_r.location = (280, 40)
            links.new(rough_tex.outputs["Color"], add_r.inputs[0])
            links.new(map_r.outputs["Result"], add_r.inputs[1])
            links.new(add_r.outputs["Value"], bsdf.inputs["Roughness"])
        else:
            links.new(rough_tex.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        _set_input_if_present(bsdf, "Roughness", 0.65)

    # Metalness.
    if metal_path:
        metal_tex = nodes.new("ShaderNodeTexImage")
        metal_tex.location = (-250, -200)
        metal_tex.image = _load_image_cached(metal_path, "Non-Color")
        links.new(mapping.outputs["Vector"], metal_tex.inputs["Vector"])
        links.new(metal_tex.outputs["Color"], bsdf.inputs["Metallic"])

    # Normal + optional Displacement micro-bump.
    normal_socket = None
    if normal_path:
        norm_tex = nodes.new("ShaderNodeTexImage")
        norm_tex.location = (-250, -450)
        norm_tex.image = _load_image_cached(normal_path, "Non-Color")
        links.new(mapping.outputs["Vector"], norm_tex.inputs["Vector"])
        norm_map = nodes.new("ShaderNodeNormalMap")
        norm_map.location = (100, -450)
        norm_map.inputs["Strength"].default_value = 0.85
        links.new(norm_tex.outputs["Color"], norm_map.inputs["Color"])
        normal_socket = norm_map.outputs["Normal"]

    if disp_path:
        disp_tex = nodes.new("ShaderNodeTexImage")
        disp_tex.location = (-250, -700)
        disp_tex.image = _load_image_cached(disp_path, "Non-Color")
        links.new(mapping.outputs["Vector"], disp_tex.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.location = (300, -550)
        bump.inputs["Strength"].default_value = 0.18
        bump.inputs["Distance"].default_value = 0.008
        links.new(disp_tex.outputs["Color"], bump.inputs["Height"])
        if normal_socket is not None:
            links.new(normal_socket, bump.inputs["Normal"])
        normal_socket = bump.outputs["Normal"]

    if normal_socket is not None:
        links.new(normal_socket, bsdf.inputs["Normal"])

    if concrete_floor:
        _finish_concrete_floor(mat, bsdf, macro_noise.outputs["Fac"])
    if coated_wall:
        _finish_lower_wall(mat, bsdf)
    return mat


def _remap(tree, source, start, end, low, high, location):
    node = tree.nodes.new("ShaderNodeMapRange")
    node.location = location
    for key, value in zip(
        ("From Min", "From Max", "To Min", "To Max"), (start, end, low, high)
    ):
        node.inputs[key].default_value = value
    tree.links.new(source, node.inputs["Value"])
    return node.outputs["Result"]


def _finish_concrete_floor(mat, bsdf, noise):
    """Meter-scale slab joints and mottled sealer over the original concrete maps."""
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    position = nodes.new("ShaderNodeNewGeometry")
    position.location = (-800, -950)
    joints = nodes.new("ShaderNodeTexBrick")
    joints.location = (-560, -950)
    joints.label = "Concrete control joints"
    joints.offset = 0
    for key, value in (
        ("Scale", 1.0),
        ("Brick Width", 2.8),
        ("Row Height", 2.8),
        ("Mortar Size", 0.003),
        ("Mortar Smooth", 0.65),
    ):
        joints.inputs[key].default_value = value
    links.new(position.outputs["Position"], joints.inputs["Vector"])
    base = bsdf.inputs["Base Color"]
    tint = nodes.new("ShaderNodeHueSaturation")
    tint.location = (520, 450)
    if base.is_linked:
        links.new(base.links[0].from_socket, tint.inputs["Color"])
    else:
        tint.inputs["Color"].default_value = base.default_value
    links.new(
        _remap(tree, noise, 0.2, 0.8, 0.23, 0.55, (290, 650)), tint.inputs["Value"]
    )
    mix = nodes.new("ShaderNodeMixRGB")
    mix.location = (740, 410)
    links.new(joints.outputs["Fac"], mix.inputs[0])
    links.new(tint.outputs["Color"], mix.inputs[1])
    mix.inputs[2].default_value = (0.035, 0.033, 0.03, 1)
    links.new(mix.outputs[0], base)
    rough = bsdf.inputs["Roughness"]
    if rough.is_linked:
        finish = _remap(
            tree, rough.links[0].from_socket, 0.25, 0.95, 0.24, 0.63, (510, -110)
        )
        links.new(finish, rough)
    bump = nodes.new("ShaderNodeBump")
    bump.location = (520, -640)
    bump.invert = True
    bump.inputs["Distance"].default_value = 0.0025
    bump.inputs["Strength"].default_value = 0.5
    normal = bsdf.inputs["Normal"]
    if normal.is_linked:
        links.new(normal.links[0].from_socket, bump.inputs["Normal"])
    links.new(joints.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], normal)
    bsdf.location.x += 460
    bsdf.outputs[0].links[0].to_node.location.x += 460


def _finish_lower_wall(mat, bsdf):
    """Apply a continuous washable dado over industrial plaster, retaining its grain."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    position = nodes.new("ShaderNodeNewGeometry")
    position.location = (-760, 960)
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    xyz.location = (-510, 940)
    links.new(position.outputs["Position"], xyz.inputs["Vector"])
    height = _remap(mat.node_tree, xyz.outputs["Z"], 0, 1.2, 0, 1, (-300, 930))
    paint = nodes.new("ShaderNodeValToRGB")
    paint.location = (-50, 900)
    ramp = paint.color_ramp
    ramp.interpolation = "CONSTANT"
    ramp.elements[0].color = (0.32, 0.41, 0.47, 1)
    ramp.elements.new(0.82).color = (0.15, 0.22, 0.27, 1)
    ramp.elements.new(0.86).color = (1, 1, 1, 1)
    links.new(height, paint.inputs[0])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.location = (520, 510)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    color = bsdf.inputs["Base Color"]
    if color.is_linked:
        links.new(color.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = color.default_value
    links.new(paint.outputs["Color"], mix.inputs[2])
    links.new(mix.outputs[0], color)


def build_architectural_glass_material(
    name: str = "ArchitecturalGlass",
) -> bpy.types.Material:
    """Create thin Cycles architectural glass that lets sunlight through cleanly."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    light_path = nodes.new("ShaderNodeLightPath")
    light_path.location = (-200, 260)

    fresnel = nodes.new("ShaderNodeFresnel")
    fresnel.location = (-200, 40)
    fresnel.inputs["IOR"].default_value = 1.52

    transparent = nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (0, -80)
    transparent.inputs["Color"].default_value = (0.96, 0.99, 0.99, 1.0)

    glossy = nodes.new("ShaderNodeBsdfGlossy")
    glossy.location = (0, -220)
    glossy.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)
    glossy.inputs["Roughness"].default_value = 0.02

    glass_mix = nodes.new("ShaderNodeMixShader")
    glass_mix.location = (220, -100)
    links.new(fresnel.outputs["Fac"], glass_mix.inputs["Fac"])
    links.new(transparent.outputs["BSDF"], glass_mix.inputs[1])
    links.new(glossy.outputs["BSDF"], glass_mix.inputs[2])

    # Shadow rays pass straight through as transparent so sunlight enters cleanly.
    shadow_mix = nodes.new("ShaderNodeMixShader")
    shadow_mix.location = (420, 40)
    links.new(light_path.outputs["Is Shadow Ray"], shadow_mix.inputs["Fac"])
    links.new(glass_mix.outputs["Shader"], shadow_mix.inputs[1])
    links.new(transparent.outputs["BSDF"], shadow_mix.inputs[2])
    links.new(shadow_mix.outputs["Shader"], out.inputs["Surface"])
    return mat


_METALS = {"metal", "steel", "aluminum"}


def _surface_kind(mat, bsdf, physical_material, part, description):
    """Prefer explicit surface labels over the bulk material used for dynamics."""
    name = re.sub(r"[_.-]+", " ", mat.name.lower())
    if re.search(r"\b(glass|glazing|pane)\b", name):
        return "glass"
    if re.search(r"\b(painted|enamel|powder coat)\b", name):
        return "painted_metal"
    material = infer_material_from_name(name, default="")
    if material in MATERIAL_LOOKDEV_PRESETS:
        return material
    material = physical_material.lower()
    # Older articulated exports use wood when no material was detected.
    if material == "wood" and description:
        # Use the primary object description, not incidental materials in
        # placement instructions or neighboring objects.
        subject = re.split(r"\b(?:with|on|beside)\b|[.,;]", description.lower())[0]
        material = infer_material_from_name(subject, default=material)
    if material not in MATERIAL_LOOKDEV_PRESETS:
        material = infer_material_from_name(material, default="wood")
    if material not in MATERIAL_LOOKDEV_PRESETS:
        material = "wood"
    base = bsdf.inputs["Base Color"]
    if base.is_linked:
        return material
    rgb = base.default_value[:3]
    if (
        not bsdf.inputs["Alpha"].is_linked
        and min(mat.diffuse_color[3], bsdf.inputs["Alpha"].default_value) < 0.8
        and re.search(r"glass|glaz|window|pane", part + " " + description, re.I)
    ):
        return "glass"
    if max(rgb) < 0.18 and re.search(r"wheel|tire|tyre|grip|rubber|gasket", part, re.I):
        return "rubber"
    if material in _METALS and max(rgb) - min(rgb) > 0.20:
        return "painted_metal"
    return material


def _finish_generated_surface(tree, bsdf, kind, color, description):
    """Infer missing surface detail from albedo while preserving supplied PBR maps."""
    nodes, links = tree.nodes, tree.links
    if kind in _METALS and color is not None and not bsdf.inputs["Metallic"].is_linked:
        # Saturated coatings on an otherwise metallic asset are dielectric.
        hsv = nodes.new("ShaderNodeSeparateColor")
        hsv.mode = "HSV"
        hsv.location = (-530, 640)
        links.new(color, hsv.inputs[0])
        bare = _remap(tree, hsv.outputs[1], 0.16, 0.55, 0.82, 0.0, (-270, 660))
        links.new(bare, bsdf.inputs["Metallic"])
    if kind != "cardboard":
        return
    if color is not None and "tape" in description.lower():
        # Lighter strips on sealed kraft packaging catch narrow specular highlights.
        hsv = nodes.new("ShaderNodeSeparateColor")
        hsv.mode = "HSV"
        hsv.location = (-980, 1250)
        links.new(color, hsv.inputs[0])
        tape = _remap(tree, hsv.outputs[2], 0.60, 0.72, 0, 0.78, (-720, 1250))
        links.new(tape, bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.2
    # Physical-scale pulp grain with a different tint on each reused carton.
    info = nodes.new("ShaderNodeObjectInfo")
    info.location = (-980, 710)
    grain = nodes.new("ShaderNodeTexNoise")
    grain.location = (-530, 800)
    grain.inputs["Scale"].default_value = 420.0
    grain.inputs["Detail"].default_value = 2.0
    pos = nodes.new("ShaderNodeNewGeometry")
    pos.location = (-770, 1000)
    links.new(pos.outputs["Position"], grain.inputs["Vector"])
    tint = nodes.new("ShaderNodeHueSaturation")
    tint.location = (290, 420)
    base = bsdf.inputs["Base Color"]
    links.new(base.links[0].from_socket, tint.inputs["Color"])
    links.new(
        _remap(tree, grain.outputs["Fac"], 0.14, 0.86, 0.55, 1.05, (-240, 860)),
        tint.inputs["Value"],
    )
    links.new(
        _remap(tree, info.outputs["Random"], 0, 1, 0.86, 1.18, (-240, 630)),
        tint.inputs["Saturation"],
    )
    links.new(tint.outputs["Color"], base)


def enhance_object_materials_for_cycles(
    mesh_objects: list[bpy.types.Object],
    physical_material: str = "wood",
    is_window: bool = False,
    ambientcg_dir: Path | None = None,
    description: str = "",
    is_floor: bool = False,
    coated_wall: bool = False,
) -> None:
    """Upgrade imported Blender object materials for photorealistic Cycles rendering."""
    if ambientcg_dir is not None and ambientcg_dir.exists():
        pbr_mat = build_full_ambientcg_material(
            name=f"PBR_{ambientcg_dir.name}",
            material_dir=ambientcg_dir,
            concrete_floor=is_floor and "concrete" in ambientcg_dir.name.lower(),
            coated_wall=coated_wall and "plaster" in ambientcg_dir.name.lower(),
        )
        for obj in mesh_objects:
            if obj.type != "MESH" or obj.data is None:
                continue
            obj.data.materials.clear()
            obj.data.materials.append(pbr_mat)
        return

    glass_mat = None
    for obj in mesh_objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        for slot_idx, mat in enumerate(obj.data.materials):
            if mat is None:
                continue
            if mat.get("scenesmith_surface"):
                continue

            mat.use_nodes = True
            mat.use_backface_culling = False
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links

            bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            # Do not replace authored maps, glass, or transmissions on retrieved assets.
            if (
                any(
                    bsdf.inputs[k].is_linked
                    for k in ("Metallic", "Roughness", "Normal", "Transmission Weight")
                )
                or bsdf.inputs["Transmission Weight"].default_value
            ):
                continue
            kind = _surface_kind(
                mat,
                bsdf,
                "painted_metal" if is_window else physical_material,
                obj.name,
                description,
            )
            if kind == "glass":
                if glass_mat is None:
                    glass_mat = build_architectural_glass_material()
                obj.data.materials[slot_idx] = glass_mat
                continue
            if mat.users > 1:
                mat = mat.copy()
                obj.data.materials[slot_idx] = mat
                nodes = mat.node_tree.nodes
                links = mat.node_tree.links
                bsdf = nodes[bsdf.name]
            mat["scenesmith_surface"] = kind
            preset = MATERIAL_LOOKDEV_PRESETS[kind]

            # Apply physically grounded material parameters without overriding
            # authored PBR textures (e.g. from ArtVIP / HSSD / AmbientCG).
            if not bsdf.inputs["Metallic"].is_linked:
                _set_input_if_present(bsdf, "Metallic", preset["metallic"])
            _set_input_if_present(bsdf, "IOR", preset["ior"])
            _set_input_if_present(bsdf, "Coat Weight", preset["coat_weight"])
            _set_input_if_present(bsdf, "Coat Roughness", preset["coat_roughness"])
            _set_input_if_present(bsdf, "Sheen Weight", preset["sheen_weight"])
            _set_input_if_present(
                bsdf, "Subsurface Weight", preset["subsurface_weight"]
            )

            tex_coord = nodes.new("ShaderNodeTexCoord")
            tex_coord.location = (-900, -300)

            # Ground objects visually with subtle Cycles Ambient Occlusion in crevices.
            base_in = bsdf.inputs["Base Color"]
            ao_node = nodes.new("ShaderNodeAmbientOcclusion")
            ao_node.samples = 8
            ao_node.inputs["Distance"].default_value = 0.14
            ao_node.location = (-250, 340)

            mix_ao = nodes.new("ShaderNodeMix")
            mix_ao.data_type = "RGBA"
            mix_ao.blend_type = "MULTIPLY"
            mix_ao.inputs["Factor"].default_value = 0.22
            mix_ao.location = (50, 260)

            src_socket = None
            if base_in.is_linked:
                src_socket = base_in.links[0].from_socket
                links.remove(base_in.links[0])
                links.new(src_socket, mix_ao.inputs[6])
            else:
                mix_ao.inputs[6].default_value = tuple(base_in.default_value)
            links.new(ao_node.outputs["Color"], mix_ao.inputs[7])
            links.new(mix_ao.outputs[2], base_in)
            _finish_generated_surface(
                mat.node_tree, bsdf, kind, src_socket, description
            )

            # If roughness is unlinked (typical of SAM3D / Hunyuan3D baked-albedo GLTFs),
            # synthesize tactile micro-roughness variation in the material's physical band.
            rough_in = bsdf.inputs["Roughness"]
            if not rough_in.is_linked:
                noise_r = nodes.new("ShaderNodeTexNoise")
                noise_r.location = (-500, -180)
                noise_r.inputs["Scale"].default_value = preset["bump_scale"] * 0.4
                noise_r.inputs["Detail"].default_value = 5.0
                noise_r.inputs["Roughness"].default_value = 0.65
                links.new(tex_coord.outputs["Object"], noise_r.inputs["Vector"])

                map_r = nodes.new("ShaderNodeMapRange")
                map_r.location = (-220, -180)
                finish = (
                    MATERIAL_LOOKDEV_PRESETS["painted_metal"]
                    if kind in _METALS and src_socket is not None
                    else preset
                )
                map_r.inputs["To Min"].default_value = finish["roughness_min"]
                map_r.inputs["To Max"].default_value = finish["roughness_max"]
                links.new(noise_r.outputs["Fac"], map_r.inputs["Value"])
                links.new(map_r.outputs["Result"], rough_in)

            # If normal is unlinked, add subtle procedural micro-grain bump so surfaces
            # respond realistically to directional light under Cycles.
            normal_in = bsdf.inputs["Normal"]
            if not normal_in.is_linked and preset["bump_strength"] > 0.0:
                noise_b = nodes.new("ShaderNodeTexNoise")
                noise_b.location = (-500, -450)
                noise_b.inputs["Scale"].default_value = preset["bump_scale"]
                noise_b.inputs["Detail"].default_value = 6.0
                noise_b.inputs["Roughness"].default_value = 0.7
                links.new(tex_coord.outputs["Object"], noise_b.inputs["Vector"])

                bump = nodes.new("ShaderNodeBump")
                bump.location = (-180, -450)
                bump.inputs["Strength"].default_value = preset["bump_strength"]
                bump.inputs["Distance"].default_value = 0.004
                links.new(noise_b.outputs["Fac"], bump.inputs["Height"])
                links.new(bump.outputs["Normal"], normal_in)
