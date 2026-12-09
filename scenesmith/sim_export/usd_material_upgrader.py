"""Direct full-PBR material upgrader for Isaac Sim / Isaac Lab USD stages.

Because ``mujoco-usd-converter`` converts from MJCF (which only supports a
single RGB diffuse texture), normal, roughness, metallic, and ambient occlusion
maps from AmbientCG and glTF assets are otherwise dropped.

This module inspects ``mujoco_body_map.json`` (specifically ``visual_sources``),
copies source PBR texture maps into ``usd/textures/``, and wires them into the
USD ``UsdPreviewSurface`` shaders in ``MaterialsLibrary.usdc`` (with proper
``wrapS``/``wrapT=repeat`` and ``sRGB`` vs ``raw`` color spaces) so Isaac Sim /
Isaac Lab RTX rendering preserves full material fidelity.
"""

from __future__ import annotations

import json
import logging
import shutil

from pathlib import Path
from typing import Any

from pxr import Gf, Sdf, Usd, UsdShade

console_logger = logging.getLogger(__name__)

# Material-class scalar PBR defaults when a generated mesh only has an albedo map.
_MATERIAL_PBR_DEFAULTS: dict[str, tuple[float, float]] = {
    # material_name -> (roughness, metallic)
    "wood": (0.58, 0.0),
    "wood_floor": (0.45, 0.0),
    "concrete": (0.78, 0.0),
    "plaster": (0.85, 0.0),
    "stone": (0.72, 0.0),
    "tile": (0.35, 0.0),
    "carpet": (0.95, 0.0),
    "fabric": (0.92, 0.0),
    "leather": (0.48, 0.0),
    "cardboard": (0.86, 0.0),
    "paper": (0.88, 0.0),
    "plastic": (0.42, 0.0),
    "hdpe_plastic": (0.45, 0.0),
    "rubber": (0.75, 0.0),
    "silicone": (0.55, 0.0),
    "ceramic": (0.22, 0.0),
    "glass": (0.04, 0.0),
    "metal": (0.32, 0.88),
    "painted_metal": (0.38, 0.35),
    "steel": (0.28, 0.92),
    "aluminum": (0.26, 0.92),
    "carbon_fiber": (0.35, 0.2),
    "cork": (0.88, 0.0),
    "clay": (0.75, 0.0),
    "foam": (0.9, 0.0),
    "fruit": (0.45, 0.0),
}


def _copy_texture(src: Path, textures_dir: Path, prefix: str, suffix_tag: str) -> str:
    textures_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = "".join(c if c.isalnum() or c == "_" else "_" for c in prefix)[:80]
    dest_name = f"{safe_prefix}_{suffix_tag}{src.suffix.lower()}"
    dest_path = textures_dir / dest_name
    if not dest_path.exists():
        shutil.copy2(src, dest_path)
    return f"../textures/{dest_name}"


def _create_uv_texture_shader(
    stage: Usd.Stage,
    mat_prim: Usd.Prim,
    shader_name: str,
    rel_file_path: str,
    color_space: str,
    st_reader: UsdShade.Shader,
    scale: tuple[float, float, float, float] | None = None,
    bias: tuple[float, float, float, float] | None = None,
) -> UsdShade.Shader:
    shader_path = mat_prim.GetPath().AppendChild(shader_name)
    tex = UsdShade.Shader.Define(stage, shader_path)
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rel_file_path))
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        st_reader.ConnectableAPI(), "result"
    )
    if scale is not None:
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
    if bias is not None:
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
    return tex


def _find_or_create_st_reader(
    stage: Usd.Stage, mat_prim: Usd.Prim
) -> UsdShade.Shader:
    for child in mat_prim.GetAllChildren():
        if child.GetTypeName() == "Shader":
            sh = UsdShade.Shader(child)
            if sh.GetIdAttr().Get() == "UsdPrimvarReader_float2":
                return sh
    reader_path = mat_prim.GetPath().AppendChild("PrimvarStReader")
    reader = UsdShade.Shader.Define(stage, reader_path)
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    return reader


def upgrade_usd_materials_from_body_map(
    usd_dir: Path,
    body_map_path: Path,
) -> dict[str, int]:
    """Upgrade ``UsdPreviewSurface`` shaders with normal/roughness/metallic/AO maps."""
    stats = {
        "wrap_fixed": 0,
        "materials_upgraded": 0,
        "normals_wired": 0,
        "roughness_wired": 0,
        "metallic_wired": 0,
        "ao_wired": 0,
    }
    materials_lib_path = usd_dir / "Payload" / "MaterialsLibrary.usdc"
    if not materials_lib_path.exists():
        materials_lib_path = usd_dir / "Payload" / "Materials.usda"
    if not materials_lib_path.exists():
        return stats

    stage = Usd.Stage.Open(str(materials_lib_path))
    if not stage:
        return stats

    # Always fix wrapS/wrapT on existing UsdUVTexture shaders first.
    for prim in stage.TraverseAll():
        if prim.GetTypeName() == "Shader":
            shader = UsdShade.Shader(prim)
            if shader.GetIdAttr().Get() == "UsdUVTexture":
                shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                stats["wrap_fixed"] += 1

    if not body_map_path.exists():
        stage.Save()
        return stats

    body_map = json.loads(body_map_path.read_text(encoding="utf-8"))
    visual_sources: dict[str, dict[str, Any]] = body_map.get("visual_sources", {})

    # Index PBR info by MuJoCo material name.
    pbr_by_mat_name: dict[str, dict[str, Any]] = {}
    for src in visual_sources.values():
        mname = src.get("material_name")
        if mname and mname not in pbr_by_mat_name:
            pbr_by_mat_name[mname] = src

    textures_dir = usd_dir / "textures"

    for prim in stage.TraverseAll():
        if prim.GetTypeName() != "Material":
            continue
        mat_name = prim.GetName()
        src_info = pbr_by_mat_name.get(mat_name)
        if src_info is None:
            # Match sanitized USD prim names.
            for k, v in pbr_by_mat_name.items():
                if k.replace("-", "_") == mat_name:
                    src_info = v
                    break
        if src_info is None:
            continue

        # Find UsdPreviewSurface child shader (MaterialsLibrary uses class Scope,
        # so GetAllChildren() is required rather than GetChildren()).
        preview_shader: UsdShade.Shader | None = None
        for child in prim.GetAllChildren():
            if child.GetTypeName() == "Shader":
                sh = UsdShade.Shader(child)
                if sh.GetIdAttr().Get() == "UsdPreviewSurface":
                    preview_shader = sh
                    break
        if preview_shader is None:
            continue

        # Switch from Specular to Metallic/Roughness PBR workflow for Isaac Lab RTX.
        preview_shader.CreateInput(
            "useSpecularWorkflow", Sdf.ValueTypeNames.Int
        ).Set(0)

        pbr = src_info.get("pbr") or {}
        phys_mat_key = str(src_info.get("physical_material") or "wood").lower()
        default_rough, default_metal = _MATERIAL_PBR_DEFAULTS.get(
            phys_mat_key, (0.6, 0.0)
        )
        st_reader = _find_or_create_st_reader(stage, prim)

        # Normal map (tangent-space OpenGL normals -> scale=2, bias=-1).
        normal_src = pbr.get("normal")
        if normal_src and Path(normal_src).exists():
            rel_path = _copy_texture(Path(normal_src), textures_dir, mat_name, "normal")
            normal_tex = _create_uv_texture_shader(
                stage=stage,
                mat_prim=prim,
                shader_name="NormalTexture",
                rel_file_path=rel_path,
                color_space="raw",
                st_reader=st_reader,
                scale=(2.0, 2.0, 2.0, 1.0),
                bias=(-1.0, -1.0, -1.0, 0.0),
            )
            normal_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            preview_shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                normal_tex.ConnectableAPI(), "rgb"
            )
            stats["normals_wired"] += 1

        # Roughness / MetallicRoughness map.
        mr_src = pbr.get("metallic_roughness")
        if mr_src and Path(mr_src).exists():
            mr_path = Path(mr_src)
            rel_path = _copy_texture(mr_path, textures_dir, mat_name, "roughness")
            mr_tex = _create_uv_texture_shader(
                stage=stage,
                mat_prim=prim,
                shader_name="RoughnessTexture",
                rel_file_path=rel_path,
                color_space="raw",
                st_reader=st_reader,
            )
            # glTF packs roughness in G (or AmbientCG grayscale roughness in R/G).
            is_ambientcg_rough = "roughness" in mr_path.stem.lower()
            rough_channel = "r" if is_ambientcg_rough else "g"
            mr_tex.CreateOutput(rough_channel, Sdf.ValueTypeNames.Float)
            preview_shader.CreateInput(
                "roughness", Sdf.ValueTypeNames.Float
            ).ConnectToSource(mr_tex.ConnectableAPI(), rough_channel)
            stats["roughness_wired"] += 1

            # Also look for companion AmbientCG Metalness map or glTF B channel.
            metal_candidates = list(mr_path.parent.glob("*Metalness*")) + list(
                mr_path.parent.glob("*Metallic*")
            )
            if metal_candidates:
                m_rel = _copy_texture(
                    metal_candidates[0], textures_dir, mat_name, "metallic"
                )
                m_tex = _create_uv_texture_shader(
                    stage=stage,
                    mat_prim=prim,
                    shader_name="MetallicTexture",
                    rel_file_path=m_rel,
                    color_space="raw",
                    st_reader=st_reader,
                )
                m_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                preview_shader.CreateInput(
                    "metallic", Sdf.ValueTypeNames.Float
                ).ConnectToSource(m_tex.ConnectableAPI(), "r")
                stats["metallic_wired"] += 1
            elif not is_ambientcg_rough and float(pbr.get("metallic_factor", 0.0)) > 0.01:
                mr_tex.CreateOutput("b", Sdf.ValueTypeNames.Float)
                preview_shader.CreateInput(
                    "metallic", Sdf.ValueTypeNames.Float
                ).ConnectToSource(mr_tex.ConnectableAPI(), "b")
                stats["metallic_wired"] += 1
            else:
                preview_shader.CreateInput(
                    "metallic", Sdf.ValueTypeNames.Float
                ).Set(float(pbr.get("metallic_factor", default_metal)))
        else:
            # No roughness texture (e.g. SAM3D baked albedo) -> apply realistic
            # material-class scalar roughness & metallic values.
            preview_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                float(default_rough)
            )
            preview_shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
                float(default_metal)
            )

        # Ambient Occlusion map (glTF occlusionTexture or AmbientCG *_AmbientOcclusion*).
        ao_path = Path(pbr["occlusion"]) if pbr.get("occlusion") else None
        if (ao_path is None or not ao_path.exists()) and pbr.get("color"):
            color_parent = Path(pbr["color"]).parent
            ao_matches = list(color_parent.glob("*AmbientOcclusion*"))
            if ao_matches:
                ao_path = ao_matches[0]
        if ao_path and ao_path.exists():
            ao_rel = _copy_texture(ao_path, textures_dir, mat_name, "ao")
            ao_tex = _create_uv_texture_shader(
                stage=stage,
                mat_prim=prim,
                shader_name="OcclusionTexture",
                rel_file_path=ao_rel,
                color_space="raw",
                st_reader=st_reader,
            )
            ao_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            preview_shader.CreateInput(
                "occlusion", Sdf.ValueTypeNames.Float
            ).ConnectToSource(ao_tex.ConnectableAPI(), "r")
            stats["ao_wired"] += 1

        # Window glass transparency handling.
        if pbr.get("alpha_mode") == "BLEND" or "glass" in mat_name.lower():
            preview_shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.18)
            preview_shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
            preview_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.03)

        stats["materials_upgraded"] += 1

    stage.Save()
    console_logger.info(f"USD PBR material upgrade complete: {stats}")
    return stats
