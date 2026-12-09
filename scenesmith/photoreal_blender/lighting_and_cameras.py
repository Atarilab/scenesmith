"""Cycles OptiX + AgX lighting, window portals, practical fixtures, and auto-cameras."""

from __future__ import annotations

import logging
import math
import random

from pathlib import Path
from typing import Any

import bpy
import numpy as np

from mathutils import Vector

from scenesmith.agent_utils.blender.camera_utils import look_at_target
from scenesmith.agent_utils.blender.render_settings import setup_cycles_gpu_rendering
from scenesmith.photoreal_blender.config import PhotorealBlenderConfig

console_logger = logging.getLogger(__name__)


LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "daylight_sunny": {
        "sky_sun_elevation_deg": 38.0,
        "sky_sun_rotation_deg": 42.0,
        "sky_strength": 0.42,
        "sky_air_density": 1.1,
        "sky_dust_density": 1.2,
        "interior_fill_w_per_m2": 4.5,
        "interior_color": (1.0, 0.94, 0.86),
        "exposure": -0.6,
    },
    "daylight_overcast": {
        "sky_sun_elevation_deg": 52.0,
        "sky_sun_rotation_deg": 120.0,
        "sky_strength": 0.35,
        "sky_air_density": 1.6,
        "sky_dust_density": 2.4,
        "interior_fill_w_per_m2": 7.5,
        "interior_color": (1.0, 0.96, 0.90),
        "exposure": -0.45,
    },
    "golden_hour": {
        "sky_sun_elevation_deg": 12.0,
        "sky_sun_rotation_deg": 65.0,
        "sky_strength": 0.45,
        "sky_air_density": 1.4,
        "sky_dust_density": 2.2,
        "interior_fill_w_per_m2": 6.5,
        "interior_color": (1.0, 0.86, 0.68),
        "exposure": -0.5,
    },
    "evening_interior": {
        "sky_sun_elevation_deg": 2.0,
        "sky_sun_rotation_deg": 210.0,
        "sky_strength": 0.08,
        "sky_air_density": 1.8,
        "sky_dust_density": 1.8,
        "interior_fill_w_per_m2": 12.0,
        "interior_color": (1.0, 0.88, 0.72),
        "exposure": -0.2,
    },
    "industrial_bright": {
        "sky_sun_elevation_deg": 42.0,
        "sky_sun_rotation_deg": 35.0,
        "sky_strength": 0.30,
        "sky_air_density": 1.2,
        "sky_dust_density": 1.4,
        "interior_fill_w_per_m2": 10.0,
        "interior_color": (0.96, 0.98, 1.0),
        "exposure": -0.75,
    },
}


def resolve_lighting_preset(
    preset_name: str,
    scene_prompt: str = "",
    seed: int = 42,
) -> tuple[str, dict[str, Any]]:
    """Choose a concrete lighting preset name and parameter dictionary."""
    if preset_name == "random":
        rng = random.Random(seed)
        chosen = rng.choice(list(LIGHTING_PRESETS.keys()))
        return chosen, dict(LIGHTING_PRESETS[chosen])
    if preset_name == "auto":
        low = scene_prompt.lower()
        if any(
            kw in low
            for kw in ("warehouse", "logistics", "factory", "workcell", "industrial", "garage", "lab")
        ):
            return "industrial_bright", dict(LIGHTING_PRESETS["industrial_bright"])
        return "daylight_sunny", dict(LIGHTING_PRESETS["daylight_sunny"])
    if preset_name in LIGHTING_PRESETS:
        return preset_name, dict(LIGHTING_PRESETS[preset_name])
    return "daylight_sunny", dict(LIGHTING_PRESETS["daylight_sunny"])


def configure_cycles_and_agx(
    cfg: PhotorealBlenderConfig,
    exposure_offset: float = 0.0,
) -> None:
    """Configure Cycles GPU (OptiX/CUDA), denoising, light tree, and AgX."""
    scene = bpy.context.scene
    scene.render.engine = cfg.engine

    if cfg.engine == "CYCLES":
        setup_cycles_gpu_rendering()
        scene.cycles.samples = cfg.samples
        scene.cycles.use_adaptive_sampling = cfg.use_adaptive_sampling
        scene.cycles.adaptive_threshold = cfg.noise_threshold
        scene.cycles.use_denoising = cfg.use_denoising
        if cfg.use_denoising:
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
                scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            except Exception:
                pass
        # Interior path-tracing quality & firefly suppression.
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 8
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.volume_bounces = 0
        scene.cycles.sample_clamp_direct = 20.0
        scene.cycles.sample_clamp_indirect = 10.0
        if hasattr(scene.cycles, "use_light_tree"):
            scene.cycles.use_light_tree = True
        if hasattr(scene.cycles, "caustics_reflective"):
            scene.cycles.caustics_reflective = False
            scene.cycles.caustics_refractive = False

    # Color management: AgX + Medium High Contrast.
    try:
        scene.view_settings.view_transform = cfg.color_transform
    except Exception as exc:
        console_logger.warning(f"Could not set view_transform={cfg.color_transform}: {exc}")
    try:
        scene.view_settings.look = cfg.color_look
    except Exception:
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
    scene.view_settings.exposure = float(cfg.exposure + exposure_offset)
    scene.view_settings.gamma = 1.0


def setup_physical_world(
    preset_params: dict[str, Any],
    hdri_dir: str | None = None,
    seed: int = 42,
) -> None:
    """Configure Nishita physical sky or HDRI environment lighting (replaces peach world)."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("PhotorealWorld")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    out.location = (500, 0)
    bg = nodes.new("ShaderNodeBackground")
    bg.location = (250, 0)
    bg.inputs["Strength"].default_value = float(preset_params.get("sky_strength", 0.8))
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdri_file: Path | None = None
    if hdri_dir:
        hdir = Path(hdri_dir)
        if hdir.is_file():
            hdri_file = hdir
        elif hdir.is_dir():
            candidates = sorted(
                [p for p in hdir.iterdir() if p.suffix.lower() in (".hdr", ".exr")]
            )
            if candidates:
                hdri_file = random.Random(seed).choice(candidates)

    if hdri_file is not None and hdri_file.exists():
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-550, 0)
        mapping = nodes.new("ShaderNodeMapping")
        mapping.location = (-350, 0)
        mapping.inputs["Rotation"].default_value = (
            0.0,
            0.0,
            math.radians(float(preset_params.get("sky_sun_rotation_deg", 45.0))),
        )
        env_tex = nodes.new("ShaderNodeTexEnvironment")
        env_tex.location = (-100, 0)
        env_tex.image = bpy.data.images.load(str(hdri_file), check_existing=True)
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        links.new(env_tex.outputs["Color"], bg.inputs["Color"])
    else:
        sky = nodes.new("ShaderNodeTexSky")
        sky.location = (-100, 0)
        sky.sky_type = "NISHITA"
        sky.sun_disc = True
        sky.sun_size = math.radians(0.65)
        sky.sun_intensity = 0.85
        sky.sun_elevation = math.radians(
            float(preset_params.get("sky_sun_elevation_deg", 35.0))
        )
        sky.sun_rotation = math.radians(
            float(preset_params.get("sky_sun_rotation_deg", 45.0))
        )
        sky.air_density = float(preset_params.get("sky_air_density", 1.2))
        sky.dust_density = float(preset_params.get("sky_dust_density", 1.5))
        sky.ozone_density = 1.0
        links.new(sky.outputs["Color"], bg.inputs["Color"])


def add_window_portals(
    lighting_collection: bpy.types.Collection,
    window_portals: list[dict[str, Any]],
) -> int:
    """Place Cycles area light portals at exterior window openings for clean daylight."""
    count = 0
    for idx, portal in enumerate(window_portals):
        light_data = bpy.data.lights.new(name=f"WindowPortal_{idx}", type="AREA")
        light_data.shape = "RECTANGLE"
        light_data.size = float(portal["width"])
        light_data.size_y = float(portal["height"])
        if hasattr(light_data, "cycles") and hasattr(light_data.cycles, "is_portal"):
            light_data.cycles.is_portal = True
        light_obj = bpy.data.objects.new(name=f"WindowPortal_{idx}", object_data=light_data)
        lighting_collection.objects.link(light_obj)

        pos = Vector(portal["center"])
        inward_normal = Vector(portal["inward_normal"]).normalized()
        light_obj.location = pos
        # Area light emits along local -Z; point -Z along inward_normal.
        light_obj.rotation_euler = inward_normal.to_track_quat("-Z", "Y").to_euler()
        count += 1
    return count


def add_practical_interior_lights(
    lighting_collection: bpy.types.Collection,
    room_boxes: list[dict[str, Any]],
    ceiling_fixtures: list[dict[str, Any]],
    preset_params: dict[str, Any],
) -> int:
    """Activate ceiling light fixtures and add soft balanced architectural ceiling panels."""
    color = tuple(preset_params.get("interior_color", (1.0, 0.94, 0.86)))
    w_per_m2 = float(preset_params.get("interior_fill_w_per_m2", 20.0))
    lights_added = 0

    fixtures_by_room: dict[str, list[dict[str, Any]]] = {}
    for fix in ceiling_fixtures:
        fixtures_by_room.setdefault(fix["room_id"], []).append(fix)

    # 1. Add practical emitter area lights under ceiling-mounted lighting fixtures.
    for idx, fix in enumerate(ceiling_fixtures):
        name_low = str(fix.get("name", "")).lower()
        if not any(
            kw in name_low
            for kw in ("light", "lamp", "chandelier", "pendant", "sconce", "bay", "panel", "fixture")
        ):
            continue
        pos = fix["position"]
        z_bottom = float(fix.get("z_bottom", pos[2] - 0.15))
        light_data = bpy.data.lights.new(name=f"FixtureLight_{idx}", type="AREA")
        light_data.shape = "DISK"
        light_data.size = 0.35
        light_data.energy = float(max(60.0, w_per_m2 * 4.5))
        light_data.color = color
        if hasattr(light_data, "spread"):
            light_data.spread = math.radians(125.0)
        light_obj = bpy.data.objects.new(name=f"FixtureLight_{idx}", object_data=light_data)
        lighting_collection.objects.link(light_obj)
        light_obj.location = (float(pos[0]), float(pos[1]), max(z_bottom - 0.03, 1.8))
        light_obj.rotation_euler = (0.0, 0.0, 0.0)
        lights_added += 1

        # Give fixture meshes a subtle emissive glow on bright/bulb materials if present.
        for bobj in fix.get("blender_objects", []):
            if bobj.type != "MESH" or not bobj.data:
                continue
            for mat in bobj.data.materials:
                if mat and mat.use_nodes:
                    bsdf = next(
                        (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
                        None,
                    )
                    if bsdf and "Emission Strength" in bsdf.inputs and (
                        "bulb" in mat.name.lower()
                        or "glass" in mat.name.lower()
                        or "shade" in mat.name.lower()
                        or "emit" in mat.name.lower()
                    ):
                        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
                        bsdf.inputs["Emission Strength"].default_value = 4.0

    # 2. Ensure every room has soft, physically scaled overhead fill panels so
    # windowless / deep interiors never render muddy or black.
    for room in room_boxes:
        rid = room["room_id"]
        cx, cy = float(room["center_x"]), float(room["center_y"])
        width, depth = float(room["width"]), float(room["depth"])
        wall_h = float(room["wall_height"])
        area_m2 = max(width * depth, 1.0)
        has_fixtures = len(fixtures_by_room.get(rid, [])) > 0

        # Scale fill down when practical fixtures already exist.
        effective_w_per_m2 = w_per_m2 * (0.45 if has_fixtures else 1.0)
        nx = 2 if width >= 5.5 else 1
        ny = 2 if depth >= 5.5 else 1
        num_panels = nx * ny
        panel_energy = max(45.0, (area_m2 * effective_w_per_m2) / num_panels)

        for ix in range(nx):
            for iy in range(ny):
                px = cx + ((ix + 0.5) / nx - 0.5) * width * 0.65
                py = cy + ((iy + 0.5) / ny - 0.5) * depth * 0.65
                pz = max(wall_h - 0.04, 1.8)
                ldata = bpy.data.lights.new(
                    name=f"CeilingPanel_{rid}_{ix}_{iy}", type="AREA"
                )
                ldata.shape = "RECTANGLE"
                ldata.size = min(1.2, width * 0.28)
                ldata.size_y = min(0.8, depth * 0.28)
                ldata.energy = panel_energy
                ldata.color = color
                if hasattr(ldata, "spread"):
                    ldata.spread = math.radians(115.0)
                lobj = bpy.data.objects.new(
                    name=f"CeilingPanel_{rid}_{ix}_{iy}", object_data=ldata
                )
                lighting_collection.objects.link(lobj)
                lobj.location = (px, py, pz)
                lobj.rotation_euler = (0.0, 0.0, 0.0)
                lights_added += 1

    return lights_added


def create_photoreal_cameras(
    cameras_collection: bpy.types.Collection,
    room_boxes: list[dict[str, Any]],
    furniture_centers: list[tuple[float, float, float]],
) -> dict[str, bpy.types.Object]:
    """Place collision-aware interior hero cameras and a cutaway overview camera."""
    cameras: dict[str, bpy.types.Object] = {}
    if not room_boxes:
        return cameras

    # Focus hero cameras on the largest room.
    main_room = max(room_boxes, key=lambda r: r["width"] * r["depth"])
    cx, cy = float(main_room["center_x"]), float(main_room["center_y"])
    w, d = float(main_room["width"]), float(main_room["depth"])
    h = float(main_room["wall_height"])

    # Compute target point: weighted average of furniture inside main room, or room center.
    in_room_pts = [
        p
        for p in furniture_centers
        if abs(p[0] - cx) <= w * 0.5 and abs(p[1] - cy) <= d * 0.5
    ]
    if in_room_pts:
        mean_pt = np.mean(in_room_pts, axis=0)
        target = Vector((float(mean_pt[0]), float(mean_pt[1]), min(1.0, max(0.55, float(mean_pt[2])))))
    else:
        target = Vector((cx, cy, min(1.0, h * 0.4)))

    eye_z = min(1.55, h * 0.62)
    margin = 0.55
    candidate_corners = [
        Vector((cx - w * 0.5 + margin, cy - d * 0.5 + margin, eye_z)),
        Vector((cx + w * 0.5 - margin, cy + d * 0.5 - margin, eye_z)),
        Vector((cx + w * 0.5 - margin, cy - d * 0.5 + margin, eye_z)),
        Vector((cx - w * 0.5 + margin, cy + d * 0.5 - margin, eye_z)),
    ]
    if in_room_pts:
        def _min_furn_dist(corner: Vector) -> float:
            return min(
                math.hypot(corner.x - fp[0], corner.y - fp[1])
                for fp in in_room_pts
            )
        ranked_corners = sorted(candidate_corners, key=_min_furn_dist, reverse=True)
    else:
        ranked_corners = candidate_corners

    hero_corners = [
        ("hero_1", ranked_corners[0]),
        ("hero_2", ranked_corners[1]),
    ]

    for cam_name, cam_pos in hero_corners:
        cam_data = bpy.data.cameras.new(name=cam_name)
        cam_data.type = "PERSP"
        cam_data.lens = 24.0
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.05
        cam_data.clip_end = 200.0
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = float((target - cam_pos).length)
        cam_data.dof.aperture_fstop = 5.6

        cam_obj = bpy.data.objects.new(name=cam_name, object_data=cam_data)
        cameras_collection.objects.link(cam_obj)
        cam_obj.location = cam_pos
        look_at_target(cam_obj, target)
        cameras[cam_name] = cam_obj

    # Cutaway isometric overview camera spanning the entire house.
    all_min_x = min(r["center_x"] - r["width"] * 0.5 for r in room_boxes)
    all_max_x = max(r["center_x"] + r["width"] * 0.5 for r in room_boxes)
    all_min_y = min(r["center_y"] - r["depth"] * 0.5 for r in room_boxes)
    all_max_y = max(r["center_y"] + r["depth"] * 0.5 for r in room_boxes)
    house_center = Vector(
        ((all_min_x + all_max_x) * 0.5, (all_min_y + all_max_y) * 0.5, h * 0.35)
    )
    span = max(all_max_x - all_min_x, all_max_y - all_min_y, 3.0)
    cutaway_pos = house_center + Vector((-span * 0.85, -span * 0.85, span * 0.95))

    cut_data = bpy.data.cameras.new(name="cutaway")
    cut_data.type = "PERSP"
    cut_data.lens = 35.0
    cut_data.sensor_width = 36.0
    cut_data.clip_start = 0.05
    cut_data.clip_end = 500.0
    cut_obj = bpy.data.objects.new(name="cutaway", object_data=cut_data)
    cameras_collection.objects.link(cut_obj)
    cut_obj.location = cutaway_pos
    look_at_target(cut_obj, house_center)
    cameras["cutaway"] = cut_obj

    bpy.context.scene.camera = cameras["hero_1"]
    return cameras


def render_photoreal_previews(
    cameras: dict[str, bpy.types.Object],
    output_dir: Path,
    resolution: tuple[int, int],
    ceiling_collection: bpy.types.Collection | None = None,
    wall_objects_for_cutaway: list[bpy.types.Object] | None = None,
) -> list[Path]:
    """Render photorealistic PNG previews for hero interior cameras and cutaway."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x = int(resolution[0])
    scene.render.resolution_y = int(resolution[1])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    rendered_paths: list[Path] = []
    for cam_name, cam_obj in cameras.items():
        scene.camera = cam_obj
        hidden_objs: list[bpy.types.Object] = []

        if cam_name == "cutaway":
            # Hide ceilings and camera-facing near walls for unobstructed cutaway.
            if ceiling_collection is not None:
                for obj in ceiling_collection.objects:
                    if not obj.hide_render:
                        obj.hide_render = True
                        hidden_objs.append(obj)
            if wall_objects_for_cutaway:
                for obj in wall_objects_for_cutaway:
                    lname = obj.name.lower()
                    if ("south_wall" in lname or "west_wall" in lname) and not obj.hide_render:
                        obj.hide_render = True
                        hidden_objs.append(obj)

        out_path = output_dir / f"{cam_name}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        rendered_paths.append(out_path)

        for obj in hidden_objs:
            obj.hide_render = False

    return rendered_paths
