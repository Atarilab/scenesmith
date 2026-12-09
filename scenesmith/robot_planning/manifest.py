"""Generate robot-planning manifests, walkable maps, and 2D occupancy grids.

Consumes the settled scene state (``house_state_settled.json`` when available,
falling back to ``house_state.json``) plus optional simulator validation
reports (``physics_report.json``, ``usd_validation_report.json``) to produce a
single self-contained ``planning_manifest.json`` and ``occupancy_grid.npy`` for
navigation, mobile manipulation, and task-and-motion planning.
"""

from __future__ import annotations

import json
import logging
import math
import xml.etree.ElementTree as ET

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely

from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from scenesmith.agent_utils.materials import (
    get_contact_properties,
    infer_material_from_name,
)

console_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotProfile:
    """Kinematic and geometric envelope for robot-planning queries."""

    name: str
    footprint_radius_m: float
    robot_width_m: float
    height_m: float
    reach_radius_m: float
    manip_min_z_m: float
    manip_max_z_m: float


ROBOT_PRESETS: dict[str, RobotProfile] = {
    "humanoid_g1": RobotProfile(
        name="humanoid_g1",
        footprint_radius_m=0.30,
        robot_width_m=0.58,
        height_m=1.32,
        reach_radius_m=0.75,
        manip_min_z_m=0.35,
        manip_max_z_m=1.45,
    ),
    "mobile_manipulator": RobotProfile(
        name="mobile_manipulator",
        footprint_radius_m=0.34,
        robot_width_m=0.66,
        height_m=1.45,
        reach_radius_m=0.85,
        manip_min_z_m=0.25,
        manip_max_z_m=1.65,
    ),
    "tabletop_arm": RobotProfile(
        name="tabletop_arm",
        footprint_radius_m=0.18,
        robot_width_m=0.36,
        height_m=0.90,
        reach_radius_m=0.85,
        manip_min_z_m=0.05,
        manip_max_z_m=1.25,
    ),
    "amr_small": RobotProfile(
        name="amr_small",
        footprint_radius_m=0.25,
        robot_width_m=0.50,
        height_m=0.65,
        reach_radius_m=0.45,
        manip_min_z_m=0.10,
        manip_max_z_m=0.90,
    ),
}


def _quat_wxyz_to_matrix(q: list[float] | np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] into a 3x3 rotation matrix."""
    arr = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.eye(3)
    w, x, y, z = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _transform_points(
    points_local: np.ndarray,
    translation: np.ndarray,
    rot_matrix: np.ndarray,
) -> np.ndarray:
    """Apply rigid transform (R, t) to Nx3 points."""
    return (points_local @ rot_matrix.T) + translation[None, :]


def _aabb_corners(bmin: list[float], bmax: list[float]) -> np.ndarray:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=float,
    )


def _object_world_corners(
    obj_data: dict[str, Any],
    room_offset_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute world-space 3D bbox corners, world translation, and rotation matrix."""
    tf = obj_data.get("transform") or {}
    local_t = np.asarray(tf.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    rot_wxyz = tf.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0])
    R = _quat_wxyz_to_matrix(rot_wxyz)
    world_t = np.array(
        [
            local_t[0] + room_offset_xy[0],
            local_t[1] + room_offset_xy[1],
            local_t[2],
        ],
        dtype=float,
    )
    bmin = obj_data.get("bbox_min")
    bmax = obj_data.get("bbox_max")
    if bmin is None or bmax is None:
        return None
    corners = _transform_points(_aabb_corners(bmin, bmax), world_t, R)
    return corners, world_t, R


def _resolve_scene_path(
    raw_path: str | None, scene_dir: Path, room_id: str | None = None
) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        return p if p.exists() else None
    if room_id:
        room_cand = scene_dir / f"room_{room_id}" / p
        if room_cand.exists():
            return room_cand
    cand = scene_dir / p
    return cand if cand.exists() else None


def _rel_str(path: Path | None, base_dir: Path) -> str | None:
    if path is None or not path.exists():
        return None
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _parse_sdf_physics_and_joints(sdf_path: Path | None) -> dict[str, Any]:
    """Extract total mass, surface friction, and non-fixed joints from an SDF file."""
    result: dict[str, Any] = {
        "mass_kg": None,
        "static_friction": None,
        "dynamic_friction": None,
        "torsional_friction": None,
        "joints": [],
    }
    if sdf_path is None or not sdf_path.exists():
        return result

    try:
        tree = ET.parse(sdf_path)
        root = tree.getroot()
    except Exception:
        return result

    total_mass = 0.0
    found_mass = False
    for mass_el in root.findall(".//inertial/mass"):
        if mass_el.text:
            try:
                total_mass += float(mass_el.text.strip())
                found_mass = True
            except ValueError:
                pass
    if found_mass:
        result["mass_kg"] = round(total_mass, 5)

    mu_el = root.find(".//surface/friction/ode/mu")
    mu2_el = root.find(".//surface/friction/ode/mu2")
    tor_el = root.find(".//surface/friction/torsional/coefficient")
    for key, el in (
        ("static_friction", mu_el),
        ("dynamic_friction", mu2_el),
        ("torsional_friction", tor_el),
    ):
        if el is not None and el.text:
            try:
                result[key] = round(float(el.text.strip()), 4)
            except ValueError:
                pass

    joints: list[dict[str, Any]] = []
    for joint in root.findall(".//joint"):
        jtype = joint.get("type", "fixed")
        if jtype == "fixed":
            continue
        jname = joint.get("name", "")
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        axis_el = joint.find("axis/xyz")
        lower_el = joint.find("axis/limit/lower")
        upper_el = joint.find("axis/limit/upper")
        effort_el = joint.find("axis/limit/effort")
        damping_el = joint.find("axis/dynamics/damping")

        axis_vec = [0.0, 0.0, 1.0]
        if axis_el is not None and axis_el.text:
            try:
                vals = [float(x) for x in axis_el.text.strip().split()]
                if len(vals) == 3:
                    axis_vec = vals
            except ValueError:
                pass

        def _f(el: ET.Element | None) -> float | None:
            if el is None or not el.text:
                return None
            try:
                return float(el.text.strip())
            except ValueError:
                return None

        joints.append(
            {
                "name": jname,
                "type": jtype,
                "parent_link": parent_el.text.strip()
                if parent_el is not None and parent_el.text
                else None,
                "child_link": child_el.text.strip()
                if child_el is not None and child_el.text
                else None,
                "axis": axis_vec,
                "lower_limit": _f(lower_el),
                "upper_limit": _f(upper_el),
                "effort_limit": _f(effort_el),
                "damping": _f(damping_el),
            }
        )
    result["joints"] = joints
    return result


def _room_center_offsets(state: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Compute world-space (cx, cy) center offset for every room in the house."""
    offsets: dict[str, tuple[float, float]] = {}
    layout = state.get("layout") or {}
    for placed in layout.get("placed_rooms") or []:
        rid = placed.get("room_id")
        if not rid:
            continue
        pos = placed.get("position", [0.0, 0.0])
        w = float(placed.get("width", 0.0))
        d = float(placed.get("depth", 0.0))
        offsets[rid] = (float(pos[0]) + w / 2.0, float(pos[1]) + d / 2.0)

    for rid in (state.get("rooms") or {}).keys():
        offsets.setdefault(rid, (0.0, 0.0))
    return offsets


def _room_floor_polygon_world(
    room_id: str,
    room_data: dict[str, Any],
    layout: dict[str, Any],
    room_offset_xy: tuple[float, float],
) -> Polygon:
    """Build world-space 2D floor polygon for a room."""
    rg = room_data.get("room_geometry") or {}
    floor_obj = rg.get("floor")
    if (
        isinstance(floor_obj, dict)
        and floor_obj.get("bbox_min") is not None
        and floor_obj.get("bbox_max") is not None
    ):
        res = _object_world_corners(floor_obj, room_offset_xy)
        if res is not None:
            corners, _, _ = res
            poly = Polygon([(float(c[0]), float(c[1])) for c in corners]).convex_hull
            if isinstance(poly, Polygon) and not poly.is_empty:
                return poly

    for placed in layout.get("placed_rooms") or []:
        if placed.get("room_id") == room_id:
            px, py = float(placed["position"][0]), float(placed["position"][1])
            w, d = float(placed["width"]), float(placed["depth"])
            return Polygon([(px, py), (px + w, py), (px + w, py + d), (px, py + d)])

    length = float(rg.get("length", 4.0))
    width = float(rg.get("width", 4.0))
    ox, oy = room_offset_xy
    return Polygon(
        [
            (ox - length / 2.0, oy - width / 2.0),
            (ox + length / 2.0, oy - width / 2.0),
            (ox + length / 2.0, oy + width / 2.0),
            (ox - length / 2.0, oy + width / 2.0),
        ]
    )


def _extract_door_portals_and_bridges(
    layout: dict[str, Any],
    rooms_dict: dict[str, Any],
    room_offsets: dict[str, tuple[float, float]],
    robot_width: float,
) -> tuple[list[dict[str, Any]], list[Polygon]]:
    """Extract door / open-connection portals and traversable bridging polygons."""
    portals: list[dict[str, Any]] = []
    bridges: list[Polygon] = []
    half_robot = robot_width / 2.0
    seen_ids: set[str] = set()

    # Map door metadata (room_a, room_b, door_type) by id.
    door_meta: dict[str, dict[str, Any]] = {
        d["id"]: d for d in (layout.get("doors") or []) if "id" in d
    }

    for room_id, room_data in rooms_dict.items():
        rg = room_data.get("room_geometry") or {}
        ox, oy = room_offsets.get(room_id, (0.0, 0.0))
        wall_t = float(rg.get("wall_thickness", 0.05))
        for op in rg.get("openings") or []:
            op_type = op.get("opening_type", "")
            if op_type not in ("door", "open"):
                continue
            op_id = str(op.get("opening_id", f"{room_id}_{op_type}"))
            if op_id in seen_ids:
                continue
            seen_ids.add(op_id)

            center_local = op.get("center_world") or [0.0, 0.0, 0.0]
            cx = float(center_local[0]) + ox
            cy = float(center_local[1]) + oy
            width = float(op.get("width", 1.0))
            height = float(op.get("height", 2.1))
            wall_start = op.get("wall_start")
            wall_end = op.get("wall_end")

            tangent = np.array([1.0, 0.0], dtype=float)
            if wall_start is not None and wall_end is not None:
                vec = np.asarray(wall_end, dtype=float) - np.asarray(
                    wall_start, dtype=float
                )
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    tangent = vec / norm
            normal = np.array([-tangent[1], tangent[0]], dtype=float)

            dmeta = door_meta.get(op_id, {})
            room_a = dmeta.get("room_a", room_id)
            room_b = dmeta.get("room_b")
            is_interior = (op_type == "open") or (room_b is not None)
            traversable = width >= (robot_width + 0.05)

            portals.append(
                {
                    "portal_id": op_id,
                    "opening_type": op_type,
                    "door_type": dmeta.get(
                        "door_type", "interior" if is_interior else "exterior"
                    ),
                    "room_a": room_a,
                    "room_b": room_b,
                    "world_position": [round(cx, 4), round(cy, 4), 0.0],
                    "width_m": round(width, 4),
                    "height_m": round(height, 4),
                    "traversable": traversable,
                }
            )

            # For interior transitions wide enough for the robot, add a bridge corridor
            # connecting both rooms' eroded walkable polygons across the shared wall.
            if is_interior and traversable:
                usable_half_w = max(0.02, (width - robot_width) / 2.0)
                bridge_half_depth = wall_t + half_robot + 0.12
                center_2d = np.array([cx, cy], dtype=float)
                pts = [
                    center_2d - tangent * usable_half_w - normal * bridge_half_depth,
                    center_2d + tangent * usable_half_w - normal * bridge_half_depth,
                    center_2d + tangent * usable_half_w + normal * bridge_half_depth,
                    center_2d - tangent * usable_half_w + normal * bridge_half_depth,
                ]
                bridges.append(Polygon([(float(p[0]), float(p[1])) for p in pts]))

    return portals, bridges


def _sample_spawns_from_polygon(
    poly: Polygon | MultiPolygon,
    robot_width: float,
    num_spawns: int,
    room_id: str,
    look_target_xy: np.ndarray | None = None,
    min_spacing_m: float = 0.5,
) -> list[dict[str, Any]]:
    """Sample high-clearance collision-free robot spawns inside a 2D walkable polygon."""
    if poly.is_empty:
        return []
    components = (
        sorted(poly.geoms, key=lambda g: g.area, reverse=True)
        if isinstance(poly, MultiPolygon)
        else [poly]
    )
    largest = components[0]
    if largest.area < 1e-3:
        return []

    minx, miny, maxx, maxy = largest.bounds
    step = max(0.15, min(0.35, robot_width * 0.5))
    xs = np.arange(minx + step * 0.5, maxx, step)
    ys = np.arange(miny + step * 0.5, maxy, step)

    candidates: list[tuple[float, float, float]] = []
    rep = largest.representative_point()
    candidates.append((float(rep.x), float(rep.y), float(largest.boundary.distance(rep))))

    if len(xs) > 0 and len(ys) > 0:
        gx, gy = np.meshgrid(xs, ys)
        pts_x = gx.ravel()
        pts_y = gy.ravel()
        inside = shapely.contains_xy(largest, pts_x, pts_y)
        for px, py in zip(pts_x[inside], pts_y[inside]):
            dist = float(largest.boundary.distance(Point(float(px), float(py))))
            candidates.append((float(px), float(py), dist))

    candidates.sort(key=lambda item: item[2], reverse=True)
    if look_target_xy is None:
        c = largest.centroid
        look_target_xy = np.array([float(c.x), float(c.y)], dtype=float)

    selected: list[dict[str, Any]] = []
    for cx, cy, dist in candidates:
        if any(
            math.hypot(cx - prev["x"], cy - prev["y"]) < min_spacing_m
            for prev in selected
        ):
            continue
        dx = float(look_target_xy[0] - cx)
        dy = float(look_target_xy[1] - cy)
        yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else 0.0
        selected.append(
            {
                "room_id": room_id,
                "x": round(cx, 4),
                "y": round(cy, 4),
                "z": 0.0,
                "yaw_rad": round(yaw, 4),
                "clearance_m": round(dist + robot_width / 2.0, 4),
            }
        )
        if len(selected) >= num_spawns:
            break
    return selected


def _sample_surface_approach_poses(
    surface_corners_xy: np.ndarray,
    surface_center_xy: np.ndarray,
    walkable_world: Polygon | MultiPolygon,
    profile: RobotProfile,
    max_poses: int = 3,
) -> list[dict[str, float]]:
    """Sample collision-free robot base poses within reach of a support surface."""
    if walkable_world.is_empty:
        return []
    surf_poly = Polygon([(float(p[0]), float(p[1])) for p in surface_corners_xy]).convex_hull
    if surf_poly.is_empty:
        return []

    # Candidate ring around the surface spanning [stand_off, reach].
    min_r = max(0.08, profile.footprint_radius_m * 0.4)
    max_r = max(min_r + 0.15, profile.reach_radius_m)
    ring = surf_poly.buffer(max_r).difference(surf_poly.buffer(min_r * 0.5))
    feasible = walkable_world.intersection(ring)
    if feasible.is_empty:
        # Try slightly looser search up to reach + 0.3m.
        feasible = walkable_world.intersection(surf_poly.buffer(max_r + 0.35))
    if feasible.is_empty:
        return []

    minx, miny, maxx, maxy = feasible.bounds
    step = 0.15
    xs = np.arange(minx + step * 0.5, maxx, step)
    ys = np.arange(miny + step * 0.5, maxy, step)
    candidates: list[tuple[float, float, float]] = []

    rep = feasible.representative_point()
    candidates.append(
        (
            float(rep.x),
            float(rep.y),
            float(surf_poly.distance(rep)) - 0.3 * float(walkable_world.boundary.distance(rep)),
        )
    )
    if len(xs) > 0 and len(ys) > 0:
        gx, gy = np.meshgrid(xs, ys)
        px = gx.ravel()
        py = gy.ravel()
        inside = shapely.contains_xy(feasible, px, py)
        for x, y in zip(px[inside], py[inside]):
            pt = Point(float(x), float(y))
            d_surf = float(surf_poly.distance(pt))
            d_obs = float(walkable_world.boundary.distance(pt))
            # Prefer close to surface with generous obstacle clearance.
            score = d_surf - 0.35 * min(d_obs, 0.5)
            candidates.append((float(x), float(y), score))

    candidates.sort(key=lambda item: item[2])
    poses: list[dict[str, float]] = []
    min_sep = max(0.35, profile.footprint_radius_m * 1.2)
    for x, y, _ in candidates:
        if any(math.hypot(x - p["x"], y - p["y"]) < min_sep for p in poses):
            continue
        yaw = math.atan2(float(surface_center_xy[1] - y), float(surface_center_xy[0] - x))
        poses.append(
            {
                "x": round(x, 4),
                "y": round(y, 4),
                "z": 0.0,
                "yaw_rad": round(yaw, 4),
                "distance_to_surface_m": round(
                    float(surf_poly.distance(Point(x, y))), 4
                ),
            }
        )
        if len(poses) >= max_poses:
            break
    return poses


def _build_occupancy_grid(
    floor_union: Polygon | MultiPolygon,
    obstacle_union: Polygon | MultiPolygon | None,
    resolution_m: float,
    output_npy_path: Path,
) -> dict[str, Any]:
    """Rasterize 2D occupancy grid (uint8: 0=free, 100=occupied, 255=outside)."""
    if floor_union.is_empty:
        grid = np.full((1, 1), 255, dtype=np.uint8)
        np.save(output_npy_path, grid)
        return {
            "file": output_npy_path.name,
            "resolution_m": resolution_m,
            "origin_xy": [0.0, 0.0],
            "shape_yx": [1, 1],
            "free_cells": 0,
            "occupied_cells": 0,
            "free_area_m2": 0.0,
        }

    pad = max(0.25, resolution_m * 4.0)
    minx, miny, maxx, maxy = floor_union.bounds
    origin_x = math.floor((minx - pad) / resolution_m) * resolution_m
    origin_y = math.floor((miny - pad) / resolution_m) * resolution_m
    nx = max(1, int(math.ceil((maxx + pad - origin_x) / resolution_m)))
    ny = max(1, int(math.ceil((maxy + pad - origin_y) / resolution_m)))

    xs = origin_x + (np.arange(nx, dtype=float) + 0.5) * resolution_m
    ys = origin_y + (np.arange(ny, dtype=float) + 0.5) * resolution_m
    gx, gy = np.meshgrid(xs, ys)  # shape (ny, nx)

    in_floor = shapely.contains_xy(floor_union, gx, gy)
    grid = np.full((ny, nx), 255, dtype=np.uint8)
    grid[in_floor] = 0

    if obstacle_union is not None and not obstacle_union.is_empty:
        in_obs = shapely.contains_xy(obstacle_union, gx, gy)
        grid[in_floor & in_obs] = 100

    output_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy_path, grid)

    free_cells = int(np.sum(grid == 0))
    occupied_cells = int(np.sum(grid == 100))
    return {
        "file": output_npy_path.name,
        "resolution_m": resolution_m,
        "origin_xy": [round(origin_x, 4), round(origin_y, 4)],
        "shape_yx": [ny, nx],
        "encoding": {"free": 0, "occupied": 100, "unknown_outside": 255},
        "free_cells": free_cells,
        "occupied_cells": occupied_cells,
        "free_area_m2": round(free_cells * resolution_m * resolution_m, 4),
    }


def generate_planning_manifest(
    scene_dir: Path,
    robot_preset: str = "mobile_manipulator",
    robot_width_m: float | None = None,
    num_spawn_poses: int = 8,
    occupancy_resolution_m: float = 0.05,
    state_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Generate ``planning_manifest.json`` and ``occupancy_grid.npy`` for a scene.

    Args:
        scene_dir: Root scene directory (containing ``combined_house/``,
            ``mujoco/``, ``photoreal/``, etc.).
        robot_preset: One of ``ROBOT_PRESETS`` keys (``humanoid_g1``,
            ``mobile_manipulator``, ``tabletop_arm``, ``amr_small``).
        robot_width_m: Optional override for robot footprint width in meters.
        num_spawn_poses: Target number of collision-free robot spawn poses.
        occupancy_resolution_m: Occupancy grid cell size in meters.
        state_path: Explicit path to ``house_state*.json``. Defaults to
            ``combined_house/house_state_settled.json`` then
            ``combined_house/house_state.json``.
        output_path: Explicit manifest output path (default:
            ``scene_dir / "planning_manifest.json"``).

    Returns:
        Path to the written ``planning_manifest.json``.
    """
    scene_root = Path(scene_dir).resolve()
    profile = ROBOT_PRESETS.get(robot_preset, ROBOT_PRESETS["mobile_manipulator"])
    eff_robot_width = (
        float(robot_width_m) if robot_width_m is not None else profile.robot_width_m
    )
    half_robot = eff_robot_width / 2.0

    # Resolve settled vs raw house state.
    resolved_state_path = state_path
    if resolved_state_path is None:
        for candidate in (
            scene_root / "combined_house" / "house_state_settled.json",
            scene_root / "combined_house" / "house_state.json",
        ):
            if candidate.exists():
                resolved_state_path = candidate
                break
    if resolved_state_path is None or not resolved_state_path.exists():
        raise FileNotFoundError(
            f"No house_state JSON found under {scene_root / 'combined_house'}"
        )

    state = json.loads(resolved_state_path.read_text(encoding="utf-8"))
    layout = state.get("layout") or {}
    rooms_dict: dict[str, Any] = state.get("rooms") or {}
    room_offsets = _room_center_offsets(state)

    # Load optional simulator & photoreal reports.
    physics_report_path = scene_root / "mujoco" / "physics_report.json"
    sim_export_report_path = scene_root / "mujoco" / "sim_export_report.json"
    body_map_path = scene_root / "mujoco" / "mujoco_body_map.json"
    usd_report_path = scene_root / "mujoco" / "usd" / "usd_validation_report.json"
    photoreal_report_path = scene_root / "photoreal" / "photoreal_report.json"

    physics_report = (
        json.loads(physics_report_path.read_text(encoding="utf-8"))
        if physics_report_path.exists()
        else None
    )
    sim_export_report = (
        json.loads(sim_export_report_path.read_text(encoding="utf-8"))
        if sim_export_report_path.exists()
        else None
    )
    body_map = (
        json.loads(body_map_path.read_text(encoding="utf-8"))
        if body_map_path.exists()
        else {}
    )
    usd_report = (
        json.loads(usd_report_path.read_text(encoding="utf-8"))
        if usd_report_path.exists()
        else None
    )
    photoreal_report = (
        json.loads(photoreal_report_path.read_text(encoding="utf-8"))
        if photoreal_report_path.exists()
        else None
    )

    body_map_by_obj: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in (body_map.get("bodies") or {}).values():
        key = (str(entry.get("room_id", "")), str(entry.get("object_id", "")))
        body_map_by_obj[key] = entry

    # Build room polygons, furniture obstacles, and per-room walkable space.
    floor_polys: list[Polygon] = []
    obstacle_polys: list[Polygon] = []
    per_room_walkable: dict[str, Polygon | MultiPolygon] = {}
    per_room_furniture_centers: dict[str, list[np.ndarray]] = {}
    rooms_summary: list[dict[str, Any]] = []

    for room_id, room_data in rooms_dict.items():
        ox, oy = room_offsets.get(room_id, (0.0, 0.0))
        rg = room_data.get("room_geometry") or {}
        wall_t = float(rg.get("wall_thickness", 0.05))

        floor_poly = _room_floor_polygon_world(
            room_id=room_id,
            room_data=room_data,
            layout=layout,
            room_offset_xy=(ox, oy),
        )
        floor_polys.append(floor_poly)

        room_obs: list[Polygon] = []
        f_centers: list[np.ndarray] = []
        for obj_data in (room_data.get("objects") or {}).values():
            otype = obj_data.get("object_type", "")
            meta = obj_data.get("metadata") or {}
            if otype != "furniture" or meta.get("asset_source") == "thin_covering":
                continue
            res = _object_world_corners(obj_data, (ox, oy))
            if res is None:
                continue
            corners, world_t, _ = res
            obb = Polygon([(float(c[0]), float(c[1])) for c in corners]).convex_hull
            if not obb.is_empty:
                room_obs.append(obb)
                obstacle_polys.append(obb)
                f_centers.append(world_t[:2])

        per_room_furniture_centers[room_id] = f_centers

        walk = floor_poly.buffer(-(wall_t + half_robot))
        if not walk.is_empty and room_obs:
            buffered = unary_union([o.buffer(half_robot) for o in room_obs])
            walk = walk.difference(buffered)
        per_room_walkable[room_id] = walk

        num_regions = (
            0
            if walk.is_empty
            else (len(walk.geoms) if isinstance(walk, MultiPolygon) else 1)
        )
        if walk.is_empty:
            reach_ratio = 0.0
        elif isinstance(walk, MultiPolygon):
            areas = [g.area for g in walk.geoms]
            reach_ratio = max(areas) / max(sum(areas), 1e-9)
        else:
            reach_ratio = 1.0

        rooms_summary.append(
            {
                "room_id": room_id,
                "center_xy": [round(ox, 4), round(oy, 4)],
                "floor_area_m2": round(float(floor_poly.area), 4),
                "walkable_area_m2": round(float(walk.area), 4),
                "num_walkable_regions": num_regions,
                "reachability_ratio": round(float(reach_ratio), 4),
                "is_fully_reachable": num_regions == 1,
            }
        )

    # Extract doors / open connections and connect multi-room walkable regions.
    portals, bridges = _extract_door_portals_and_bridges(
        layout=layout,
        rooms_dict=rooms_dict,
        room_offsets=room_offsets,
        robot_width=eff_robot_width,
    )
    walkable_parts = [w for w in per_room_walkable.values() if not w.is_empty]
    walkable_parts.extend(bridges)
    walkable_world = unary_union(walkable_parts) if walkable_parts else Polygon()
    floor_union = unary_union(floor_polys) if floor_polys else Polygon()
    obstacle_union = unary_union(obstacle_polys) if obstacle_polys else None

    # Save 2D occupancy grid.
    manifest_path = (
        Path(output_path).resolve()
        if output_path is not None
        else (scene_root / "planning_manifest.json")
    )
    occ_grid_path = manifest_path.parent / "occupancy_grid.npy"
    occupancy_meta = _build_occupancy_grid(
        floor_union=floor_union,
        obstacle_union=obstacle_union,
        resolution_m=occupancy_resolution_m,
        output_npy_path=occ_grid_path,
    )

    # Sample robot spawn poses balanced across navigable rooms.
    robot_spawns: list[dict[str, Any]] = []
    navigable_rooms = [
        rid for rid, w in per_room_walkable.items() if not w.is_empty and w.area > 0.05
    ]
    if navigable_rooms:
        per_room_quota = max(1, math.ceil(num_spawn_poses / len(navigable_rooms)))
        for rid in navigable_rooms:
            f_centers = per_room_furniture_centers.get(rid) or []
            target = np.mean(f_centers, axis=0) if f_centers else None
            robot_spawns.extend(
                _sample_spawns_from_polygon(
                    poly=per_room_walkable[rid],
                    robot_width=eff_robot_width,
                    num_spawns=per_room_quota,
                    room_id=rid,
                    look_target_xy=target,
                    min_spacing_m=max(0.45, eff_robot_width * 0.85),
                )
            )
        robot_spawns.sort(key=lambda s: s["clearance_m"], reverse=True)
        robot_spawns = robot_spawns[:num_spawn_poses]

    # Build coarse navigation graph waypoints (room hubs + traversable portals).
    nav_waypoints: list[dict[str, Any]] = []
    for rid in navigable_rooms:
        best_spawn = next((s for s in robot_spawns if s["room_id"] == rid), None)
        if best_spawn is not None:
            nav_waypoints.append(
                {
                    "waypoint_id": f"hub_{rid}",
                    "kind": "room_hub",
                    "room_id": rid,
                    "position": [best_spawn["x"], best_spawn["y"], 0.0],
                    "clearance_m": best_spawn["clearance_m"],
                }
            )
    for portal in portals:
        if portal["traversable"]:
            nav_waypoints.append(
                {
                    "waypoint_id": f"portal_{portal['portal_id']}",
                    "kind": f"portal_{portal['opening_type']}",
                    "room_id": portal["room_a"],
                    "connects_to_room": portal["room_b"],
                    "position": portal["world_position"],
                    "width_m": portal["width_m"],
                }
            )

    # Index support surfaces first so manipulands can resolve parent_object_id.
    surface_to_parent: dict[tuple[str, str], str] = {}
    surface_objects_map: dict[tuple[str, str], list[str]] = {}
    raw_surfaces: list[tuple[str, str, dict[str, Any]]] = []

    for room_id, room_data in rooms_dict.items():
        for oid, obj_data in (room_data.get("objects") or {}).items():
            for surf in obj_data.get("support_surfaces") or []:
                sid = str(surf.get("surface_id", ""))
                if sid:
                    surface_to_parent[(room_id, sid)] = oid
                    surface_objects_map.setdefault((room_id, sid), [])
                    raw_surfaces.append((room_id, oid, surf))

    # Build semantic & manipulation object catalog.
    objects_catalog: list[dict[str, Any]] = []
    for room_id, room_data in rooms_dict.items():
        ox, oy = room_offsets.get(room_id, (0.0, 0.0))
        for oid, obj_data in (room_data.get("objects") or {}).items():
            otype = obj_data.get("object_type", "unknown")
            if otype in ("wall", "floor"):
                continue

            meta = obj_data.get("metadata") or {}
            tf = obj_data.get("transform") or {}
            local_t = np.asarray(tf.get("translation", [0.0, 0.0, 0.0]), dtype=float)
            rot_wxyz = [float(v) for v in tf.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0])]
            world_t = [
                round(float(local_t[0] + ox), 5),
                round(float(local_t[1] + oy), 5),
                round(float(local_t[2]), 5),
            ]

            aabb_world = None
            dims_m = None
            res = _object_world_corners(obj_data, (ox, oy))
            if res is not None:
                corners, _, _ = res
                wmin = corners.min(axis=0)
                wmax = corners.max(axis=0)
                aabb_world = {
                    "min": [round(float(v), 4) for v in wmin],
                    "max": [round(float(v), 4) for v in wmax],
                }
                bmin = np.asarray(obj_data["bbox_min"], dtype=float)
                bmax = np.asarray(obj_data["bbox_max"], dtype=float)
                dims_m = [round(float(v), 4) for v in (bmax - bmin)]

            sdf_resolved = _resolve_scene_path(
                obj_data.get("sdf_path"), scene_root, room_id=room_id
            )
            sdf_info = _parse_sdf_physics_and_joints(sdf_resolved)
            bmap_entry = body_map_by_obj.get((room_id, oid), {})

            mat_name = (
                meta.get("material")
                or bmap_entry.get("material")
                or infer_material_from_name(
                    f"{obj_data.get('name', '')} {obj_data.get('description', '')}"
                )
            )
            contact_props = get_contact_properties(mat_name)
            mass_kg = (
                meta.get("mass_kg")
                if meta.get("mass_kg") is not None
                else (
                    bmap_entry.get("mass_kg")
                    if bmap_entry.get("mass_kg") is not None
                    else sdf_info["mass_kg"]
                )
            )
            joints = sdf_info["joints"]
            is_articulated = bool(meta.get("is_articulated") or len(joints) > 0)

            placement = obj_data.get("placement_info") or {}
            parent_surface_id = placement.get("parent_surface_id")
            parent_object_id = (
                surface_to_parent.get((room_id, str(parent_surface_id)))
                if parent_surface_id
                else None
            )
            if parent_surface_id:
                surface_objects_map.setdefault((room_id, str(parent_surface_id)), []).append(
                    oid
                )

            if is_articulated:
                mobility = "articulated"
            elif otype == "manipuland":
                mobility = "manipulable"
            elif otype in ("wall_mounted", "ceiling_mounted") or meta.get(
                "asset_source"
            ) == "thin_covering":
                mobility = "static"
            elif bmap_entry.get("is_static", False):
                mobility = "furniture_welded"
            else:
                mobility = "dynamic_furniture"

            graspable = False
            if otype == "manipuland":
                max_horz = max(dims_m[0], dims_m[1]) if dims_m else 0.25
                est_mass = float(mass_kg) if mass_kg is not None else 1.0
                graspable = (max_horz <= 0.70) and (est_mass <= 15.0)

            objects_catalog.append(
                {
                    "object_id": oid,
                    "room_id": room_id,
                    "name": obj_data.get("name", oid),
                    "description": obj_data.get("description", ""),
                    "object_type": otype,
                    "mobility": mobility,
                    "graspable_candidate": graspable,
                    "is_articulated": is_articulated,
                    "settled_pose": {
                        "translation": world_t,
                        "rotation_wxyz": [round(v, 6) for v in rot_wxyz],
                    },
                    "dimensions_m": dims_m,
                    "aabb_world": aabb_world,
                    "mass_kg": round(float(mass_kg), 4) if mass_kg is not None else None,
                    "material": mat_name,
                    "friction": {
                        "static": sdf_info["static_friction"]
                        or round(contact_props.static_friction, 4),
                        "dynamic": sdf_info["dynamic_friction"]
                        or round(contact_props.dynamic_friction, 4),
                        "torsional": sdf_info["torsional_friction"]
                        or round(contact_props.torsional_friction, 4),
                    },
                    "parent_surface_id": parent_surface_id,
                    "parent_object_id": parent_object_id,
                    "sdf_path": _rel_str(sdf_resolved, scene_root),
                    "joints": joints,
                }
            )

    # Build support surface catalog with collision-free approach poses.
    support_surfaces_catalog: list[dict[str, Any]] = []
    for room_id, parent_oid, surf in raw_surfaces:
        sid = str(surf.get("surface_id", ""))
        ox, oy = room_offsets.get(room_id, (0.0, 0.0))
        stf = surf.get("transform") or {}
        st_local = np.asarray(stf.get("translation", [0.0, 0.0, 0.0]), dtype=float)
        st_world = np.array([st_local[0] + ox, st_local[1] + oy, st_local[2]], dtype=float)
        sR = _quat_wxyz_to_matrix(stf.get("rotation_wxyz", [1.0, 0.0, 0.0, 0.0]))
        sbmin = surf.get("bounding_box_min") or [-0.25, -0.25, 0.0]
        sbmax = surf.get("bounding_box_max") or [0.25, 0.25, 0.3]
        scorners = _transform_points(_aabb_corners(sbmin, sbmax), st_world, sR)
        swmin = scorners.min(axis=0)
        swmax = scorners.max(axis=0)
        z_height = float(st_world[2])

        approach_poses = _sample_surface_approach_poses(
            surface_corners_xy=scorners[:4, :2],
            surface_center_xy=st_world[:2],
            walkable_world=walkable_world,
            profile=profile,
            max_poses=3,
        )
        support_surfaces_catalog.append(
            {
                "surface_id": sid,
                "parent_object_id": parent_oid,
                "room_id": room_id,
                "world_center": [round(float(v), 4) for v in st_world],
                "z_height_m": round(z_height, 4),
                "size_xy_m": [
                    round(float(sbmax[0] - sbmin[0]), 4),
                    round(float(sbmax[1] - sbmin[1]), 4),
                ],
                "aabb_world": {
                    "min": [round(float(v), 4) for v in swmin],
                    "max": [round(float(v), 4) for v in swmax],
                },
                "within_robot_reach_z": (
                    profile.manip_min_z_m <= z_height <= profile.manip_max_z_m
                ),
                "objects_on_surface": surface_objects_map.get((room_id, sid), []),
                "approach_poses": approach_poses,
            }
        )

    # Resolve sibling export artifacts.
    usd_dir = scene_root / "mujoco" / "usd"
    usd_scene_files = sorted(usd_dir.glob("*.usda")) if usd_dir.exists() else []
    usd_scene_path = usd_scene_files[0] if usd_scene_files else None
    photoreal_dir = scene_root / "photoreal"
    preview_pngs: list[Path] = []
    if photoreal_dir.exists():
        renders_dir = photoreal_dir / "renders"
        if renders_dir.exists():
            preview_pngs.extend(sorted(renders_dir.glob("*.png")))
        preview_pngs.extend(sorted(photoreal_dir.glob("preview_*.png")))

    artifacts = {
        "settled_house_state": _rel_str(resolved_state_path, scene_root),
        "mujoco_xml": _rel_str(scene_root / "mujoco" / "scene.xml", scene_root),
        "mujoco_body_map": _rel_str(body_map_path, scene_root),
        "physics_report": _rel_str(physics_report_path, scene_root),
        "usd_scene": _rel_str(usd_scene_path, scene_root),
        "usd_validation_report": _rel_str(usd_report_path, scene_root),
        "isaac_lab_manifest": _rel_str(
            usd_dir / "isaac_lab_scene_manifest.json", scene_root
        ),
        "isaac_lab_snippet": _rel_str(
            usd_dir / "isaac_lab_env_snippet.py", scene_root
        ),
        "photoreal_blend": _rel_str(
            photoreal_dir / "house_photoreal.blend", scene_root
        ),
        "photoreal_report": _rel_str(photoreal_report_path, scene_root),
        "photoreal_previews": [
            p for p in (_rel_str(png, scene_root) for png in preview_pngs) if p
        ],
        "occupancy_grid": _rel_str(occ_grid_path, scene_root),
    }

    mujoco_passed = (
        bool(physics_report.get("passed", False))
        if physics_report is not None
        else (
            bool(sim_export_report.get("mujoco_passed", False))
            if sim_export_report is not None
            else None
        )
    )
    usd_passed = (
        bool(usd_report.get("passed", False))
        if usd_report is not None
        else (
            bool(sim_export_report.get("usd_passed", False))
            if sim_export_report is not None
            else None
        )
    )
    has_spawns = len(robot_spawns) > 0
    total_walkable_area = round(float(walkable_world.area), 4)
    walkable_regions_total = (
        0
        if walkable_world.is_empty
        else (
            len(walkable_world.geoms)
            if isinstance(walkable_world, MultiPolygon)
            else 1
        )
    )
    verified = (
        (mujoco_passed is not False)
        and (usd_passed is not False)
        and has_spawns
        and total_walkable_area > 0.25
    )

    manifest = {
        "schema_version": "1.0",
        "scene_id": scene_root.name,
        "house_prompt": layout.get("house_prompt", ""),
        "robot_profile": {
            **asdict(profile),
            "effective_robot_width_m": eff_robot_width,
        },
        "verified": verified,
        "verification": {
            "mujoco_passed": mujoco_passed,
            "usd_passed": usd_passed,
            "has_valid_spawns": has_spawns,
            "num_valid_spawns": len(robot_spawns),
            "total_walkable_area_m2": total_walkable_area,
            "total_walkable_regions": walkable_regions_total,
            "photoreal_rendered": bool(preview_pngs),
            "mujoco_metrics": (
                {
                    "raw_initial_penetration_mm": physics_report.get(
                        "raw_initial_penetration_mm"
                    ),
                    "final_penetration_mm": physics_report.get("final_penetration_mm"),
                    "max_terminal_linear_vel_mps": physics_report.get(
                        "max_terminal_linear_vel_mps"
                    ),
                    "num_unstable_manipulands": len(
                        physics_report.get("unstable_manipulands", [])
                    ),
                }
                if physics_report is not None
                else None
            ),
            "photoreal_metrics": (
                {
                    "lighting_preset": photoreal_report.get("lighting_preset"),
                    "samples": photoreal_report.get("samples"),
                    "num_rendered_views": len(
                        photoreal_report.get("rendered_previews", [])
                    ),
                }
                if photoreal_report is not None
                else None
            ),
        },
        "artifacts": artifacts,
        "navigation": {
            "occupancy_grid": occupancy_meta,
            "rooms": rooms_summary,
            "portals": portals,
            "waypoints": nav_waypoints,
            "robot_spawns": robot_spawns,
        },
        "objects": objects_catalog,
        "support_surfaces": support_surfaces_catalog,
        "counts": {
            "rooms": len(rooms_summary),
            "objects_total": len(objects_catalog),
            "manipulands": sum(
                1 for o in objects_catalog if o["object_type"] == "manipuland"
            ),
            "graspable_candidates": sum(
                1 for o in objects_catalog if o["graspable_candidate"]
            ),
            "articulated_objects": sum(
                1 for o in objects_catalog if o["is_articulated"]
            ),
            "support_surfaces": len(support_surfaces_catalog),
            "reachable_support_surfaces": sum(
                1
                for s in support_surfaces_catalog
                if s["within_robot_reach_z"] and len(s["approach_poses"]) > 0
            ),
        },
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    console_logger.info(
        f"Wrote planning manifest to {manifest_path} "
        f"(verified={verified}, spawns={len(robot_spawns)}, "
        f"objects={len(objects_catalog)}, surfaces={len(support_surfaces_catalog)})"
    )
    return manifest_path
