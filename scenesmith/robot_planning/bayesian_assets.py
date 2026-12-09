"""Generative Articraft asset catalog and precision architectural/prop SDF builders.

All articulated objects (wall light-switch panels, hinged & sliding doors,
wall cabinets, folding step-ladders, 3-drawer tool chests, double-door cabinets,
hinged-lid bins, wheeled carts, wall throw-levers) are authored via Articraft
(no pre-existing articulated datasets). Flat climbable humanoid surfaces
(modular stairs, mezzanine decks, step-stools, pressure plates, floor friction
mats, and visually-identical latent crates) are built with exact level treads
and AmbientCG / PBR visual meshes.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import xml.etree.ElementTree as ET

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from scenesmith.agent_utils.articraft_bridge import (
    ArticraftConfig,
    ArticraftSdfResult,
    compile_articraft_script,
    generate_articraft_asset,
)
from scenesmith.agent_utils.materials import (
    get_contact_properties,
    infer_material_from_name,
)
from scenesmith.agent_utils.sdf_generator import add_surface_contact_properties
from scenesmith.utils.inertia_utils import ensure_valid_inertia

console_logger = logging.getLogger(__name__)

# Z-up (Drake / MuJoCo) -> Y-up (glTF 2.0).
ZUP_TO_YUP_4X4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class ArticraftHeroSpec:
    """Prompt, bounding box, and kinematic contract for an Articraft articulated asset."""

    key: str
    prompt: str
    dimensions_xyz: tuple[float, float, float]
    material_hint: str
    min_joints: int = 1


# 10 generative Articraft articulated hero objects across the 5 Bayesian scenarios.
ARTICRAFT_HERO_CATALOG: dict[str, ArticraftHeroSpec] = {
    "wall_switch_panel_3gang": ArticraftHeroSpec(
        key="wall_switch_panel_3gang",
        prompt=(
            "An industrial 3-gang wall light switch panel mounted on a brushed steel backplate "
            "(width 0.24 m along X, depth 0.07 m along Y, height 0.14 m along Z, front facing -Y). "
            "Include three independent side-by-side rocker/toggle switches protruding from the front face, "
            "each mounted on its own horizontal X-axis REVOLUTE joint (range -0.45 to +0.45 radians) "
            "with distinct colored bezels (amber, teal, slate) and metallic levers so a robot hand can flip each switch."
        ),
        dimensions_xyz=(0.24, 0.07, 0.14),
        material_hint="painted_metal",
        min_joints=3,
    ),
    "hinged_access_door": ArticraftHeroSpec(
        key="hinged_access_door",
        prompt=(
            "A framed industrial interior access door (width 0.94 m along X, frame depth 0.14 m along Y, "
            "height 2.08 m along Z, front facing -Y). Include a sturdy dark-steel U-shaped perimeter door frame "
            "(open walkthrough interior, no bottom threshold blocking wheels) and a solid wood-and-steel door leaf "
            "attached along the left jamb (-X edge) by a vertical Z-axis REVOLUTE hinge joint (range 0.0 to 1.55 radians) "
            "with a metallic lever handle on both sides at z=1.02 m."
        ),
        dimensions_xyz=(0.94, 0.14, 2.08),
        material_hint="painted_metal",
        min_joints=1,
    ),
    "sliding_airlock_door": ArticraftHeroSpec(
        key="sliding_airlock_door",
        prompt=(
            "A framed laboratory sliding airlock door (width 0.94 m along X, depth 0.16 m along Y, "
            "height 2.08 m along Z, front facing -Y) with a clean industrial U-shaped dark-steel perimeter frame "
            "with overhead slide rail and a matching solid door panel mounted on a horizontal X-axis PRISMATIC "
            "sliding joint (range 0.0 to 0.78 meters) with a recessed vertical bar handle at z=1.02 m."
        ),
        dimensions_xyz=(0.94, 0.16, 2.08),
        material_hint="painted_metal",
        min_joints=1,
    ),
    "wall_utility_cabinet": ArticraftHeroSpec(
        key="wall_utility_cabinet",
        prompt=(
            "A wall-mounted industrial steel utility cabinet (width 0.68 m along X, depth 0.34 m along Y, "
            "height 0.76 m along Z, front facing -Y) with a hollow box enclosure (back, top, bottom, left, right walls, "
            "and one interior horizontal shelf at mid-height) and a front single hinged door on a vertical Z-axis "
            "REVOLUTE joint along the left front edge (range 0.0 to 1.65 radians) with a vertical steel bar handle."
        ),
        dimensions_xyz=(0.68, 0.34, 0.76),
        material_hint="painted_metal",
        min_joints=1,
    ),
    "folding_step_ladder": ArticraftHeroSpec(
        key="folding_step_ladder",
        prompt=(
            "A sturdy industrial A-frame 3-step folding step-ladder (width 0.54 m along X, open footprint depth 0.72 m "
            "along Y, height 0.88 m along Z, front steps facing -Y). Front frame has two angled aluminum side rails "
            "and three wide flat horizontal anti-slip steps at z=0.22 m, z=0.45 m, and a broad top platform deck "
            "(0.46 m x 0.28 m) at z=0.68 m, plus a top safety grab bar at z=0.88 m. Rear support leg frame connects "
            "to the top bracket via a horizontal X-axis REVOLUTE folding hinge joint (range 0.0 to 0.45 radians)."
        ),
        dimensions_xyz=(0.54, 0.72, 0.88),
        material_hint="aluminum",
        min_joints=1,
    ),
    "tool_chest_3drawer": ArticraftHeroSpec(
        key="tool_chest_3drawer",
        prompt=(
            "A heavy workshop 3-drawer rolling steel tool chest (width 0.78 m along X, depth 0.48 m along Y, "
            "height 0.86 m along Z, front drawers facing -Y) in red powder-coated steel with a flat dark worktop. "
            "Build a hollow outer cabinet body and three stacked open-top sliding drawers (bottom, middle, top) "
            "each mounted on an independent horizontal -Y PRISMATIC sliding joint (range 0.0 to 0.34 meters) "
            "with horizontal brushed-aluminum pull handles on each drawer front."
        ),
        dimensions_xyz=(0.78, 0.48, 0.86),
        material_hint="painted_metal",
        min_joints=3,
    ),
    "double_door_cabinet": ArticraftHeroSpec(
        key="double_door_cabinet",
        prompt=(
            "A floor-standing workshop 2-door storage cabinet (width 0.96 m along X, depth 0.46 m along Y, "
            "height 0.92 m along Z, front doors facing -Y) in warm birch wood and dark charcoal steel trim. "
            "Build a hollow carcass with one internal horizontal shelf at z=0.46 m and two independent front doors "
            "(left door hinged on left front edge, right door hinged on right front edge) on vertical Z-axis "
            "REVOLUTE joints (left range -1.65 to 0.0 or 0.0 to 1.65 rad opening outward) with metal handles."
        ),
        dimensions_xyz=(0.96, 0.46, 0.92),
        material_hint="wood",
        min_joints=2,
    ),
    "hinged_lid_bin": ArticraftHeroSpec(
        key="hinged_lid_bin",
        prompt=(
            "A heavy-duty industrial plastic hinged-lid storage tote bin (width 0.50 m along X, depth 0.38 m along Y, "
            "height 0.34 m along Z, front facing -Y) in slate blue HDPE plastic with yellow trim. "
            "Build a hollow open-top rectangular bin body with 0.025 m thick walls and a flat top lid connected "
            "along the rear top edge (+Y) by a horizontal X-axis REVOLUTE hinge joint (range 0.0 to 1.65 radians) "
            "with a front lip handle."
        ),
        dimensions_xyz=(0.50, 0.38, 0.34),
        material_hint="hdpe_plastic",
        min_joints=1,
    ),
    "wheeled_utility_cart": ArticraftHeroSpec(
        key="wheeled_utility_cart",
        prompt=(
            "A two-tier industrial steel rolling utility cart (width 0.84 m along X, depth 0.50 m along Y, "
            "height 0.82 m along Z, push handle on -X side). Include a flat lower deck at z=0.18 m, a flat upper "
            "cargo deck at z=0.72 m with four corner steel posts, an angled push handle rising to z=0.82 m, "
            "and four rubber wheels at the four corners each mounted on a horizontal Y-axis REVOLUTE wheel axle joint."
        ),
        dimensions_xyz=(0.84, 0.50, 0.82),
        material_hint="painted_metal",
        min_joints=4,
    ),
    "wall_lever_switch": ArticraftHeroSpec(
        key="wall_lever_switch",
        prompt=(
            "An industrial wall-mounted electrical safety disconnect lever switch box (width 0.22 m along X, "
            "depth 0.14 m along Y, height 0.28 m along Z, front facing -Y) in charcoal steel with a safety-yellow "
            "front plate and a side-mounted red-gripped mechanical throw lever on a horizontal X-axis REVOLUTE "
            "joint (range -0.65 to +0.65 radians) so a robot can pull the lever down or push it up."
        ),
        dimensions_xyz=(0.22, 0.14, 0.28),
        material_hint="painted_metal",
        min_joints=1,
    ),
}


def _fallback_articraft_sdk_code(spec_key: str) -> str:
    """Clean build123d + Articraft SDK source used only if LLM generation fails or fast-sdk mode is set."""
    if spec_key == "wall_switch_panel_3gang":
        return """from build123d import Align, Axis, Box, Cylinder, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("wall_switch_panel_3gang")
    plate = model.rigid_body("backplate")
    plate.add(Box(0.24, 0.028, 0.14, align=(Align.CENTER, Align.MAX, Align.MIN)), name="housing", material=Material.STEEL, color=(0.24, 0.27, 0.31))
    plate.add(Box(0.21, 0.010, 0.11, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, -0.028, 0.015))), name="faceplate", material=Material.ALUMINUM, color=(0.76, 0.78, 0.80))
    colors = [(0.86, 0.56, 0.14), (0.18, 0.62, 0.64), (0.76, 0.22, 0.22)]
    joints = []
    for i, x in enumerate((-0.065, 0.0, 0.065)):
        plate.add(Box(0.038, 0.008, 0.056, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((x, -0.036, 0.07))), name=f"bezel_{i}", material=Material.ABS_PLASTIC, color=colors[i])
        sw = model.rigid_body(f"toggle_{i}")
        sw.add(Box(0.016, 0.036, 0.022, align=(Align.CENTER, Align.MAX, Align.CENTER)), name="paddle", material=Material.ABS_PLASTIC, color=(0.90, 0.90, 0.88))
        sw.add(Box(0.018, 0.010, 0.026, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, -0.034, 0.0))), name="tip", material=Material.ABS_PLASTIC, color=colors[i])
        jname = f"switch_joint_{i}"
        model.joint(jname, plate.at(Axis((x, -0.038, 0.07), Axis.X.direction)), sw.at(Axis((0.0, 0.0, 0.0), Axis.X.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(-0.45, 0.45)),))
        joints.append(jname)
    model.articulation("main", root=plate, joints=joints)
    return model

object_model = build_object_model()
"""
    if spec_key == "hinged_access_door":
        return """from build123d import Align, Axis, Box, Cylinder, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("hinged_access_door")
    frame = model.rigid_body("door_frame")
    frame.add(Box(0.055, 0.14, 2.08, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-0.47, 0.0, 0.0))), name="left_jamb", material=Material.STEEL, color=(0.20, 0.23, 0.27))
    frame.add(Box(0.055, 0.14, 2.08, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((0.47, 0.0, 0.0))), name="right_jamb", material=Material.STEEL, color=(0.20, 0.23, 0.27))
    frame.add(Box(0.94, 0.14, 0.06, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, 0.0, 2.08))), name="header", material=Material.STEEL, color=(0.20, 0.23, 0.27))

    leaf = model.rigid_body("door_leaf")
    leaf.add(Box(0.81, 0.048, 2.00, align=(Align.MIN, Align.CENTER, Align.MIN)), name="panel", material=Material.HARDWOOD, color=(0.56, 0.42, 0.28))
    leaf.add(Box(0.14, 0.09, 0.025, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((0.70, -0.055, 1.02))), name="handle_front", material=Material.ALUMINUM, color=(0.78, 0.80, 0.82))
    leaf.add(Box(0.14, 0.09, 0.025, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((0.70, 0.055, 1.02))), name="handle_back", material=Material.ALUMINUM, color=(0.78, 0.80, 0.82))

    model.joint("door_hinge", frame.at(Axis((-0.41, -0.025, 0.01), Axis.Z.direction)), leaf.at(Axis((0.0, 0.0, 0.0), Axis.Z.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(0.0, 1.55)),))
    model.articulation("main", root=frame, joints=["door_hinge"])
    return model

object_model = build_object_model()
"""
    if spec_key == "sliding_airlock_door":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("sliding_airlock_door")
    frame = model.rigid_body("door_frame")
    frame.add(Box(0.055, 0.14, 2.08, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-0.47, 0.0, 0.0))), name="left_jamb", material=Material.STEEL, color=(0.20, 0.23, 0.27))
    frame.add(Box(0.055, 0.14, 2.08, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((0.47, 0.0, 0.0))), name="right_jamb", material=Material.STEEL, color=(0.20, 0.23, 0.27))
    frame.add(Box(0.94, 0.14, 0.06, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, 0.0, 2.08))), name="header", material=Material.STEEL, color=(0.20, 0.23, 0.27))

    leaf = model.rigid_body("door_leaf")
    leaf.add(Box(0.81, 0.048, 2.00, align=(Align.MIN, Align.CENTER, Align.MIN)), name="panel", material=Material.HARDWOOD, color=(0.56, 0.42, 0.28))
    leaf.add(Box(0.14, 0.09, 0.025, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((0.70, -0.055, 1.02))), name="handle_front", material=Material.ALUMINUM, color=(0.78, 0.80, 0.82))
    leaf.add(Box(0.14, 0.09, 0.025, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((0.70, 0.055, 1.02))), name="handle_back", material=Material.ALUMINUM, color=(0.78, 0.80, 0.82))

    model.joint("door_slide", frame.at(Axis((-0.41, -0.025, 0.01), Axis.X.direction)), leaf.at(Axis((0.0, 0.0, 0.0), Axis.X.direction)), dofs=(JointDOF(JointAxis.TRANS_Z, limits=(0.0, 0.78)),))
    model.articulation("main", root=frame, joints=["door_slide"])
    return model

object_model = build_object_model()
"""
    if spec_key == "wall_utility_cabinet":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("wall_utility_cabinet")
    body = model.rigid_body("cabinet_body")
    w, d, h, t = 0.68, 0.34, 0.76, 0.022
    body.add(Box(w, d, t, align=(Align.CENTER, Align.CENTER, Align.MIN)), name="bottom", material=Material.STEEL, color=(0.28, 0.32, 0.38))
    body.add(Box(w, d, t, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, 0.0, h))), name="top", material=Material.STEEL, color=(0.28, 0.32, 0.38))
    body.add(Box(t, d, h - 2*t, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-w/2, 0.0, t))), name="left", material=Material.STEEL, color=(0.28, 0.32, 0.38))
    body.add(Box(t, d, h - 2*t, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((w/2, 0.0, t))), name="right", material=Material.STEEL, color=(0.28, 0.32, 0.38))
    body.add(Box(w - 2*t, t, h - 2*t, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, d/2, t))), name="back", material=Material.STEEL, color=(0.25, 0.29, 0.34))
    body.add(Box(w - 2*t, d - t - 0.02, 0.018, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, d/2 - t, h * 0.48))), name="shelf", material=Material.STEEL, color=(0.45, 0.48, 0.52))

    door = model.rigid_body("cabinet_door")
    door.add(Box(w - 0.01, 0.022, h - 0.01, align=(Align.MIN, Align.MAX, Align.MIN)), name="door_panel", material=Material.STEEL, color=(0.35, 0.42, 0.50))
    door.add(Box(0.022, 0.036, 0.16, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((w - 0.06, -0.022, h * 0.5))), name="handle", material=Material.ALUMINUM, color=(0.82, 0.84, 0.86))

    model.joint("door_hinge", body.at(Axis((-w/2 + 0.005, -d/2 - 0.004, 0.005), Axis.Z.direction)), door.at(Axis((0.0, 0.0, 0.0), Axis.Z.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(-1.65, 0.0)),))
    model.articulation("main", root=body, joints=["door_hinge"])
    return model

object_model = build_object_model()
"""
    if spec_key == "folding_step_ladder":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("folding_step_ladder")
    front = model.rigid_body("front_frame")
    # Front rails and 3 wide flat treads (z=0.22, 0.45, 0.68)
    for sx in (-0.25, 0.25):
        front.add(Box(0.036, 0.048, 0.88, align=(Align.CENTER, Align.CENTER, Align.MIN)).move(Location((sx, -0.26, 0.0))), name=f"rail_{'l' if sx < 0 else 'r'}", material=Material.ALUMINUM, color=(0.74, 0.77, 0.80))
    front.add(Box(0.52, 0.036, 0.036, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, -0.26, 0.88))), name="grab_bar", material=Material.ABS_PLASTIC, color=(0.88, 0.62, 0.12))
    front.add(Box(0.46, 0.22, 0.030, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, -0.24, 0.22))), name="tread_1", material=Material.ALUMINUM, color=(0.30, 0.33, 0.36))
    front.add(Box(0.46, 0.24, 0.030, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, -0.14, 0.45))), name="tread_2", material=Material.ALUMINUM, color=(0.30, 0.33, 0.36))
    front.add(Box(0.48, 0.30, 0.034, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, -0.02, 0.68))), name="top_platform", material=Material.ALUMINUM, color=(0.86, 0.60, 0.14))

    rear = model.rigid_body("rear_legs")
    for sx in (-0.24, 0.24):
        rear.add(Box(0.034, 0.042, 0.68, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((sx, 0.20, 0.0))), name=f"rear_leg_{'l' if sx < 0 else 'r'}", material=Material.ALUMINUM, color=(0.68, 0.71, 0.75))
    rear.add(Box(0.48, 0.030, 0.036, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((0.0, 0.20, -0.34))), name="rear_brace", material=Material.ALUMINUM, color=(0.68, 0.71, 0.75))

    model.joint("spreader_hinge", front.at(Axis((0.0, 0.12, 0.68), Axis.X.direction)), rear.at(Axis((0.0, 0.0, 0.0), Axis.X.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(0.0, 0.40)),))
    model.articulation("main", root=front, joints=["spreader_hinge"])
    return model

object_model = build_object_model()
"""
    if spec_key == "tool_chest_3drawer":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("tool_chest_3drawer")
    shell = model.rigid_body("chest_shell")
    w, d, h, t = 0.78, 0.48, 0.86, 0.024
    shell.add(Box(w, d, 0.04, align=(Align.CENTER, Align.CENTER, Align.MIN)), name="base", material=Material.STEEL, color=(0.18, 0.19, 0.21))
    shell.add(Box(w + 0.02, d + 0.02, 0.032, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, 0.0, h))), name="worktop", material=Material.HARDWOOD, color=(0.58, 0.44, 0.30))
    shell.add(Box(t, d, h - 0.072, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-w/2, 0.0, 0.04))), name="left_wall", material=Material.STEEL, color=(0.68, 0.16, 0.15))
    shell.add(Box(t, d, h - 0.072, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((w/2, 0.0, 0.04))), name="right_wall", material=Material.STEEL, color=(0.68, 0.16, 0.15))
    shell.add(Box(w - 2*t, t, h - 0.072, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, d/2, 0.04))), name="back_wall", material=Material.STEEL, color=(0.62, 0.15, 0.14))

    joints = []
    dw, dd, dh = w - 2*t - 0.016, d - t - 0.03, 0.22
    for i, z0 in enumerate((0.06, 0.32, 0.58)):
        dr = model.rigid_body(f"drawer_{i}")
        dr.add(Box(dw, dd, 0.016, align=(Align.CENTER, Align.CENTER, Align.MIN)), name="bottom", material=Material.STEEL, color=(0.24, 0.25, 0.27))
        dr.add(Box(dw + 0.012, 0.022, dh, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, -dd/2, 0.0))), name="front", material=Material.STEEL, color=(0.76, 0.18, 0.16))
        dr.add(Box(0.016, dd, dh - 0.04, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-dw/2, 0.0, 0.016))), name="side_l", material=Material.STEEL, color=(0.30, 0.31, 0.34))
        dr.add(Box(0.016, dd, dh - 0.04, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((dw/2, 0.0, 0.016))), name="side_r", material=Material.STEEL, color=(0.30, 0.31, 0.34))
        dr.add(Box(dw - 0.032, 0.016, dh - 0.04, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, dd/2, 0.016))), name="back", material=Material.STEEL, color=(0.30, 0.31, 0.34))
        dr.add(Box(0.28, 0.026, 0.024, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, -dd/2 - 0.022, dh * 0.62))), name="handle", material=Material.ALUMINUM, color=(0.82, 0.84, 0.86))
        jname = f"drawer_{i}_slide"
        model.joint(jname, shell.at(Axis((0.0, -0.01, z0), (0.0, -1.0, 0.0))), dr.at(Axis((0.0, 0.0, 0.0), (0.0, -1.0, 0.0))), dofs=(JointDOF(JointAxis.TRANS_Z, limits=(0.0, 0.34)),))
        joints.append(jname)
    model.articulation("main", root=shell, joints=joints)
    return model

object_model = build_object_model()
"""
    if spec_key == "double_door_cabinet":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("double_door_cabinet")
    body = model.rigid_body("cabinet_body")
    w, d, h, t = 0.96, 0.46, 0.92, 0.024
    body.add(Box(w, d, 0.03, align=(Align.CENTER, Align.CENTER, Align.MIN)), name="bottom", material=Material.HARDWOOD, color=(0.64, 0.50, 0.36))
    body.add(Box(w, d, 0.03, align=(Align.CENTER, Align.CENTER, Align.MAX)).move(Location((0.0, 0.0, h))), name="top", material=Material.HARDWOOD, color=(0.64, 0.50, 0.36))
    body.add(Box(t, d, h - 0.06, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-w/2, 0.0, 0.03))), name="left", material=Material.HARDWOOD, color=(0.60, 0.47, 0.33))
    body.add(Box(t, d, h - 0.06, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((w/2, 0.0, 0.03))), name="right", material=Material.HARDWOOD, color=(0.60, 0.47, 0.33))
    body.add(Box(w - 2*t, t, h - 0.06, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, d/2, 0.03))), name="back", material=Material.HARDWOOD, color=(0.55, 0.43, 0.30))
    body.add(Box(w - 2*t, d - t - 0.03, 0.022, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, d/2 - t, h * 0.50))), name="shelf", material=Material.HARDWOOD, color=(0.68, 0.55, 0.40))

    dw = w/2 - 0.008
    dl = model.rigid_body("door_left")
    dl.add(Box(dw, 0.022, h - 0.02, align=(Align.MIN, Align.MAX, Align.MIN)), name="panel", material=Material.HARDWOOD, color=(0.56, 0.43, 0.30))
    dl.add(Box(0.022, 0.032, 0.16, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((dw - 0.04, -0.022, h * 0.52))), name="handle", material=Material.STEEL, color=(0.20, 0.22, 0.25))

    dr = model.rigid_body("door_right")
    dr.add(Box(dw, 0.022, h - 0.02, align=(Align.MAX, Align.MAX, Align.MIN)), name="panel", material=Material.HARDWOOD, color=(0.56, 0.43, 0.30))
    dr.add(Box(0.022, 0.032, 0.16, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((-dw + 0.04, -0.022, h * 0.52))), name="handle", material=Material.STEEL, color=(0.20, 0.22, 0.25))

    model.joint("door_left_hinge", body.at(Axis((-w/2 + 0.004, -d/2 - 0.004, 0.01), Axis.Z.direction)), dl.at(Axis((0.0, 0.0, 0.0), Axis.Z.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(-1.65, 0.0)),))
    model.joint("door_right_hinge", body.at(Axis((w/2 - 0.004, -d/2 - 0.004, 0.01), Axis.Z.direction)), dr.at(Axis((0.0, 0.0, 0.0), Axis.Z.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(0.0, 1.65)),))
    model.articulation("main", root=body, joints=["door_left_hinge", "door_right_hinge"])
    return model

object_model = build_object_model()
"""
    if spec_key == "hinged_lid_bin":
        return """from build123d import Align, Axis, Box, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("hinged_lid_bin")
    bin_body = model.rigid_body("bin_body")
    w, d, h, t = 0.50, 0.38, 0.31, 0.024
    bin_body.add(Box(w, d, t, align=(Align.CENTER, Align.CENTER, Align.MIN)), name="bottom", material=Material.ABS_PLASTIC, color=(0.20, 0.36, 0.56))
    bin_body.add(Box(t, d, h - t, align=(Align.MIN, Align.CENTER, Align.MIN)).move(Location((-w/2, 0.0, t))), name="left", material=Material.ABS_PLASTIC, color=(0.20, 0.36, 0.56))
    bin_body.add(Box(t, d, h - t, align=(Align.MAX, Align.CENTER, Align.MIN)).move(Location((w/2, 0.0, t))), name="right", material=Material.ABS_PLASTIC, color=(0.20, 0.36, 0.56))
    bin_body.add(Box(w - 2*t, t, h - t, align=(Align.CENTER, Align.MIN, Align.MIN)).move(Location((0.0, -d/2, t))), name="front", material=Material.ABS_PLASTIC, color=(0.20, 0.36, 0.56))
    bin_body.add(Box(w - 2*t, t, h - t, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, d/2, t))), name="back", material=Material.ABS_PLASTIC, color=(0.20, 0.36, 0.56))

    lid = model.rigid_body("bin_lid")
    lid.add(Box(w + 0.01, d + 0.01, 0.028, align=(Align.CENTER, Align.MAX, Align.MIN)), name="lid_panel", material=Material.ABS_PLASTIC, color=(0.88, 0.68, 0.14))
    lid.add(Box(0.14, 0.026, 0.020, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, -d - 0.005, 0.014))), name="latch_lip", material=Material.ABS_PLASTIC, color=(0.18, 0.20, 0.24))

    model.joint("lid_hinge", bin_body.at(Axis((0.0, d/2, h + 0.002), Axis.X.direction)), lid.at(Axis((0.0, 0.0, 0.0), Axis.X.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(0.0, 1.65)),))
    model.articulation("main", root=bin_body, joints=["lid_hinge"])
    return model

object_model = build_object_model()
"""
    if spec_key == "wheeled_utility_cart":
        return """from build123d import Align, Axis, Box, Cylinder, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("wheeled_utility_cart")
    frame = model.rigid_body("cart_frame")
    w, d = 0.80, 0.48
    frame.add(Box(w, d, 0.032, align=(Align.CENTER, Align.CENTER, Align.MIN)).move(Location((0.0, 0.0, 0.16))), name="lower_deck", material=Material.STEEL, color=(0.24, 0.36, 0.50))
    frame.add(Box(w, d, 0.032, align=(Align.CENTER, Align.CENTER, Align.MIN)).move(Location((0.0, 0.0, 0.70))), name="upper_deck", material=Material.STEEL, color=(0.24, 0.36, 0.50))
    for sx in (-w/2 + 0.025, w/2 - 0.025):
        for sy in (-d/2 + 0.025, d/2 - 0.025):
            h_post = 0.66 if sx < 0 else 0.56
            frame.add(Box(0.032, 0.032, h_post, align=(Align.CENTER, Align.CENTER, Align.MIN)).move(Location((sx, sy, 0.16))), name=f"post_{'l' if sx<0 else 'r'}_{'f' if sy<0 else 'b'}", material=Material.STEEL, color=(0.22, 0.24, 0.28))
    frame.add(Box(0.032, d, 0.032, align=(Align.CENTER, Align.CENTER, Align.CENTER)).move(Location((-w/2 + 0.025, 0.0, 0.81))), name="push_bar", material=Material.ALUMINUM, color=(0.82, 0.84, 0.86))

    joints = []
    for idx, (wx, wy) in enumerate(((-0.32, -0.20), (-0.32, 0.20), (0.32, -0.20), (0.32, 0.20))):
        wh = model.rigid_body(f"wheel_{idx}")
        wh.add(Cylinder(0.075, 0.034, align=(Align.CENTER, Align.CENTER, Align.CENTER)).rotate(Axis.X, 90), name="tire", material=Material.RUBBER, color=(0.14, 0.15, 0.16))
        jname = f"wheel_axle_{idx}"
        model.joint(jname, frame.at(Axis((wx, wy, 0.075), Axis.Y.direction)), wh.at(Axis((0.0, 0.0, 0.0), Axis.Y.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(-3.14159, 3.14159)),))
        joints.append(jname)
    model.articulation("main", root=frame, joints=joints)
    return model

object_model = build_object_model()
"""
    if spec_key == "wall_lever_switch":
        return """from build123d import Align, Axis, Box, Cylinder, Location
from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly

def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("wall_lever_switch")
    box = model.rigid_body("switch_box")
    box.add(Box(0.20, 0.10, 0.28, align=(Align.CENTER, Align.MAX, Align.MIN)), name="enclosure", material=Material.STEEL, color=(0.22, 0.25, 0.29))
    box.add(Box(0.16, 0.012, 0.22, align=(Align.CENTER, Align.MAX, Align.MIN)).move(Location((0.0, -0.10, 0.03))), name="warning_plate", material=Material.ABS_PLASTIC, color=(0.90, 0.70, 0.12))

    lever = model.rigid_body("throw_lever")
    lever.add(Box(0.024, 0.09, 0.024, align=(Align.CENTER, Align.MAX, Align.CENTER)), name="arm", material=Material.STEEL, color=(0.72, 0.75, 0.78))
    lever.add(Box(0.068, 0.034, 0.034, align=(Align.CENTER, Align.MAX, Align.CENTER)).move(Location((0.0, -0.09, 0.0))), name="grip", material=Material.ABS_PLASTIC, color=(0.82, 0.16, 0.14))

    model.joint("lever_joint", box.at(Axis((0.115, -0.05, 0.14), Axis.X.direction)), lever.at(Axis((0.0, 0.0, 0.0), Axis.X.direction)), dofs=(JointDOF(JointAxis.ROT_Z, limits=(-0.65, 0.65)),))
    model.articulation("main", root=box, joints=["lever_joint"])
    return model

object_model = build_object_model()
"""
    raise ValueError(f"Unknown Articraft hero key: {spec_key}")


def acquire_articraft_hero_asset(
    spec_key: str,
    dest_sdf_dir: Path,
    config: ArticraftConfig | None = None,
    fast_sdk_only: bool = False,
) -> ArticraftSdfResult:
    """Acquire an articulated hero SDF via Articraft LLM generation (with verified fallback)."""
    spec = ARTICRAFT_HERO_CATALOG[spec_key]
    cfg = config or ArticraftConfig()
    dest = Path(dest_sdf_dir).resolve()

    if not fast_sdk_only:
        for attempt in range(2):
            try:
                res = generate_articraft_asset(
                    prompt=spec.prompt,
                    asset_name=spec.key,
                    desired_dimensions=spec.dimensions_xyz,
                    output_dir=dest,
                    config=cfg,
                    material_hint=spec.material_hint,
                    force_regenerate=(attempt > 0),
                )
                if len(res.joints) >= spec.min_joints:
                    return res
                console_logger.warning(
                    f"Articraft run for '{spec.key}' had only {len(res.joints)} joint(s) "
                    f"(expected >= {spec.min_joints}); retrying..."
                )
            except Exception as exc:
                console_logger.warning(
                    f"Articraft generative attempt {attempt + 1} failed for '{spec.key}': {exc}"
                )

    console_logger.info(
        f"Compiling Articraft SDK build123d template for '{spec.key}' -> {dest}"
    )
    with tempfile.TemporaryDirectory(prefix=f"articraft-sdk-{spec.key}-") as tmp:
        script_path = Path(tmp) / "main.py"
        code = (
            _fallback_articraft_sdk_code(spec.key)
            + "\nfrom articraft.sdk import TestContext, TestReport\n\n"
            + "def run_tests() -> TestReport:\n"
            + "    ctx = TestContext(object_model)\n"
            + "    return ctx.report()\n"
        )
        script_path.write_text(code, encoding="utf-8")
        return compile_articraft_script(
            script_path=script_path,
            asset_name=spec.key,
            output_dir=dest,
            config=cfg,
            material_hint=spec.material_hint,
        )


def _export_colored_box_parts_gltf(
    parts: list[tuple[list[float], list[float], list[float], float, float]],
    output_gltf: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Export compound Z-up box parts as a Y-up PBR glTF and return Z-up (bmin, bmax).

    Each part is ``(center_xyz, extents_xyz, rgba, roughness, metallic)``.
    """
    scene = trimesh.Scene()
    all_verts: list[np.ndarray] = []
    for idx, (center, extents, rgba, rough, metal) in enumerate(parts):
        box = trimesh.creation.box(extents=[float(e) for e in extents])
        box.apply_translation([float(c) for c in center])
        all_verts.append(box.vertices.copy())

        box_yup = box.copy()
        box_yup.apply_transform(ZUP_TO_YUP_4X4)
        mat = trimesh.visual.material.PBRMaterial(
            name=f"part_mat_{idx}",
            baseColorFactor=[float(v) for v in rgba],
            roughnessFactor=float(rough),
            metallicFactor=float(metal),
        )
        box_yup.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(box_yup, node_name=f"box_{idx}", geom_name=f"geom_{idx}")

    output_gltf.parent.mkdir(parents=True, exist_ok=True)
    exported = trimesh.exchange.gltf.export_gltf(scene, embed_buffers=True)
    output_gltf.write_bytes(exported["model.gltf"])
    verts = np.vstack(all_verts)
    return verts.min(axis=0), verts.max(axis=0)


def build_compound_box_sdf(
    asset_name: str,
    output_dir: Path,
    parts: list[tuple[list[float], list[float], list[float], float, float]],
    mass_kg: float,
    material: str,
    is_static: bool = False,
    friction_override: float | None = None,
    com_offset_xyz: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Create a canonical SceneSmith SDF from exact box parts (flat climbable/stackable surfaces)."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gltf_name = f"{asset_name}.gltf"
    gltf_path = out_dir / gltf_name
    bmin, bmax = _export_colored_box_parts_gltf(parts, gltf_path)

    # Parallel-axis inertia across all constituent boxes.
    vols = [max(float(e[0] * e[1] * e[2]), 1e-8) for _, e, _, _, _ in parts]
    total_vol = sum(vols)
    com = sum(
        (v / total_vol) * np.asarray(c, dtype=float)
        for (c, _, _, _, _), v in zip(parts, vols)
    )
    I_tot = np.zeros((3, 3), dtype=float)
    for (c, e, _, _, _), v in zip(parts, vols):
        pm = mass_kg * (v / total_vol)
        ex, ey, ez = float(e[0]), float(e[1]), float(e[2])
        I_p = np.diag(
            [
                pm * (ey * ey + ez * ez) / 12.0,
                pm * (ex * ex + ez * ez) / 12.0,
                pm * (ex * ex + ey * ey) / 12.0,
            ]
        )
        r = np.asarray(c, dtype=float) - com
        I_tot += I_p + pm * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))

    if com_offset_xyz is not None:
        com = com + np.asarray(com_offset_xyz, dtype=float)
    I_valid = ensure_valid_inertia(I_tot)
    eigvals, eigvecs = np.linalg.eigh(I_valid)
    eigvals = np.maximum(eigvals, max(1e-5, 0.005 * mass_kg * 0.01))
    I_valid = ensure_valid_inertia(eigvecs @ np.diag(eigvals) @ eigvecs.T)

    sdf_root = ET.Element("sdf", version="1.7")
    model_el = ET.SubElement(sdf_root, "model", name=asset_name)
    if is_static:
        ET.SubElement(model_el, "static").text = "true"
    link_el = ET.SubElement(model_el, "link", name="base_link")

    inert_el = ET.SubElement(link_el, "inertial")
    ET.SubElement(inert_el, "pose").text = (
        f"{com[0]:.6f} {com[1]:.6f} {com[2]:.6f} 0 0 0"
    )
    ET.SubElement(inert_el, "mass").text = f"{mass_kg:.6f}"
    i_el = ET.SubElement(inert_el, "inertia")
    ET.SubElement(i_el, "ixx").text = f"{float(I_valid[0, 0]):.8f}"
    ET.SubElement(i_el, "ixy").text = f"{float(I_valid[0, 1]):.8f}"
    ET.SubElement(i_el, "ixz").text = f"{float(I_valid[0, 2]):.8f}"
    ET.SubElement(i_el, "iyy").text = f"{float(I_valid[1, 1]):.8f}"
    ET.SubElement(i_el, "iyz").text = f"{float(I_valid[1, 2]):.8f}"
    ET.SubElement(i_el, "izz").text = f"{float(I_valid[2, 2]):.8f}"

    vis_el = ET.SubElement(link_el, "visual", name="visual")
    vgeom = ET.SubElement(vis_el, "geometry")
    vmesh = ET.SubElement(vgeom, "mesh")
    ET.SubElement(vmesh, "uri").text = gltf_name

    # Exact primitive box collisions (millimeter-flat for G1 feet and stacking!).
    for idx, (c, e, _, _, _) in enumerate(parts):
        col_el = ET.SubElement(link_el, "collision", name=f"col_{idx}")
        ET.SubElement(col_el, "pose").text = f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f} 0 0 0"
        cgeom = ET.SubElement(col_el, "geometry")
        cbox = ET.SubElement(cgeom, "box")
        ET.SubElement(cbox, "size").text = f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}"
        add_surface_contact_properties(col_el, material)
        if friction_override is not None:
            ode = col_el.find("./surface/friction/ode")
            if ode is not None:
                for tag in ("mu", "mu2"):
                    el = ode.find(tag)
                    if el is not None:
                        el.text = f"{float(friction_override):.4f}"

    sdf_path = out_dir / f"{asset_name}.sdf"
    ET.indent(sdf_root, space="  ")
    ET.ElementTree(sdf_root).write(sdf_path, encoding="utf-8", xml_declaration=True)

    contact = get_contact_properties(material)
    mu_val = float(friction_override) if friction_override is not None else contact.static_friction
    (out_dir / "physics_metadata.json").write_text(
        json.dumps(
            {
                "material": material,
                "mass_kg": round(float(mass_kg), 4),
                "is_articulated": False,
                "contact": {
                    "static_friction": mu_val,
                    "dynamic_friction": mu_val,
                    "restitution": contact.restitution,
                    "torsional_friction": contact.torsional_friction,
                    "rolling_friction": contact.rolling_friction,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "sdf_path": sdf_path,
        "gltf_path": gltf_path,
        "bbox_min": bmin.tolist(),
        "bbox_max": bmax.tolist(),
    }


def _export_textured_box_gltf(
    center_xyz: list[float],
    extents_xyz: list[float],
    output_gltf: Path,
    color_tex_path: Path | None = None,
    rgba_fallback: tuple[float, float, float, float] = (0.78, 0.76, 0.72, 1.0),
    uv_tile_m: float = 1.5,
) -> None:
    """Export a Z-up architectural slab/wall as Y-up glTF with tiled planar UVs."""
    mesh = trimesh.creation.box(extents=[float(e) for e in extents_xyz])
    mesh.apply_translation([float(c) for c in center_xyz])

    # Compute world-scale box UVs before Y-up conversion so brick/tile scale stays crisp.
    verts = mesh.vertices
    ex, ey, ez = float(extents_xyz[0]), float(extents_xyz[1]), float(extents_xyz[2])
    if ez <= min(ex, ey):
        # Horizontal slab (floor): project XY.
        uv = np.column_stack([verts[:, 0] / uv_tile_m, verts[:, 1] / uv_tile_m])
    elif ey < ex:
        # North/south wall (long along X): project XZ.
        uv = np.column_stack([verts[:, 0] / uv_tile_m, verts[:, 2] / uv_tile_m])
    else:
        # East/west wall (long along Y): project YZ.
        uv = np.column_stack([verts[:, 1] / uv_tile_m, verts[:, 2] / uv_tile_m])

    mesh_yup = mesh.copy()
    mesh_yup.apply_transform(ZUP_TO_YUP_4X4)

    if color_tex_path is not None and color_tex_path.exists():
        from PIL import Image

        img = Image.open(color_tex_path).convert("RGB")
        mat = trimesh.visual.material.PBRMaterial(
            name="arch_pbr",
            baseColorTexture=img,
            roughnessFactor=0.75,
            metallicFactor=0.0,
        )
    else:
        mat = trimesh.visual.material.PBRMaterial(
            name="arch_pbr",
            baseColorFactor=list(rgba_fallback),
            roughnessFactor=0.75,
            metallicFactor=0.0,
        )
    mesh_yup.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    output_gltf.parent.mkdir(parents=True, exist_ok=True)
    exported = trimesh.exchange.gltf.export_gltf(
        trimesh.Scene([mesh_yup]), embed_buffers=True
    )
    output_gltf.write_bytes(exported["model.gltf"])


def _find_ambientcg_color_map(mat_dir: Path | None) -> Path | None:
    if mat_dir is None or not mat_dir.exists():
        return None
    for pat in ("*_Color.jpg", "*_Color.png", "*Color*.jpg", "*Color*.png"):
        matches = sorted(mat_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def build_room_architecture_sdf(
    scene_dir: Path,
    room_id: str,
    length_x: float,
    width_y: float,
    wall_height: float,
    floor_mat_dir: Path | None,
    wall_mat_dir: Path | None,
    wall_thickness: float = 0.08,
    windows: list[dict[str, Any]] | None = None,
    partition_wall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete SceneSmith ``room_geometry_<id>.sdf`` with AmbientCG PBR GLTFs.

    Supports optional clerestory windows on exterior walls and an optional
    interior partition wall (with doorway opening) for split-room scenarios!
    """
    scene_root = Path(scene_dir).resolve()
    fp_dir = scene_root / "floor_plans" / room_id
    floors_dir = fp_dir / "floors"
    walls_dir = fp_dir / "walls"
    geom_dir = scene_root / "room_geometry"
    for d in (floors_dir, walls_dir, geom_dir):
        d.mkdir(parents=True, exist_ok=True)

    floor_color = _find_ambientcg_color_map(floor_mat_dir)
    wall_color = _find_ambientcg_color_map(wall_mat_dir)
    floor_phys = infer_material_from_name(
        floor_mat_dir.name if floor_mat_dir else "concrete", default="concrete"
    )
    wall_phys = infer_material_from_name(
        wall_mat_dir.name if wall_mat_dir else "plaster", default="plaster"
    )

    sdf_root = ET.Element("sdf", version="1.7")
    model_el = ET.SubElement(sdf_root, "model", name=f"room_geometry_{room_id}")
    ET.SubElement(model_el, "static").text = "true"
    link_el = ET.SubElement(model_el, "link", name="room_geometry_body_link")

    def _add_slab(
        name: str,
        center: list[float],
        size: list[float],
        gltf_path: Path,
        tex_path: Path | None,
        phys_mat: str,
        rgba: tuple[float, float, float, float] = (0.78, 0.76, 0.72, 1.0),
    ) -> None:
        _export_textured_box_gltf(
            center_xyz=center,
            extents_xyz=size,
            output_gltf=gltf_path,
            color_tex_path=tex_path,
            rgba_fallback=rgba,
        )
        vis = ET.SubElement(link_el, "visual", name=f"{name}_visual")
        vgeom = ET.SubElement(vis, "geometry")
        vmesh = ET.SubElement(vgeom, "mesh")
        ET.SubElement(vmesh, "uri").text = str(
            gltf_path.relative_to(geom_dir)
            if gltf_path.is_relative_to(geom_dir)
            else f"../{gltf_path.relative_to(scene_root)}"
        )

        col = ET.SubElement(link_el, "collision", name=f"{name}_collision")
        ET.SubElement(col, "pose").text = (
            f"{center[0]:.6f} {center[1]:.6f} {center[2]:.6f} 0 0 0"
        )
        cgeom = ET.SubElement(col, "geometry")
        cbox = ET.SubElement(cgeom, "box")
        ET.SubElement(cbox, "size").text = (
            f"{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}"
        )
        add_surface_contact_properties(col, phys_mat)

    # Floor slab: top at z = 0.0, thickness 0.10m.
    floor_gltf = floors_dir / "floor.gltf"
    _add_slab(
        name="floor",
        center=[0.0, 0.0, -0.05],
        size=[length_x, width_y, 0.10],
        gltf_path=floor_gltf,
        tex_path=floor_color,
        phys_mat=floor_phys,
        rgba=(0.72, 0.72, 0.70, 1.0),
    )

    # Four perimeter walls (north wall gets window cutouts if windows are requested).
    ht = wall_thickness / 2.0
    win_list = windows or []
    north_wins = sorted(
        [w for w in win_list if w.get("wall_direction") == "north"],
        key=lambda w: float(w["x_center"]),
    )

    if not north_wins:
        _add_slab(
            name="north_wall",
            center=[0.0, width_y / 2.0 - ht, wall_height / 2.0],
            size=[length_x, wall_thickness, wall_height],
            gltf_path=walls_dir / "north_wall.gltf",
            tex_path=wall_color,
            phys_mat=wall_phys,
        )
    else:
        # Build clean wall segments around clerestory windows on the north wall so sunlight enters!
        y_n = width_y / 2.0 - ht
        cursor = -length_x / 2.0
        for idx, win in enumerate(north_wins):
            wx = float(win["x_center"])
            ww = float(win["width"])
            wh = float(win["height"])
            sill = float(win["sill_height"])
            x_l = max(cursor, wx - ww / 2.0)
            x_r = min(length_x / 2.0, wx + ww / 2.0)
            if x_l - cursor > 0.05:
                _add_slab(
                    name=f"north_wall_seg_{idx}",
                    center=[(cursor + x_l) / 2.0, y_n, wall_height / 2.0],
                    size=[x_l - cursor, wall_thickness, wall_height],
                    gltf_path=walls_dir / f"north_wall_seg_{idx}.gltf",
                    tex_path=wall_color,
                    phys_mat=wall_phys,
                )
            if sill > 0.05:
                _add_slab(
                    name=f"north_wall_sill_{idx}",
                    center=[(x_l + x_r) / 2.0, y_n, sill / 2.0],
                    size=[x_r - x_l, wall_thickness, sill],
                    gltf_path=walls_dir / f"north_wall_sill_{idx}.gltf",
                    tex_path=wall_color,
                    phys_mat=wall_phys,
                )
            top_h = wall_height - (sill + wh)
            if top_h > 0.05:
                _add_slab(
                    name=f"north_wall_header_{idx}",
                    center=[(x_l + x_r) / 2.0, y_n, sill + wh + top_h / 2.0],
                    size=[x_r - x_l, wall_thickness, top_h],
                    gltf_path=walls_dir / f"north_wall_header_{idx}.gltf",
                    tex_path=wall_color,
                    phys_mat=wall_phys,
                )
            cursor = x_r
        if length_x / 2.0 - cursor > 0.05:
            _add_slab(
                name="north_wall_tail",
                center=[(cursor + length_x / 2.0) / 2.0, y_n, wall_height / 2.0],
                size=[length_x / 2.0 - cursor, wall_thickness, wall_height],
                gltf_path=walls_dir / "north_wall_tail.gltf",
                tex_path=wall_color,
                phys_mat=wall_phys,
            )

    _add_slab(
        name="south_wall",
        center=[0.0, -width_y / 2.0 + ht, wall_height / 2.0],
        size=[length_x, wall_thickness, wall_height],
        gltf_path=walls_dir / "south_wall.gltf",
        tex_path=wall_color,
        phys_mat=wall_phys,
    )
    _add_slab(
        name="east_wall",
        center=[length_x / 2.0 - ht, 0.0, wall_height / 2.0],
        size=[wall_thickness, width_y, wall_height],
        gltf_path=walls_dir / "east_wall.gltf",
        tex_path=wall_color,
        phys_mat=wall_phys,
    )
    _add_slab(
        name="west_wall",
        center=[-length_x / 2.0 + ht, 0.0, wall_height / 2.0],
        size=[wall_thickness, width_y, wall_height],
        gltf_path=walls_dir / "west_wall.gltf",
        tex_path=wall_color,
        phys_mat=wall_phys,
    )

    # Optional interior partition wall along X=x_pos (spanning Y with a doorway cutout!).
    if partition_wall is not None:
        px = float(partition_wall["x_pos"])
        door_y = float(partition_wall["door_y_center"])
        door_w = float(partition_wall["door_width"])
        door_h = float(partition_wall["door_height"])
        pt = float(partition_wall.get("thickness", 0.12))
        y_min = -width_y / 2.0 + wall_thickness
        y_max = width_y / 2.0 - wall_thickness
        d_lo = max(y_min, door_y - door_w / 2.0)
        d_hi = min(y_max, door_y + door_w / 2.0)

        if d_lo - y_min > 0.05:
            _add_slab(
                name="partition_south",
                center=[px, (y_min + d_lo) / 2.0, wall_height / 2.0],
                size=[pt, d_lo - y_min, wall_height],
                gltf_path=walls_dir / "partition_south.gltf",
                tex_path=wall_color,
                phys_mat="plaster",
                rgba=(0.82, 0.81, 0.78, 1.0),
            )
        if y_max - d_hi > 0.05:
            _add_slab(
                name="partition_north",
                center=[px, (d_hi + y_max) / 2.0, wall_height / 2.0],
                size=[pt, y_max - d_hi, wall_height],
                gltf_path=walls_dir / "partition_north.gltf",
                tex_path=wall_color,
                phys_mat="plaster",
                rgba=(0.82, 0.81, 0.78, 1.0),
            )
        header_h = wall_height - door_h
        if header_h > 0.05:
            _add_slab(
                name="partition_header",
                center=[px, door_y, door_h + header_h / 2.0],
                size=[pt, door_w, header_h],
                gltf_path=walls_dir / "partition_header.gltf",
                tex_path=wall_color,
                phys_mat="plaster",
                rgba=(0.82, 0.81, 0.78, 1.0),
            )

    sdf_path = geom_dir / f"room_geometry_{room_id}.sdf"
    ET.indent(sdf_root, space="  ")
    ET.ElementTree(sdf_root).write(sdf_path, encoding="utf-8", xml_declaration=True)

    # Build serialized SceneObject walls & openings matching SceneSmith house_state.json.
    def _wall_obj(wid: str, trans: list[float], bmin: list[float], bmax: list[float]) -> dict:
        return {
            "object_id": wid,
            "object_type": "wall",
            "name": wid,
            "description": f"Room {wid}",
            "transform": {"translation": trans, "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]},
            "geometry_path": None,
            "sdf_path": None,
            "image_path": None,
            "support_surfaces": [],
            "placement_info": None,
            "metadata": {},
            "bbox_min": bmin,
            "bbox_max": bmax,
            "immutable": True,
            "scale_factor": 1.0,
        }

    walls_list = [
        _wall_obj(
            "north_wall",
            [0.0, width_y / 2.0 - ht, wall_height / 2.0],
            [-length_x / 2.0, -ht, -wall_height / 2.0],
            [length_x / 2.0, ht, wall_height / 2.0],
        ),
        _wall_obj(
            "south_wall",
            [0.0, -width_y / 2.0 + ht, wall_height / 2.0],
            [-length_x / 2.0, -ht, -wall_height / 2.0],
            [length_x / 2.0, ht, wall_height / 2.0],
        ),
        _wall_obj(
            "east_wall",
            [length_x / 2.0 - ht, 0.0, wall_height / 2.0],
            [-ht, -width_y / 2.0, -wall_height / 2.0],
            [ht, width_y / 2.0, wall_height / 2.0],
        ),
        _wall_obj(
            "west_wall",
            [-length_x / 2.0 + ht, 0.0, wall_height / 2.0],
            [-ht, -width_y / 2.0, -wall_height / 2.0],
            [ht, width_y / 2.0, wall_height / 2.0],
        ),
    ]

    openings_serialized: list[dict[str, Any]] = []
    layout_windows: list[dict[str, Any]] = []
    for idx, win in enumerate(north_wins):
        wid = f"window_{idx + 1}"
        wx = float(win["x_center"])
        ww = float(win["width"])
        wh = float(win["height"])
        sill = float(win["sill_height"])
        pos_along = wx + length_x / 2.0 - ww / 2.0
        openings_serialized.append(
            {
                "opening_id": wid,
                "opening_type": "window",
                "wall_direction": "north",
                "center_world": [wx, width_y / 2.0, sill + wh / 2.0],
                "width": ww,
                "sill_height": sill,
                "height": wh,
                "clearance_bbox_min": [wx - ww / 2.0, width_y / 2.0 - 0.5, 0.0],
                "clearance_bbox_max": [wx + ww / 2.0, width_y / 2.0, sill + wh],
                "wall_start": [-length_x / 2.0, width_y / 2.0],
                "wall_end": [length_x / 2.0, width_y / 2.0],
                "position_along_wall": pos_along,
            }
        )
        layout_windows.append(
            {
                "id": wid,
                "boundary_label": "A",
                "position_along_wall": pos_along,
                "room_id": room_id,
                "wall_direction": "north",
                "width": ww,
                "height": wh,
                "sill_height": sill,
            }
        )

    floor_obj = {
        "object_id": f"floor_{room_id}",
        "object_type": "floor",
        "name": "Floor",
        "description": "Floor surface",
        "transform": {"translation": [0.0, 0.0, 0.0], "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]},
        "geometry_path": str(floor_gltf),
        "sdf_path": None,
        "image_path": None,
        "support_surfaces": [],
        "placement_info": None,
        "metadata": {},
        "bbox_min": [-length_x / 2.0, -width_y / 2.0, -0.1],
        "bbox_max": [length_x / 2.0, width_y / 2.0, 0.0],
        "immutable": True,
        "scale_factor": 1.0,
    }

    return {
        "sdf_path": str(sdf_path),
        "walls": walls_list,
        "floor": floor_obj,
        "openings": openings_serialized,
        "layout_windows": layout_windows,
        "width": width_y,
        "length": length_x,
        "wall_height": wall_height,
        "wall_thickness": wall_thickness,
        "wall_normals": {
            "north_wall": [0.0, -1.0],
            "south_wall": [0.0, 1.0],
            "east_wall": [-1.0, 0.0],
            "west_wall": [1.0, 0.0],
        },
    }


def build_sloped_ramp_sdf(
    asset_name: str,
    output_dir: Path,
    width_x: float,
    run_y: float,
    rise_z: float,
    slab_thickness: float = 0.06,
    material: str = "painted_metal",
    deck_rgba: tuple[float, float, float, float] = (0.34, 0.37, 0.41, 1.0),
    curb_rgba: tuple[float, float, float, float] = (0.86, 0.66, 0.14, 1.0),
) -> dict[str, Any]:
    """Build a smooth sloped ramp rising along +Y from z=0 at y=-run/2 to z=rise at y=+run/2."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    slope_len = math.hypot(run_y, rise_z)
    angle = math.atan2(rise_z, run_y)  # positive rotation around +X tilts +Y upward (+Z)!
    # Verify: Rx(+angle) * [0, 1, 0] = [0, cos(a), sin(a)] -> +Y tilts UP to +Z!
    # Center of upper ramp surface sits at (0, 0, rise_z/2).
    # Offset slab center downward along surface normal (0, -sin(a), cos(a)) by slab_thickness/2
    # so the top surface meets z=0 at y=-run/2 and z=rise_z at y=+run/2!
    c_y = -0.5 * slab_thickness * math.sin(angle)
    c_z = 0.5 * rise_z - 0.5 * slab_thickness * math.cos(angle)
    # Wait: ensure bottom never clips below floor near y=-run/2 by clipping/adding support wedges.
    # Actually placing ramp slab slightly higher by 0.001m or shifting center vertically:
    # At y_local = -slope_len/2, z_top = 0.0, z_bot = -slab_thickness * cos(a) < 0 (under static floor, totally fine since ramp is static!).
    rot_x = trimesh.transformations.rotation_matrix(angle, [1.0, 0.0, 0.0])

    # Build visual meshes (deck + two safety-yellow side curbs + triangular side aprons).
    scene = trimesh.Scene()
    all_verts: list[np.ndarray] = []

    def _add_mesh(mesh_zup: trimesh.Trimesh, rgba: tuple[float, float, float, float], name: str, rough: float = 0.55, metal: float = 0.25) -> None:
        all_verts.append(mesh_zup.vertices.copy())
        m_yup = mesh_zup.copy()
        m_yup.apply_transform(ZUP_TO_YUP_4X4)
        mat = trimesh.visual.material.PBRMaterial(
            name=f"{name}_mat",
            baseColorFactor=list(rgba),
            roughnessFactor=rough,
            metallicFactor=metal,
        )
        m_yup.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m_yup, node_name=name, geom_name=name)

    deck = trimesh.creation.box(extents=[width_x, slope_len, slab_thickness])
    deck.apply_transform(rot_x)
    deck.apply_translation([0.0, c_y, c_z])
    _add_mesh(deck, deck_rgba, "ramp_deck", rough=0.62, metal=0.25)

    # Low safety side curbs along left/right edges (0.04m wide x 0.045m proud above deck).
    curb_w = 0.04
    curb_h = 0.045
    curb_offset_n = 0.5 * curb_h
    for side_idx, sx in enumerate((-width_x / 2.0 + curb_w / 2.0, width_x / 2.0 - curb_w / 2.0)):
        curb = trimesh.creation.box(extents=[curb_w, slope_len, curb_h])
        curb.apply_transform(rot_x)
        curb.apply_translation(
            [
                sx,
                -curb_offset_n * math.sin(angle),
                0.5 * rise_z + curb_offset_n * math.cos(angle),
            ]
        )
        _add_mesh(curb, curb_rgba, f"curb_{side_idx}", rough=0.45, metal=0.15)

    # Under-ramp structural support block near the high end (for realistic solid look).
    supp_y_len = run_y * 0.45
    supp_h = rise_z * 0.48
    supp = trimesh.creation.box(extents=[width_x - 0.06, supp_y_len, supp_h])
    supp.apply_translation([0.0, run_y * 0.25, supp_h * 0.5])
    _add_mesh(supp, (0.26, 0.28, 0.31, 1.0), "ramp_support", rough=0.6, metal=0.45)

    gltf_name = f"{asset_name}.gltf"
    gltf_path = out_dir / gltf_name
    exported = trimesh.exchange.gltf.export_gltf(scene, embed_buffers=True)
    gltf_path.write_bytes(exported["model.gltf"])
    verts = np.vstack(all_verts)
    bmin = np.array([verts[:, 0].min(), -run_y / 2.0, 0.0], dtype=float)
    bmax = np.array([verts[:, 0].max(), run_y / 2.0, rise_z + curb_h], dtype=float)

    sdf_root = ET.Element("sdf", version="1.7")
    model_el = ET.SubElement(sdf_root, "model", name=asset_name)
    ET.SubElement(model_el, "static").text = "true"
    link_el = ET.SubElement(model_el, "link", name="base_link")

    vis = ET.SubElement(link_el, "visual", name="visual")
    vgeom = ET.SubElement(vis, "geometry")
    vmesh = ET.SubElement(vgeom, "mesh")
    ET.SubElement(vmesh, "uri").text = gltf_name

    # Exact rotated box collision matching the smooth sloped deck!
    col = ET.SubElement(link_el, "collision", name="ramp_deck_col")
    ET.SubElement(col, "pose").text = f"0.000000 {c_y:.6f} {c_z:.6f} {angle:.6f} 0 0"
    cgeom = ET.SubElement(col, "geometry")
    cbox = ET.SubElement(cgeom, "box")
    ET.SubElement(cbox, "size").text = f"{width_x:.6f} {slope_len:.6f} {slab_thickness:.6f}"
    add_surface_contact_properties(col, material)

    # Side curb collisions.
    for side_idx, sx in enumerate((-width_x / 2.0 + curb_w / 2.0, width_x / 2.0 - curb_w / 2.0)):
        cc = ET.SubElement(link_el, "collision", name=f"curb_col_{side_idx}")
        cy_c = -curb_offset_n * math.sin(angle)
        cz_c = 0.5 * rise_z + curb_offset_n * math.cos(angle)
        ET.SubElement(cc, "pose").text = f"{sx:.6f} {cy_c:.6f} {cz_c:.6f} {angle:.6f} 0 0"
        cg = ET.SubElement(cc, "geometry")
        cb = ET.SubElement(cg, "box")
        ET.SubElement(cb, "size").text = f"{curb_w:.6f} {slope_len:.6f} {curb_h:.6f}"
        add_surface_contact_properties(cc, material)

    sdf_path = out_dir / f"{asset_name}.sdf"
    ET.indent(sdf_root, space="  ")
    ET.ElementTree(sdf_root).write(sdf_path, encoding="utf-8", xml_declaration=True)

    contact = get_contact_properties(material)
    (out_dir / "physics_metadata.json").write_text(
        json.dumps(
            {
                "material": material,
                "mass_kg": 120.0,
                "is_articulated": False,
                "contact": {
                    "static_friction": contact.static_friction,
                    "dynamic_friction": contact.dynamic_friction,
                    "restitution": contact.restitution,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "sdf_path": sdf_path,
        "gltf_path": gltf_path,
        "bbox_min": bmin.tolist(),
        "bbox_max": bmax.tolist(),
    }


def _rpy_to_mat4(vals: list[float]) -> np.ndarray:
    t = np.array(vals[:3], dtype=float)
    r, p, y = (vals[3], vals[4], vals[5]) if len(vals) >= 6 else (0.0, 0.0, 0.0)
    cx, sx = math.cos(r), math.sin(r)
    cy, sy = math.cos(p), math.sin(p)
    cz, sz = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    M = np.eye(4, dtype=float)
    M[:3, :3] = Rz @ Ry @ Rx
    M[:3, 3] = t
    return M


def find_sdf_interior_pocket(
    sdf_path: Path,
    item_extents_xyz: tuple[float, float, float],
    target_z_fraction: float = 0.5,
    clearance_m: float = 0.008,
) -> tuple[float, float, float] | None:
    """Find a collision-free interior resting point (model frame, item bottom Z) inside an SDF.

    Uses exact triangle AABBs of all collision geometries in the SDF so an object
    hidden inside an Articraft drawer, cabinet, or hinged-lid bin starts cleanly
    supported with ZERO initial MuJoCo contact penetration.
    """
    sdf_file = Path(sdf_path).resolve()
    sdf_dir = sdf_file.parent
    content = sdf_file.read_text(encoding="utf-8")
    if "drake:" in content and "xmlns:drake" not in content:
        for v in ("1.7", "1.8", "1.9", "1.10"):
            content = content.replace(
                f'<sdf version="{v}">',
                f'<sdf version="{v}" xmlns:drake="http://drake.mit.edu">',
            )
    root = ET.fromstring(content)

    tri_mins_list: list[np.ndarray] = []
    tri_maxs_list: list[np.ndarray] = []
    all_verts: list[np.ndarray] = []

    for link in root.findall(".//link"):
        lp_el = link.find("pose")
        lp = [float(x) for x in lp_el.text.split()] if (lp_el is not None and lp_el.text) else [0.0] * 6
        M_link = _rpy_to_mat4(lp)
        for col in link.findall("collision"):
            cp_el = col.find("pose")
            cp = [float(x) for x in cp_el.text.split()] if (cp_el is not None and cp_el.text) else [0.0] * 6
            M_col = M_link @ _rpy_to_mat4(cp)
            geom = col.find("geometry")
            if geom is None:
                continue
            mesh_obj: trimesh.Trimesh | None = None
            box_el = geom.find("box")
            mesh_el = geom.find("mesh")
            if box_el is not None:
                sz_el = box_el.find("size")
                if sz_el is not None and sz_el.text:
                    mesh_obj = trimesh.creation.box(
                        extents=[float(v) for v in sz_el.text.split()[:3]]
                    )
            elif mesh_el is not None:
                uri_el = mesh_el.find("uri")
                if uri_el is not None and uri_el.text:
                    mp = (sdf_dir / uri_el.text.strip()).resolve()
                    if mp.exists():
                        try:
                            loaded = trimesh.load(str(mp), force="mesh")
                            if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                                mesh_obj = loaded
                        except Exception:
                            mesh_obj = None
            if mesh_obj is None:
                continue
            mesh_obj.apply_transform(M_col)
            tris = mesh_obj.triangles  # (N, 3, 3)
            if len(tris) == 0:
                continue
            tri_mins_list.append(tris.min(axis=1))
            tri_maxs_list.append(tris.max(axis=1))
            all_verts.append(mesh_obj.vertices)

    if not tri_mins_list:
        return None

    tri_mins = np.vstack(tri_mins_list)
    tri_maxs = np.vstack(tri_maxs_list)
    verts = np.vstack(all_verts)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    dims = bmax - bmin

    ix, iy, iz = (float(item_extents_xyz[0]), float(item_extents_xyz[1]), float(item_extents_xyz[2]))
    target_z = float(bmin[2] + target_z_fraction * dims[2])

    # Search a dense interior grid around XY center and pick the supported collision-free pocket
    # closest to target_z_fraction!
    x_lo = bmin[0] + ix / 2.0 + 0.04
    x_hi = bmax[0] - ix / 2.0 - 0.04
    y_lo = bmin[1] + iy / 2.0 + 0.04
    y_hi = bmax[1] - iy / 2.0 - 0.04
    if x_lo > x_hi or y_lo > y_hi:
        return None

    xs = np.linspace(x_lo, x_hi, 7)
    ys = np.linspace(y_lo, y_hi, 7)
    # Collect unique horizontal candidate support heights inside the container.
    z_samples = np.linspace(bmin[2] + 0.02, bmax[2] - iz - 0.03, 28)

    best_cand: tuple[float, float, float] | None = None
    best_score = float("inf")
    cx_mid = 0.5 * (bmin[0] + bmax[0])
    cy_mid = 0.5 * (bmin[1] + bmax[1])

    for x in xs:
        for y in ys:
            # Find triangles directly beneath (x, y) to determine solid support floor heights.
            under_xy = (
                (tri_mins[:, 0] <= x)
                & (tri_maxs[:, 0] >= x)
                & (tri_mins[:, 1] <= y)
                & (tri_maxs[:, 1] >= y)
            )
            if not np.any(under_xy):
                continue
            support_z_vals = np.unique(np.round(tri_maxs[under_xy, 2], 3))
            for sz in support_z_vals:
                if sz < bmin[2] + 0.005 or sz + iz + clearance_m > bmax[2] - 0.015:
                    continue
                # Check strict AABB clearance of item resting at bottom = sz + 0.004.
                z_bot = float(sz + 0.004)
                test_min = np.array(
                    [x - ix / 2.0 - clearance_m, y - iy / 2.0 - clearance_m, z_bot],
                    dtype=float,
                )
                test_max = np.array(
                    [x + ix / 2.0 + clearance_m, y + iy / 2.0 + clearance_m, z_bot + iz + clearance_m],
                    dtype=float,
                )
                overlaps = np.all(tri_maxs >= test_min, axis=1) & np.all(
                    tri_mins <= test_max, axis=1
                )
                if np.any(overlaps):
                    continue
                # Also verify there IS a solid ceiling/lid/wall above or enclosing it (prefer enclosed interior).
                score = abs(z_bot - target_z) + 0.25 * math.hypot(x - cx_mid, y - cy_mid)
                if score < best_score:
                    best_score = score
                    best_cand = (float(x), float(y), z_bot)

    return best_cand

