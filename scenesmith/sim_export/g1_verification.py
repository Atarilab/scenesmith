"""Unitree G1 humanoid preview scene builder and standing/platform MuJoCo verifier.

Generates an optional ``mujoco/scene_with_g1.xml`` alongside the environment-only
``mujoco/scene.xml`` using the local Unitree G1 STL assets and standing actuator
controller, then runs a 1.5s standing stability check on the floor spawn and on
each designated climbable platform (step-stool, ladder tread, stair treads,
mezzanine deck).
"""

from __future__ import annotations

import copy
import json
import logging
import math
import subprocess
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any

from scenesmith.sim_export.runner import resolve_mujoco_python

console_logger = logging.getLogger(__name__)

DEFAULT_G1_TEMPLATE_XML = Path(
    "/home/ilyass/workspace/scenesmith/outputs/2026-12-07/"
    "15-53-00-compact-logistics-rooms/rack_replenishment/scene.xml"
)
DEFAULT_G1_ASSETS_DIR = Path(
    "/home/ilyass/workspace/scenesmith/outputs/2026-12-07/"
    "15-53-00-compact-logistics-rooms/shared/robot/assets"
)
# Pelvis nominal standing height above supporting floor/platform surface (meters).
G1_PELVIS_STAND_HEIGHT_M = 0.76907206


def _yaw_to_quat_wxyz(yaw_rad: float) -> list[float]:
    half = 0.5 * float(yaw_rad)
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _extract_g1_components(
    template_xml: Path = DEFAULT_G1_TEMPLATE_XML,
    assets_dir: Path = DEFAULT_G1_ASSETS_DIR,
) -> dict[str, Any]:
    """Extract Unitree G1 default class, meshes, pelvis subtree, actuators, and rest pose."""
    if not template_xml.exists():
        raise FileNotFoundError(f"Unitree G1 template XML not found: {template_xml}")
    if not assets_dir.exists():
        raise FileNotFoundError(f"Unitree G1 assets dir not found: {assets_dir}")

    tree = ET.parse(template_xml)
    root = tree.getroot()

    # 1. Extract <default class="g1">.
    g1_default = None
    for d in root.findall("./default/default"):
        if d.get("class") == "g1":
            g1_default = copy.deepcopy(d)
            break

    # 2. Extract G1 <material> and <mesh> assets, rebasing file paths to absolute STL paths.
    g1_materials: list[ET.Element] = []
    g1_meshes: list[ET.Element] = []
    asset_el = root.find("asset")
    if asset_el is not None:
        for mat in asset_el.findall("material"):
            if mat.get("name") in ("black", "metal"):
                mcopy = copy.deepcopy(mat)
                mcopy.set("name", f"g1_{mat.get('name')}")
                g1_materials.append(mcopy)
        for mesh in asset_el.findall("mesh"):
            fattr = mesh.get("file", "")
            if "robot/assets/" in fattr or fattr.lower().endswith(".stl"):
                stl_name = Path(fattr).name
                abs_stl = (assets_dir / stl_name).resolve()
                if abs_stl.exists():
                    mc = copy.deepcopy(mesh)
                    mc.set("file", str(abs_stl))
                    g1_meshes.append(mc)

    # Rewrite visual material names inside g1_default and pelvis body to avoid clashes.
    if g1_default is not None:
        for geom in g1_default.iter("geom"):
            if geom.get("material") in ("black", "metal"):
                geom.set("material", f"g1_{geom.get('material')}")

    # 3. Extract <body name="pelvis"> subtree.
    pelvis_body = None
    wb = root.find("worldbody")
    if wb is not None:
        for b in wb.findall("body"):
            if b.get("name") == "pelvis":
                pelvis_body = copy.deepcopy(b)
                break
    if pelvis_body is None:
        raise RuntimeError(f"No <body name='pelvis'> found in {template_xml}")
    for geom in pelvis_body.iter("geom"):
        if geom.get("material") in ("black", "metal"):
            geom.set("material", f"g1_{geom.get('material')}")

    # 4. Extract <actuator> block and standing joint vector from first keyframe.
    actuator_el = copy.deepcopy(root.find("actuator"))
    g1_joint_qpos = ["0.0"] * 43
    g1_ctrl = ["0.0"] * 43
    kf = root.find("./keyframe/key")
    if kf is not None:
        qvals = kf.get("qpos", "").split()
        cvals = kf.get("ctrl", "").split()
        if len(qvals) >= 50:
            g1_joint_qpos = qvals[7:50]
        if len(cvals) >= 43:
            g1_ctrl = cvals[:43]

    return {
        "default": g1_default,
        "materials": g1_materials,
        "meshes": g1_meshes,
        "pelvis": pelvis_body,
        "actuator": actuator_el,
        "joint_qpos": g1_joint_qpos,
        "ctrl": g1_ctrl,
    }


def build_scene_with_g1(
    env_scene_xml: Path,
    output_xml_path: Path,
    start_pose_xy_yaw: tuple[float, float, float],
    standing_platforms: list[dict[str, Any]] | None = None,
    template_xml: Path = DEFAULT_G1_TEMPLATE_XML,
    assets_dir: Path = DEFAULT_G1_ASSETS_DIR,
) -> Path:
    """Merge Unitree G1 + floor & platform standing keyframes into a scene MJCF."""
    env_xml = Path(env_scene_xml).resolve()
    out_xml = Path(output_xml_path).resolve()
    g1 = _extract_g1_components(template_xml=template_xml, assets_dir=assets_dir)

    tree = ET.parse(env_xml)
    root = tree.getroot()

    # Merge <default class="g1">.
    def_el = root.find("default")
    if def_el is None:
        def_el = ET.Element("default")
        root.insert(0, def_el)
    if g1["default"] is not None:
        def_el.append(g1["default"])

    # Merge G1 assets into <asset>.
    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    existing_mesh_names = {
        m.get("name") or Path(m.get("file", "")).stem for m in asset_el.findall("mesh")
    }
    existing_mat_names = {m.get("name") for m in asset_el.findall("material")}
    for mat in g1["materials"]:
        if mat.get("name") not in existing_mat_names:
            asset_el.append(mat)
    for mesh in g1["meshes"]:
        mname = mesh.get("name") or Path(mesh.get("file", "")).stem
        if mname not in existing_mesh_names:
            asset_el.append(mesh)

    # Insert pelvis body FIRST inside <worldbody> so G1 qpos occupies indices [0:50]
    # cleanly (7 freejoint + 43 articulated joints), followed by existing scene qpos!
    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError(f"No <worldbody> in {env_xml}")

    sx, sy, syaw = start_pose_xy_yaw
    quat = _yaw_to_quat_wxyz(syaw)
    pelvis = g1["pelvis"]
    pelvis.set("pos", f"{sx:.5f} {sy:.5f} {G1_PELVIS_STAND_HEIGHT_M:.6f}")
    pelvis.set("quat", f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}")
    wb.insert(0, pelvis)

    # Merge <actuator>.
    if g1["actuator"] is not None:
        existing_act = root.find("actuator")
        if existing_act is None:
            root.append(g1["actuator"])
        else:
            for child in list(g1["actuator"]):
                existing_act.append(child)

    # Write intermediate XML first so we can query exact env qpos size if needed,
    # then append clean standing keyframes in MuJoCo.
    ET.indent(root, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)

    # Attach exact-length keyframes (floor_start + each non-repositioning platform)
    # using MuJoCo's exact nq so keyframe sizes always match 100%.
    py = resolve_mujoco_python()
    if py is not None:
        platforms_json = json.dumps(standing_platforms or [])
        kf_script = (
            "import json, math, xml.etree.ElementTree as ET, mujoco\n"
            f"xml_path = {str(out_xml)!r}\n"
            "m = mujoco.MjModel.from_xml_path(xml_path)\n"
            "d = mujoco.MjData(m)\n"
            "mujoco.mj_forward(m, d)\n"
            f"g1_jq = [float(x) for x in {g1['joint_qpos']!r}]\n"
            f"g1_ctrl = [float(x) for x in {g1['ctrl']!r}]\n"
            "base_qpos = list(d.qpos)\n"
            "base_qpos[7:50] = g1_jq\n"
            "tree = ET.parse(xml_path)\n"
            "root = tree.getroot()\n"
            "kf_el = root.find('keyframe')\n"
            "if kf_el is None:\n"
            "    kf_el = ET.SubElement(root, 'keyframe')\n"
            "else:\n"
            "    kf_el.clear()\n"
            "def add_key(name, x, y, z, yaw):\n"
            "    q = list(base_qpos)\n"
            "    q[0], q[1], q[2] = x, y, z\n"
            "    q[3], q[4], q[5], q[6] = math.cos(0.5*yaw), 0.0, 0.0, math.sin(0.5*yaw)\n"
            "    k = ET.SubElement(kf_el, 'key', name=name)\n"
            "    k.set('qpos', ' '.join(f'{v:.6g}' for v in q))\n"
            "    k.set('ctrl', ' '.join(f'{v:.6g}' for v in g1_ctrl))\n"
            f"add_key('floor_start', {float(sx)!r}, {float(sy)!r}, {G1_PELVIS_STAND_HEIGHT_M!r}, {float(syaw)!r})\n"
            f"for p in json.loads({platforms_json!r}):\n"
            "    if p.get('requires_repositioning'):\n"
            "        continue\n"
            "    px, py_ = float(p['center_xy'][0]), float(p['center_xy'][1])\n"
            f"    pz = float(p['top_z_m']) + {G1_PELVIS_STAND_HEIGHT_M!r}\n"
            "    pyaw = float(p.get('stand_yaw_rad', 0.0))\n"
            "    add_key(str(p['platform_id']), px, py_, pz, pyaw)\n"
            "ET.indent(root, space='  ')\n"
            "tree.write(xml_path, encoding='utf-8', xml_declaration=True)\n"
        )
        proc = subprocess.run(
            [str(py), "-c", kf_script],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            console_logger.warning(
                f"Could not attach G1 keyframes to {out_xml}: {proc.stderr}"
            )

    return out_xml


def verify_g1_standing_in_mujoco(
    scene_with_g1_xml: Path,
    duration_s: float = 1.5,
) -> dict[str, Any]:
    """Verify Unitree G1 stands stably across every keyframe in ``scene_with_g1.xml``."""
    py = resolve_mujoco_python()
    if py is None:
        return {"passed": False, "error": "MuJoCo python not found"}

    script = (
        "import json, math, numpy as np, mujoco\n"
        f"m = mujoco.MjModel.from_xml_path({str(Path(scene_with_g1_xml).resolve())!r})\n"
        "d = mujoco.MjData(m)\n"
        "pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')\n"
        f"steps = max(1, int(round({float(duration_s)!r} / max(m.opt.timestep, 1e-4))))\n"
        "results = {}\n"
        "all_ok = True\n"
        "for k in range(m.nkey):\n"
        "    kname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) or f'key_{k}'\n"
        "    mujoco.mj_resetDataKeyframe(m, d, k)\n"
        "    mujoco.mj_forward(m, d)\n"
        "    z0 = float(d.xpos[pelvis_id, 2])\n"
        "    nan_hit = False\n"
        "    for _ in range(steps):\n"
        "        mujoco.mj_step(m, d)\n"
        "        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():\n"
        "            nan_hit = True\n"
        "            break\n"
        "    z1 = float(d.xpos[pelvis_id, 2])\n"
        "    rot = d.xmat[pelvis_id].reshape(3, 3)\n"
        "    tilt_deg = float(math.degrees(math.acos(np.clip(rot[2, 2], -1.0, 1.0))))\n"
        "    # Check foot-bearing contacts.\n"
        "    feet = set()\n"
        "    for ci in range(d.ncon):\n"
        "        c = d.contact[ci]\n"
        "        for gid in (c.geom1, c.geom2):\n"
        "            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ''\n"
        "            if 'ankle_roll' in bname:\n"
        "                feet.add(bname)\n"
        "    ok = (not nan_hit) and abs(z1 - z0) < 0.12 and tilt_deg < 20.0 and len(feet) >= 2\n"
        "    if not ok:\n"
        "        all_ok = False\n"
        "    results[kname] = {\n"
        "        'passed': ok,\n"
        "        'nan_hit': nan_hit,\n"
        "        'pelvis_z_start_m': round(z0, 4),\n"
        "        'pelvis_z_end_m': round(z1, 4),\n"
        "        'tilt_deg': round(tilt_deg, 2),\n"
        "        'supported_feet': sorted(feet),\n"
        "    }\n"
        "print(json.dumps({'passed': all_ok, 'keyframes': results}))\n"
    )
    proc = subprocess.run(
        [str(py), "-c", script],
        capture_output=True,
        text=True,
        timeout=120.0,
        check=False,
    )
    if proc.returncode != 0:
        return {"passed": False, "error": proc.stderr.strip() or proc.stdout.strip()}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"passed": False, "error": f"Failed to parse G1 check output: {exc}"}
