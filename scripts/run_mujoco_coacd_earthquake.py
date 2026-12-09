"""Replace warehouse cargo colliders with CoACD meshes and replay a ground-motion CSV.

Use a Python environment with mujoco, coacd, numpy, trimesh, scipy, and rtree.
The source is an existing warehouse shake directory containing warehouse_shake.xml
and ground_motion.csv. Carton assets are the SceneSmith SDF directories used in
the Blender scene, ordered by directory name. Keep the four generated carton
variants together when passing --carton-assets.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import coacd
import mujoco as mj
import numpy as np
import trimesh


G0 = 9.81
Z_UP_FROM_GLTF = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
SHAPES_FILE = "geometry.json"
FPS = 30


def vector(values) -> str:
    return " ".join(f"{float(value):.16g}" for value in values)


def read_vector(element, attribute: str, default: str = "0 0 0") -> np.ndarray:
    return np.fromstring(element.get(attribute, default), sep=" ")


def write_model(tree: ET.ElementTree, path: Path) -> None:
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def signed_distance(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            trimesh.proximity.signed_distance(mesh, points[i : i + 256])
            for i in range(0, len(points), 256)
        ]
    )


def hull_sample(mesh: trimesh.Trimesh) -> np.ndarray:
    # Include vertices, edge midpoints, face centers, and deterministic area samples.
    return np.vstack(
        (
            mesh.vertices,
            mesh.vertices[mesh.edges_unique].mean(axis=1),
            mesh.triangles_center,
            trimesh.sample.sample_surface(mesh, 256, seed=18)[0],
        )
    )


def import_cartons(assets: Path, dimensions, out: Path, tolerance: float):
    """Import existing CoACD parts in the same centered axes as their visual mesh."""
    variants = []
    paths = sorted(assets.glob("shipping_carton_*/shipping_carton.gltf"))
    if len(paths) != len(dimensions):
        raise ValueError(
            f"Expected {len(dimensions)} carton assets, found {len(paths)}."
        )
    for path in paths:
        ordinal = len(variants)
        extent_cap = dimensions[ordinal]
        visual = trimesh.load(path, force="mesh")
        visual.visual = trimesh.visual.ColorVisuals()
        visual.merge_vertices(merge_tex=True, merge_norm=True)
        visual.apply_transform(
            np.block(
                [
                    [Z_UP_FROM_GLTF, np.zeros((3, 1))],
                    [np.zeros((1, 3)), np.ones((1, 1))],
                ]
            )
        )
        if not visual.is_watertight or not visual.is_volume:
            raise ValueError(
                f"Carton source {path} needs a closed, consistently wound mesh."
            )
        center, extent = visual.bounds.mean(axis=0), visual.extents.copy()
        visual.vertices = (visual.vertices - center) / extent * extent_cap
        visual_path = out / f"carton_v{ordinal}_visual.obj"
        displayed = visual.copy()
        displayed.vertices /= extent_cap
        displayed.export(visual_path)
        pieces = sorted(
            path.parent.glob("shipping_carton_collision_*.obj"),
            key=lambda piece: int(piece.stem.rsplit("_", 1)[-1]),
        )
        if not pieces:
            raise FileNotFoundError(f"No SceneSmith CoACD OBJ parts next to {path}")

        files = []
        outside_max = 0.0
        largest_inset = 0.0
        for part_id, source in enumerate(pieces):
            part = trimesh.load(source, force="mesh")
            part.vertices = (part.vertices - center) / extent * extent_cap
            part = part.convex_hull
            centroid = part.center_mass.copy()
            original = part.vertices.copy()
            observed_outside = np.inf
            hull_extents = part.extents.copy()
            # Keep the collision skin conservatively inside the source where
            # possible, with a guard band for finite surface sampling.
            skin_inset = 0.65 * tolerance
            keep_below = 0.60 * tolerance
            for inset in (
                0,
                0.0003,
                0.00065,
                0.0011,
                0.0017,
                0.0024,
                0.0032,
                0.004,
                0.005,
            ):
                axis_scale = np.maximum(
                    0.35, 1 - 2 * (skin_inset + inset) / hull_extents
                )
                part.vertices = centroid + axis_scale * (original - centroid)
                observed_outside = max(
                    0.0, -signed_distance(visual, hull_sample(part)).min()
                )
                if observed_outside <= keep_below:
                    break
            if observed_outside > keep_below:
                raise ValueError(
                    f"{source.name} exceeds the {1000*keep_below:g} mm preflight tolerance "
                    f"after inset ({1000*observed_outside:.2f} mm outside)."
                )
            outside_max = max(outside_max, observed_outside)
            largest_inset = max(
                largest_inset, np.linalg.norm(part.vertices - original, axis=1).max()
            )
            part.vertices /= extent_cap
            destination = out / f"carton_v{ordinal}_hull_{part_id:02d}.obj"
            part.export(destination)
            files.append(destination)

        variants.append(
            dict(
                surface=visual,
                extent_cap=extent_cap,
                display=visual_path,
                pieces=files,
                asset=path.parent.name,
                max_outside_mm=round(1000 * outside_max, 3),
                max_inset_mm=round(1000 * largest_inset, 3),
            )
        )
        print(f"Imported {len(files)} CoACD parts from {path.parent.name}", flush=True)

    return variants


def convex_component(unit: trimesh.Trimesh, path: Path) -> Path:
    """Validate an authored convex part against its CoACD result."""
    parts = coacd.run_coacd(
        coacd.Mesh(unit.vertices, unit.faces),
        threshold=0.05,
        max_convex_hull=1,
        preprocess_mode="off",
        resolution=1000,
        mcts_nodes=8,
        mcts_iterations=12,
        merge=False,
        extrude=False,
        seed=19,
    )
    if len(parts) != 1:
        raise ValueError(f"{path.name} should yield one CoACD part.")
    hull = trimesh.Trimesh(*parts[0]).convex_hull
    if not (
        np.allclose(hull.bounds, unit.bounds, rtol=0, atol=1e-7)
        and abs(hull.volume - unit.volume) < 1e-7
    ):
        raise ValueError(f"The CoACD hull changed the envelope of {path.name}.")
    hull.export(path)
    return path


def relink_assets(tree, source: Path, output: Path) -> None:
    compiler = tree.find("compiler")
    asset_root = source / compiler.attrib.pop("assetdir", "")
    for tag in ("mesh", "texture", "hfield", "skin"):
        directory = compiler.attrib.pop(f"{tag}dir", None)
        for asset in tree.findall(f"./asset/{tag}"):
            filename = asset.get("file")
            if filename:
                path = (asset_root / (directory or "") / filename).resolve(strict=True)
                asset.set("file", os.path.relpath(path, output))


def prepare_keyframe(root, old):
    """Correct the overlapping shelf placement and redundant G1 hand proxies."""
    world = root.find("worldbody")
    key = root.find("./keyframe/key[@name='workcell_start']")
    qpos, ctrl = old.key_qpos[0].copy(), old.key_ctrl[0].copy()
    shelf_carton = world.find("body[@name='Flow_F-03_L1_2-1']")
    location = read_vector(shelf_carton, "pos")
    location[1] += 0.4
    shelf_carton.set("pos", vector(location))
    free = old.joint("Flow_F-03_L1_2-1_free")
    qpos[free.qposadr.item() + 1] += 0.4

    for side, sign in (("left", 1), ("right", -1)):
        wrist = world.find(f".//body[@name='{side}_wrist_yaw_link']")
        proxy = wrist.find(f"geom[@name='{side}_hand_collision']")
        # The palm and articulated fingers already have their own collision meshes.
        wrist.remove(proxy)
        joint = old.joint(f"{side}_shoulder_roll_joint")
        qpos[joint.qposadr.item()] += sign * 0.16
        ctrl[old.actuator(f"{side}_shoulder_roll_joint").id] = qpos[
            joint.qposadr.item()
        ]
    key.set("qpos", vector(qpos))
    key.set("ctrl", vector(ctrl))
    return qpos, ctrl


def restore_tote_openings(body):
    """Match the end grip cutouts built in the warehouse Blender scene."""
    for side in tuple(
        geom for geom in body.findall("geom") if geom.get("name").endswith(("_3", "_4"))
    ):
        cx, _, _ = read_vector(side, "pos")
        name = side.get("name")
        body.remove(side)
        pieces = (
            ("lower", (cx, 0, -0.027), (0.017, 0.332, 0.192)),
            ("left_grip", (cx, -0.122, 0.099), (0.017, 0.094, 0.052)),
            ("right_grip", (cx, 0.122, 0.099), (0.017, 0.094, 0.052)),
            ("grip_bar", (cx, 0, 0.114), (0.025, 0.385, 0.020)),
        )
        for role, pos, size in pieces:
            attrs = dict(side.attrib)
            attrs.update(
                name=f"{name}_{role}", pos=vector(pos), size=vector(np.array(size) / 2)
            )
            ET.SubElement(body, "geom", attrs)


def build_model(
    source: Path, workcell: Path, output: Path, assets: Path, tolerance: float
):
    model_path = source / "warehouse_shake.xml"
    old = mj.MjModel.from_xml_path(str(model_path))
    tree = ET.parse(model_path)
    root = tree.getroot()
    relink_assets(root, source, output)
    expected_qpos, expected_ctrl = prepare_keyframe(root, old)
    world = root.find("worldbody")
    asset = root.find("asset")
    geometry = json.loads((workcell / SHAPES_FILE).read_text())
    cases = geometry["cases"]
    dimensions = np.array(
        [
            np.max(
                [
                    box["size"]
                    for box in cases
                    if box["movable"] and box["variant"] == i
                ],
                axis=0,
            )
            for i in range(4)
        ]
    )
    mesh_dir = output / "collision_meshes"
    mesh_dir.mkdir(exist_ok=True)
    variants = import_cartons(assets, dimensions, mesh_dir, tolerance)
    box_path = convex_component(
        trimesh.creation.box(extents=(1, 1, 1)), mesh_dir / "planar_component_coacd.obj"
    )
    mesh_assets = {}
    colliders, roles = {}, {}

    def mesh_asset(path, scale):
        key = (path, tuple(scale))
        if key not in mesh_assets:
            name = f"warehouse_mesh_{len(mesh_assets):03d}"
            ET.SubElement(
                asset,
                "mesh",
                name=name,
                file=os.path.relpath(path, output),
                scale=vector(scale),
            )
            mesh_assets[key] = name
        return mesh_assets[key]

    # Install each visible roller as its own collider. Remove flat proxy surfaces
    # that would collide with fingers or objects in the real spaces between rollers.
    for index, solid in enumerate(geometry["solids"]):
        label = solid["name"]
        if label not in {
            "Collision deck beneath steel rollers",
            "Carton-flow collision surface",
            "Free turning steel roller",
            "Galvanized carton-flow wheel",
        }:
            continue
        fixture = world.find(f"geom[@name='fixture_{index}']")
        if "collision" in label.lower():
            world.remove(fixture)
            continue
        # These fixtures are already convex cylinders. Activating their exact
        # authored shapes preserves the gaps and avoids approximating the radius.
        attrs = dict(fixture.attrib)
        attrs.update(
            name=f"roller_{index}_contact",
            group="4",
            rgba="0 0 0 0",
            contype="1",
            conaffinity="1",
            margin="0",
            gap="0",
            friction="0.8 0.008 0.0002",
            condim="4",
        )
        ET.SubElement(world, "geom", attrs)

    for body in world.findall("body"):
        name = body.get("name")
        if body.find("freejoint") is None or name == "pelvis":
            continue
        old_id = old.body(name).id
        if body.find("inertial") is not None:
            raise ValueError(f"Expected geom-derived inertial data for {name}.")
        # Transfer the compiled inertial properties exactly so hull mass cannot count twice.
        ET.SubElement(
            body,
            "inertial",
            pos=vector(old.body_ipos[old_id]),
            quat=vector(old.body_iquat[old_id]),
            mass=str(old.body_mass[old_id]),
            diaginertia=vector(old.body_inertia[old_id]),
        )
        roles[name] = (
            "pallet"
            if "_pallet_load_" in name or name.startswith("reserve_deck_pallet_")
            else ("tote" if "tote" in name else "carton")
        )
        if roles[name] == "tote":
            restore_tote_openings(body)
        for geom in body.findall("geom"):
            if geom.get("type") != "box":
                raise ValueError(f"Expected authored box geometry for {name}.")
            spec = dict(geom.attrib)
            geom_name = spec["name"]
            size = 2 * read_vector(geom, "size")
            case_index = re.fullmatch(r"carton_(\d+)", geom_name)
            variant_id = None
            if case_index and cases[int(case_index.group(1))]["movable"]:
                variant_id = cases[int(case_index.group(1))]["variant"]
                variant = variants[variant_id]
                if np.any(read_vector(geom, "pos") != 0) or any(
                    key in geom.attrib
                    for key in ("euler", "quat", "axisangle", "xyaxes", "zaxis")
                ):
                    raise ValueError(
                        f"Carton {geom_name} must be centered at the body origin."
                    )
                geom.attrib.pop("size")
                geom.attrib.update(
                    type="mesh", mesh=mesh_asset(variant["display"], size)
                )
                paths = variant["pieces"]
            else:
                paths = [box_path]
            geom.attrib.update(contype="0", conaffinity="0", group="2", mass="0")
            for part_index, part in enumerate(paths):
                collision_name = f"{geom_name}_coacd_{part_index:02d}"
                attributes = {
                    key: value for key, value in spec.items() if key != "size"
                }
                attributes.update(
                    name=collision_name,
                    type="mesh",
                    mesh=mesh_asset(part, size),
                    group="4",
                    rgba="0 0 0 0",
                    mass="0",
                    margin="0",
                    gap="0",
                )
                ET.SubElement(body, "geom", attributes)
                colliders[collision_name] = (variant_id, size)

    path = output / "warehouse_shake.xml"
    write_model(tree, path)
    new = mj.MjModel.from_xml_path(str(path))
    if (new.nq, new.nv, new.nu, new.nkey) != (old.nq, old.nv, old.nu, old.nkey):
        raise ValueError("The collision import changed the state or actuator layout.")
    if not (
        np.allclose(new.key_qpos[0], expected_qpos)
        and np.allclose(new.key_ctrl[0], expected_ctrl)
        and np.allclose(new.body_mass, old.body_mass)
        and np.allclose(new.body_inertia, old.body_inertia)
    ):
        raise ValueError(
            "The collision import changed initial states, controls, or inertia."
        )
    return new, tree, colliders, roles, variants


def check_voids(tree, output: Path, solids):
    """Probe the actual MuJoCo collision meshes across the modeled openings."""
    world = tree.find("worldbody")
    probe = ET.SubElement(world, "body", name="clearance_probe", mocap="true")
    for name, radius in (
        ("fork_probe", 0.024),
        ("grip_probe", 0.010),
        ("roller_probe", 0.006),
    ):
        ET.SubElement(
            probe,
            "geom",
            name=name,
            type="sphere",
            size=str(radius),
            contype="0",
            conaffinity="0",
        )
    with tempfile.NamedTemporaryFile(dir=output, suffix=".xml") as file:
        temporary = Path(file.name)
        write_model(tree, temporary)
        model = mj.MjModel.from_xml_path(str(temporary))
    world.remove(probe)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    results = {}

    def check(label, probe_name, positions, collision_ids):
        probe_id = model.geom(probe_name).id
        if not len(collision_ids):
            raise ValueError(f"No collider meshes to probe for {label}.")
        clearances = []
        for pos in positions:
            data.mocap_pos[0] = pos
            mj.mj_forward(model, data)
            clearances.extend(
                mj.mj_geomDistance(model, data, probe_id, int(g), 1.0, None)
                for g in collision_ids
            )
        minimum = min(clearances)
        if minimum <= 0:
            raise ValueError(f"Phantom collision in the open region of {label}.")
        results[label] = round(1000 * minimum, 3)

    for body_id in range(model.nbody):
        name = model.body(body_id).name
        if "tote" not in name and not name.startswith("input_pallet_load_"):
            continue
        ids = np.flatnonzero((model.geom_bodyid == body_id) & (model.geom_group == 4))
        origin, rotation = (
            data.xpos[body_id].copy(),
            data.xmat[body_id].reshape(3, 3).copy(),
        )
        if "tote" in name:
            check(name, "fork_probe", [origin + rotation @ [0, 0, 0.025]], ids)
            probes = [
                origin + rotation @ [x, 0, 0.085]
                for x in (-0.292, -0.264, 0.264, 0.292)
            ]
            check(name + "_grips", "grip_probe", probes, ids)
        else:
            probes = [
                origin + rotation @ [x, y, 0.071]
                for x in np.linspace(-0.68, 0.68, 15)
                for y in (-0.16, 0.16)
            ]
            check(name, "fork_probe", probes, ids)

    for label in ("Free turning steel roller", "Galvanized carton-flow wheel"):
        rollers = [(i, s) for i, s in enumerate(solids) if s["name"] == label]
        ids = [model.geom(f"roller_{i}_contact").id for i, _ in rollers[:2]]
        gap = np.mean([s["pos"] for _, s in rollers[:2]], axis=0)
        check(label + " gap", "roller_probe", [gap], ids)
    if len(results) != 11:
        raise ValueError(f"Expected 11 open-region checks, got {list(results)}.")
    return results


def simulate(model, time, acceleration, body_ids, *, record, settle, tolerance):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    initial = data.xpos[body_ids].copy()
    new_geom = np.asarray(model.geom_group == 4)
    visual_only = (model.geom_contype == 0) & (model.geom_conaffinity == 0)
    pelvis_id = model.body("pelvis").id
    body_positions, qpos, frames, pelvis, contacts = [], [], [], [], []
    settling = None
    worst_init_depth = 0.0
    active_contacts = 0

    def capture():
        frames.append(data.time)
        if record:
            qpos.append(data.qpos.copy())
            # Record actual contact witnesses for sampled-surface verification.
            eligible = (data.contact.efc_address >= 0) & np.any(
                new_geom[data.contact.geom], axis=1
            )
            contacts.append(
                (
                    data.contact.geom[eligible].copy(),
                    data.contact.pos[eligible].copy(),
                    data.contact.frame[eligible, :3].copy(),
                    data.contact.dist[eligible].copy(),
                    data.xpos[body_ids].copy(),
                    data.xmat[body_ids].reshape(-1, 3, 3).copy(),
                )
            )
        body_positions.append(data.xpos[body_ids].copy())
        pelvis.append(float(data.xpos[pelvis_id, 2]))

    capture()
    for i in range(len(time) - 1):
        model.opt.gravity[:] = np.array([0, 0, -G0]) - acceleration[i]
        mj.mj_step(model, data)
        active = data.contact.efc_address >= 0
        geoms = data.contact.geom[active]
        distances = data.contact.dist[active]
        using_hull = np.any(new_geom[geoms], axis=1)
        if np.any(np.any(visual_only[geoms], axis=1) & using_hull):
            raise ValueError("A visual-only geom entered the contact solver.")
        if np.any(distances[using_hull] > 1e-7):
            raise ValueError(
                "A separated CoACD hull contact entered the contact solver."
            )
        active_contacts += int(using_hull.sum())
        if i == 0 and len(distances):
            worst = int(distances.argmin())
            worst_init_depth = max(0.0, -distances[worst])
            if worst_init_depth > tolerance:
                names = [model.body(model.geom_bodyid[g]).name for g in geoms[worst]]
                raise ValueError(
                    f"Initial overlap is {1000*worst_init_depth:.2f} mm between {names}."
                )
        due = data.time + 1e-8 >= len(frames) / FPS
        if settling is None and data.time + 1e-8 >= settle:
            mj.mj_forward(model, data)
            settling = data.xpos[body_ids].copy()
        if due:
            mj.mj_forward(model, data)
            capture()

    model.opt.gravity[:] = [0, 0, -G0]
    if (
        settling is None
        or not np.isfinite(data.qpos).all()
        or any(w.number for w in data.warning)
    ):
        raise RuntimeError(
            "The simulation produced an incomplete or invalid trajectory."
        )
    return dict(
        t=np.asarray(frames),
        qpos=np.asarray(qpos),
        positions=np.asarray(body_positions),
        settled=settling,
        initial=initial,
        pelvis=np.asarray(pelvis),
        contacts=contacts,
        active_contacts=active_contacts,
        initial_overlap_mm=round(1000 * worst_init_depth, 3),
    )


def audit_contact_witnesses(result, model, ids, colliders, variants, tolerance):
    sources = {
        model.geom(name).id: (variant, tuple(size))
        for name, (variant, size) in colliders.items()
        if variant is not None
    }
    body_rows = {body_id: row for row, body_id in enumerate(ids)}
    points = {}
    for geoms, pos, normals, distance, xyz, rotation in result["contacts"]:
        for side in (0, 1):
            # MuJoCo's point is the midpoint between the two surface witnesses.
            witness = pos + (side - 0.5) * distance[:, None] * normals
            for geom_id, coordinates in zip(geoms[:, side], witness):
                source = sources.get(int(geom_id))
                if source is not None:
                    row = body_rows[model.geom_bodyid[geom_id]]
                    local = (coordinates - xyz[row]) @ rotation[row]
                    points.setdefault(source, []).append(local)

    scores = [
        dict(
            asset=variant["asset"],
            sampled=0,
            checked=0,
            outside_tolerance=0,
            max_outside_mm=0.0,
        )
        for variant in variants
    ]
    for (variant, size), witnesses in points.items():
        # Use the exact dimensions of this instance, since shelf and pallet
        # cartons can use the same source mesh at different scales.
        source = variants[variant]
        mesh = source["surface"].copy()
        mesh.vertices *= np.asarray(size) / source["extent_cap"]
        samples = np.asarray(witnesses)
        # Recheck every witness in a cell if it could exceed the tolerance.
        cell = 0.00025
        _, unique_ids, inverse = np.unique(
            np.round(samples / cell).astype(np.int32),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        signed = signed_distance(mesh, samples[unique_ids])
        close = signed[inverse] < -tolerance + np.sqrt(3) * cell
        precise = (
            signed_distance(mesh, samples[close]) if np.any(close) else np.empty(0)
        )
        max_outside = max(
            0.0, -signed.min(), float(-precise.min()) if len(precise) else 0.0
        )
        score = scores[variant]
        score["sampled"] += len(samples)
        score["checked"] += len(unique_ids) + len(precise)
        score["outside_tolerance"] += int(np.count_nonzero(precise < -tolerance))
        score["max_outside_mm"] = max(
            score["max_outside_mm"], float(1000 * max_outside)
        )
    for score in scores:
        score["max_outside_mm"] = round(score["max_outside_mm"], 3)
    return scores


def motion_metrics(run, settle):
    use = run["t"] >= settle
    shift = np.linalg.norm(
        run["positions"][use, :, :2] - run["settled"][None, :, :2], axis=2
    ).max(axis=0)
    drop = run["settled"][:, 2] - run["positions"][use, :, 2].min(axis=0)
    down = run["t"][run["pelvis"] < 0.4]
    return dict(
        moved_at_least_5_cm=int((shift >= 0.05).sum()),
        fell_at_least_25_cm=int((drop >= 0.25).sum()),
        largest_horizontal_m=round(float(shift.max()), 3),
        largest_drop_m=round(float(drop.max()), 3),
        robot_pelvis_below_0_4_m_at_s=round(float(down[0]), 3) if len(down) else None,
        initial_overlap_mm=run["initial_overlap_mm"],
        active_hull_contacts=run["active_contacts"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Previous earthquake simulation directory"
    )
    parser.add_argument(
        "--carton-assets",
        type=Path,
        required=True,
        help="SceneSmith carton SDF asset directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for the rerun"
    )
    parser.add_argument("--surface-tolerance-mm", type=float, default=2.0)
    args = parser.parse_args()
    source, output, assets = (
        args.source.resolve(),
        args.output.resolve(),
        args.carton_assets.resolve(),
    )
    if (
        source == output
        or not np.isfinite(args.surface_tolerance_mm)
        or args.surface_tolerance_mm <= 0
    ):
        parser.error(
            "Use a separate output directory and a positive surface tolerance."
        )
    output.mkdir(parents=True, exist_ok=True)
    coacd.set_log_level("error")
    tolerance = args.surface_tolerance_mm / 1000
    profile_path = source / "ground_motion.csv"
    with profile_path.open(newline="") as file:
        table = np.array(
            [
                [
                    float(r[key])
                    for key in (
                        "t_s",
                        "x_m",
                        "y_m",
                        "z_m",
                        "ax_m_s2",
                        "ay_m_s2",
                        "az_m_s2",
                    )
                ]
                for r in csv.DictReader(file)
            ]
        )
    time, displacement, acceleration = table[:, 0], table[:, 1:4], table[:, 4:7]
    original = json.loads((source / "shake_results.json").read_text())
    settle = original["shake_starts_s"]
    model, tree, colliders, roles, variants = build_model(
        source, source.parent, output, assets, tolerance
    )
    if not np.allclose(np.diff(time), model.opt.timestep, rtol=0, atol=1e-10):
        raise ValueError("Ground-motion CSV timestep does not match the model.")
    clearances = check_voids(
        tree, output, json.loads((source.parent / SHAPES_FILE).read_text())["solids"]
    )
    print(f"Verified open-space clearances {clearances}", flush=True)
    ids = np.array([model.body(name).id for name in roles])
    runs = {}
    for name, profile in (
        ("control", np.zeros_like(acceleration)),
        ("shake", acceleration),
    ):
        print(
            f"Running {name} with {len(ids)} cargo bodies and {len(colliders)} hull instances",
            flush=True,
        )
        runs[name] = simulate(
            model, time, profile, ids, record=True, settle=settle, tolerance=tolerance
        )
    audits = {
        name: audit_contact_witnesses(run, model, ids, colliders, variants, tolerance)
        for name, run in runs.items()
    }
    passed = not any(
        entry["outside_tolerance"] for audit in audits.values() for entry in audit
    )
    result = {
        "contact_audit_passed": passed,
        "duration_s": float(time[-1]),
        "shake_starts_s": settle,
        "shake_duration_s": original["shake_duration_s"],
        "moving_bodies": {
            kind: list(roles.values()).count(kind)
            for kind in sorted(set(roles.values()))
        },
        "max_horizontal_acceleration_g": round(
            float(np.linalg.norm(acceleration[:, :2], axis=1).max() / G0), 3
        ),
        "max_vertical_acceleration_g": round(
            float(np.abs(acceleration[:, 2]).max() / G0), 3
        ),
        "surface_tolerance_mm": args.surface_tolerance_mm,
        "conservative_skin_inset_mm": args.surface_tolerance_mm * 0.65,
        "coacd_hull_instances": len(colliders),
        "open_region_probe_clearances_mm": clearances,
        "initial_state_corrections": [
            "Moved Flow_F-03_L1_2-1 0.40 m back in its lane to clear the tote.",
            "Removed the redundant G1 hand capsules. Palm and finger collisions remain active.",
            "Increased each G1 shoulder roll outward by 0.16 rad to clear the thighs.",
            "Replaced continuous roller proxies with individual rollers and restored the tote grip holes.",
        ],
        "assets": [
            {key: variant[key] for key in ("asset", "max_outside_mm", "max_inset_mm")}
            for variant in variants
        ],
        "surface_contact_audit": audits,
        **{name: motion_metrics(run, settle) for name, run in runs.items()},
    }
    (output / "shake_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not passed:
        raise ValueError(
            "Some sampled contact witnesses exceeded the source-surface tolerance."
        )
    shaken = runs["shake"]
    np.savez_compressed(
        output / "shake_trajectory.npz",
        t=shaken["t"],
        qpos=shaken["qpos"],
        body_positions=shaken["positions"],
        body_names=list(roles),
        settled=shaken["settled"],
        fps=FPS,
        dt=model.opt.timestep,
        step_time=time,
        acceleration=acceleration,
        displacement=displacement,
    )
    (output / "ground_motion.csv").write_bytes(profile_path.read_bytes())


if __name__ == "__main__":
    main()
