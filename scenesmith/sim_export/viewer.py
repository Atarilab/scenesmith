"""Inspect SceneSmith MJCF exports in MuJoCo, switching between visuals and hulls."""

import argparse
import time

from pathlib import Path
from queue import SimpleQueue

import mujoco as mj
import numpy as np

from scenesmith.sim_export.geom_groups import (
    COACD,
    GROUND_GRID,
    PRIMITIVE,
    VISUAL,
    hull_color,
)


def prepare_model(model: mj.MjModel, body: str | None) -> None:
    """Support previous SceneSmith groups and optional subtree isolation in memory."""
    selected = np.ones(model.nbody, dtype=bool)
    if body:
        selected[:] = False
        for i in range(model.nbody):
            selected[i] = selected[model.body_parentid[i]] or (
                body.casefold() in model.body(i).name.casefold()
            )
        if not selected.any():
            raise ValueError(f"No body name contains {body!r}")

    for i, group in enumerate(model.geom_group):
        geom = model.geom(i)
        if not selected[model.geom_bodyid[i]]:
            model.geom_group[i] = 0
        elif geom.name == "ground_plane":
            model.geom_group[i] = GROUND_GRID
        elif group == 0:
            model.geom_group[i] = VISUAL
        elif group == COACD:
            if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                model.geom_rgba[i] = hull_color(geom.name)
            else:
                model.geom_group[i] = PRIMITIVE


def select_view(opt: mj.MjvOption, group: int) -> None:
    """A number selects one display layer, even on repeated key presses."""
    opt.geomgroup[:] = 0
    opt.geomgroup[group] = 1


def frame_camera(model, data, camera):
    """Keep the same view across layers, looking down into room-sized scenes."""
    ids = np.flatnonzero(np.isin(model.geom_group, (VISUAL, COACD, PRIMITIVE)))
    bounds = model.geom_aabb[ids]
    rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
    centers = data.geom_xpos[ids] + np.einsum("ijk,ik->ij", rotations, bounds[:, :3])
    radii = np.einsum("ijk,ik->ij", np.abs(rotations), bounds[:, 3:])
    low, high = (centers - radii).min(axis=0), (centers + radii).max(axis=0)
    camera.lookat[:] = (low + high) / 2
    extent = high - low
    room = np.min(extent[:2]) > 1.3 * extent[2] and np.any(
        model.geom_group == PRIMITIVE
    )
    camera.azimuth = 76 if room else 60
    camera.elevation = -70 if room else -25
    camera.distance = np.linalg.norm(high - low) / (
        2 * np.sin(np.deg2rad(model.vis.global_.fovy / 2))
    )


def interactive(model, data, group):
    import mujoco.viewer

    events = SimpleQueue()
    running = False
    with mujoco.viewer.launch_passive(model, data, key_callback=events.put) as viewer:
        with viewer.lock():
            frame_camera(model, data, viewer.cam)
            select_view(viewer.opt, group)
        print(
            "2  Visuals    3  CoACD    4  Primitives    Space  Play/pause", flush=True
        )
        while viewer.is_running():
            start = time.monotonic()
            # Apply the selection on the simulation thread after native key handling.
            with viewer.lock():
                while not events.empty():
                    key = events.get()
                    if key in (ord("2"), ord("3"), ord("4")):
                        select_view(viewer.opt, key - ord("0"))
                    elif key == ord(" "):
                        running = not running
            if running:
                mj.mj_step(
                    model, data, nstep=max(1, round(1 / (60 * model.opt.timestep)))
                )
            else:
                mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene", type=Path, help="scene.xml or its containing directory"
    )
    parser.add_argument(
        "--coacd", action="store_true", help="Start with the convex pieces"
    )
    parser.add_argument(
        "--body", help="Show bodies containing this text and their children"
    )
    parser.add_argument(
        "--png", type=Path, help="Save a preview instead of opening the GUI"
    )
    args = parser.parse_args()
    path = args.scene / "scene.xml" if args.scene.is_dir() else args.scene
    if not path.is_file():
        parser.error(f"Cannot find {path}")
    model = mj.MjModel.from_xml_path(str(path))
    group = COACD if args.coacd else VISUAL
    try:
        prepare_model(model, args.body)
    except ValueError as exc:
        parser.error(str(exc))
    if not np.any(model.geom_group == group):
        parser.error(f"No geometry in group {group} for this selection")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if not args.png:
        interactive(model, data, group)
        return

    from PIL import Image

    camera, opt = mj.MjvCamera(), mj.MjvOption()
    frame_camera(model, data, camera)
    select_view(opt, group)
    model.vis.global_.offwidth, model.vis.global_.offheight = 1440, 1080
    with mj.Renderer(model, height=1080, width=1440) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=opt)
        Image.fromarray(renderer.render()).save(args.png)


if __name__ == "__main__":
    main()
