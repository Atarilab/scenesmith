"""MuJoCo display groups shared by SceneSmith exporters and the viewer."""

import colorsys
import zlib

VISUAL = 2
COACD = 3
PRIMITIVE = 4
GROUND_GRID = 5


def hull_color(name: str) -> tuple[float, float, float, float]:
    """Give neighboring hulls distinct, repeatable colors without changing physics."""
    hue = zlib.crc32(name.encode()) / 2**32
    return (*colorsys.hsv_to_rgb(hue, 0.72, 0.92), 1.0)
