"""Planar T shared by the MuJoCo script and the ManiSkill Panda port."""
import math

import numpy as np
from shapely import polygons
from shapely.geometry import box

TARGET_YAW = -np.pi / 3
T_PARTS = (((0, -.0375), (.10, .025)), ((0, .0625), (.025, .075)))
SHAPE = box(-.10, -.0625, .10, -.0125).union(box(-.025, -.0125, .025, .1375))
OUTLINE_X, OUTLINE_Y = np.asarray(SHAPE.exterior.coords).T


def footprint(xy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    # Match Shapely's rotation at exact multiples of a quarter turn.
    if abs(c) < 2.5e-16:
        c = 0.
    if abs(s) < 2.5e-16:
        s = 0.
    coordinates = np.column_stack((c*OUTLINE_X - s*OUTLINE_Y + xy[0],
                                   s*OUTLINE_X + c*OUTLINE_Y + xy[1]))
    return polygons(coordinates)
