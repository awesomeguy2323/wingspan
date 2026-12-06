"""Constants shared by the Blender stage, the compositor and the animation."""
import numpy as np

FPS = 24
RES = (2048, 858)                      # DCI 2K scope, 2.39 : 1
WATER_Z = -3.25

# painted backdrop
AZ0, AZ1, EL0, EL1 = -90.0, 90.0, -12.0, 78.0
MOON_AZ, MOON_EL = 23.0, 26.0
LAYERS = [("far3", 150.0), ("far2", 108.0), ("far1", 78.0)]
LX0, LX1, LZ0, LZ1 = -150.0, 150.0, -7.0, 101.0

# the eyes
EYE_Y = 62.0
ROOT_Z = -1.2
EYE_X, EYE_Z, EYE_R = 22.4, 16.0, 12.2
EHALF = 1.62
PHALF = 0.56
WX0, WX1, WZ0, WZ1 = -84.0, 84.0, -16.0, 52.0
NDRAW = 24


def moon_dir():
    a, e = np.radians(MOON_AZ), np.radians(MOON_EL)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
