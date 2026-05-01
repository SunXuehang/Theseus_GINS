import numpy as np
import torch

class GNSS:
    def __init__(self, time, xyz: np.ndarray):
        self.time = float(time)
        self.xyz = np.asarray(xyz, dtype=np.float64).reshape(3)

class IMU:
    def __init__(self, time, dt, acc, gyr):
        self.time = float(time)
        self.dt = float(dt)
        self.acc = np.asarray(acc, dtype=np.float64).reshape(3)
        self.gyr = np.asarray(gyr, dtype=np.float64).reshape(3)
