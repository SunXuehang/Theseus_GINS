import numpy as np
from scipy.spatial.transform import Rotation

@staticmethod
def matrix2quaternion(matrix: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(matrix).as_quat()  # [x, y, z, w]

@staticmethod
def quaternion2matrix(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternion).as_matrix()

@staticmethod
def matrix2euler(dcm: np.ndarray) -> np.ndarray:
    euler = np.zeros(3)
    if dcm[2, 0] <= -0.999:
        euler[1] = np.pi / 2
        euler[0] = np.arctan2(dcm[2, 1], dcm[2, 2])
        euler[2] = np.arctan2((dcm[1, 2] - dcm[0, 1]), (dcm[0, 2] + dcm[1, 1]))
    elif dcm[2, 0] >= 0.999:
        euler[1] = -np.pi / 2
        euler[0] = np.arctan2(dcm[2, 1], dcm[2, 2])
        euler[2] = np.pi + np.arctan2((dcm[1, 2] + dcm[0, 1]), (dcm[0, 2] - dcm[1, 1]))
    else:
        euler[1] = np.arcsin(-dcm[2, 0])
        euler[0] = np.arctan2(dcm[2, 1], dcm[2, 2])
        euler[2] = np.arctan2(dcm[1, 0], dcm[0, 0])

    if euler[2] < 0:
        euler[2] += 2 * np.pi

    return euler

@staticmethod
def quaternion2euler(quaternion: np.ndarray) -> np.ndarray:
    return matrix2euler(quaternion2matrix(quaternion))

@staticmethod
def rotvec2quaternion(rotvec: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(rotvec).as_quat()

@staticmethod
def quaternion2vector(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternion).as_rotvec()

@staticmethod
def euler2matrix(euler: np.ndarray) -> np.ndarray:
    return quaternion2matrix(euler2quaternion(euler))

@staticmethod
def euler2quaternion(euler: np.ndarray) -> np.ndarray:
    return Rotation.from_euler('ZYX', euler[::-1]).as_quat()  # Reverse to X, Y, Z order

@staticmethod
def skew_symmetric(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

@staticmethod
def quaternion_left(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    mat = np.zeros((4, 4))
    mat[0, 0] = w
    mat[0, 1:4] = -np.array([x, y, z])
    mat[1:4, 0] = [x, y, z]
    mat[1:4, 1:4] = w * np.eye(3) + skew_symmetric(np.array([x, y, z]))
    return mat

@staticmethod
def quaternion_right(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    mat = np.zeros((4, 4))
    mat[0, 0] = w
    mat[0, 1:4] = -np.array([x, y, z])
    mat[1:4, 0] = [x, y, z]
    mat[1:4, 1:4] = w * np.eye(3) - skew_symmetric(np.array([x, y, z]))
    return mat
