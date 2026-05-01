import numpy as np
from scipy.spatial.transform import Rotation
from matplotlib import pyplot as plt
from pathlib import Path
import os


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in [path.parent, *path.parents]:
        if (parent / "dataset" / "ob_gins.yaml").exists():
            return parent
    raise FileNotFoundError("Failed to locate dataset/ob_gins.yaml from script path")

def mat2euler(rotmat):
    r = Rotation.from_matrix(rotmat)
    return r.as_euler('xyz', degrees=False)

def plot_euler_diff(python_data, c_data):
    # 每三行 reshape 成一个 3x3 矩阵序列
    python_rotmats = python_data.reshape(-1, 3, 3)
    c_rotmats = c_data.reshape(-1, 3, 3)

    python_euler_angles = []
    c_euler_angles = []
    for i in range(python_rotmats.shape[0]):
        python_euler_angles.append(mat2euler(python_rotmats[i]))
        c_euler_angles.append(mat2euler(c_rotmats[i]))

    plt.figure()
    plt.subplot(311)
    plt.plot(np.array(python_euler_angles)[:, 0], marker='x', label='python roll')
    plt.plot(np.array(c_euler_angles)[:, 0], label='c roll')
    plt.legend()

    plt.subplot(312)
    plt.plot(np.array(python_euler_angles)[:, 1], marker='x', label='python pitch')
    plt.plot(np.array(c_euler_angles)[:, 1], label='c pitch')
    plt.legend()

    plt.subplot(313)
    plt.plot(np.array(python_euler_angles)[:, 2], marker='x', label='python yaw')
    plt.plot(np.array(c_euler_angles)[:, 2], label='c yaw')
    plt.legend()

    plt.figure()
    plt.plot(np.array(python_euler_angles) - np.array(c_euler_angles))
    plt.title('Difference (python - c)')

    plt.show()

if __name__ == "__main__":
    repo_root = find_repo_root()
    output_dir = repo_root / "dataset" / "OB_GINS_test"
    python_debug_file = Path(os.environ.get("OB_GINS_PY_DEBUG_FILE", output_dir / "debug_file_python.txt"))
    c_debug_file = Path(os.environ.get("OB_GINS_CPP_DEBUG_FILE", output_dir / "debug_file_cpp.txt"))

    python_data = np.loadtxt(python_debug_file)
    c_data = np.loadtxt(c_debug_file)

    # plot_euler_diff(python_data, c_data)

    plt.figure()
    plt.plot(python_data[:, 0], python_data[:, 1], marker='x', label='python')
    plt.plot(c_data[:, 0], c_data[:, 1], label='c')
    plt.xlabel('x(m)')
    plt.ylabel('y(m)')
    plt.legend()
    plt.title('trajectory comparison (x,y)')

    plt.figure()
    plt.plot(python_data[:, 0], python_data[:, 2],marker='x', label='python')
    plt.plot(c_data[:, 0], c_data[:, 2], label='c')
    plt.xlabel('x(m)')
    plt.ylabel('z(m)')
    plt.legend()
    plt.title('trajectory comparison (x,z)')

    plt.figure()
    plt.plot(python_data[:, 0] - c_data[:, 0], label='x diff')
    plt.plot(python_data[:, 1] - c_data[:, 1], label='y diff')
    plt.plot(python_data[:, 2] - c_data[:, 2], label='z diff')
    plt.ylabel('m')
    plt.legend()

    plt.title('difference (python - c)')
    plt.show()




