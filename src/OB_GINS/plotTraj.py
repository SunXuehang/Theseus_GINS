import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def rmse_time_aligned_2d(data_time, data_pos, gnss_time, gnss_pos):
    """
    将优化轨迹 (data_pos, data_time) 按 gnss_time 插值，然后和 gnss_pos 对齐计算 RMSE
    data_pos, gnss_pos: (...,3)，只取前两维 (X,Y) 做 RMSE
    """
    # 插值到 GNSS 时间点
    x_interp = np.interp(gnss_time, data_time, data_pos[:, 0])
    y_interp = np.interp(gnss_time, data_time, data_pos[:, 1])

    # 计算 2D RMSE
    dx = x_interp - gnss_pos[:, 0]
    dy = y_interp - gnss_pos[:, 1]
    rmse = np.sqrt(np.mean(dx * dx + dy * dy))
    return rmse, x_interp, y_interp


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in [path.parent, *path.parents]:
        if (parent / "dataset" / "ob_gins.yaml").exists():
            return parent
    raise FileNotFoundError("Failed to locate dataset/ob_gins.yaml from script path")


if __name__ == "__main__":
    repo_root = find_repo_root()
    dataset_dir = repo_root / "dataset"
    output_dir = dataset_dir / "OB_GINS_test"
    # --------------------------
    # 加载数据
    # --------------------------
    data_test_path = output_dir / "cpp_nav_result.txt"
    data_test = np.loadtxt(data_test_path)
    data_time = data_test[:, 1] - data_test[0, 1]
    data_pos = data_test[:, 2:5]  # 优化轨迹位置 (x,y,z)

    gnss_path = dataset_dir / "GNSS_RTK.pos"
    gnss_data = np.loadtxt(gnss_path)
    gnss_time = gnss_data[:, 0] - gnss_data[0, 0]
    gnss_pos = gnss_data[:, 1:4]  # GNSS (x,y,z)

    # --------------------------
    # 计算 RMSE (对齐后)
    # --------------------------
    rmse, x_interp, y_interp = rmse_time_aligned_2d(data_time, data_pos, gnss_time, gnss_pos)
    print(f"Time-aligned 2D RMSE: {rmse:.4f}")

    # --------------------------
    # 绘图
    # --------------------------
    plt.figure()
    plt.plot(gnss_data[:, 1], gnss_data[:, 2], marker='x', label='GNSS RTK')
    plt.plot(data_test[:, 2], data_test[:, 3], label='OB GINS (test)')
    # plt.plot(x_interp, y_interp, 'b--', label='OB GINS aligned to GNSS')
    plt.scatter(gnss_data[0, 1], gnss_data[0, 2], label='Start', s=100)
    plt.scatter(gnss_data[-1, 1], gnss_data[-1, 2], label='End', s=100)

    plt.xlim(np.min(gnss_data[:, 1]) - 10, np.max(gnss_data[:, 1]) + 10)
    plt.ylim(np.min(gnss_data[:, 2]) - 10, np.max(gnss_data[:, 2]) + 10)
    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.savefig(output_dir / "cpp_nav_result_traj.png", dpi=200, bbox_inches="tight")
    plt.show()
