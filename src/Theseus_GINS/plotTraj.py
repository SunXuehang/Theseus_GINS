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


def nearest_indices(src_time, ref_time):
    idx = np.searchsorted(ref_time, src_time)
    idx = np.clip(idx, 0, len(ref_time) - 1)
    prev = np.clip(idx - 1, 0, len(ref_time) - 1)
    use_prev = np.abs(ref_time[prev] - src_time) < np.abs(ref_time[idx] - src_time)
    idx[use_prev] = prev[use_prev]
    return idx


def euler_rpy_deg_to_matrix(euler_deg):
    euler = np.deg2rad(euler_deg)
    roll = euler[:, 0]
    pitch = euler[:, 1]
    yaw = euler[:, 2]

    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)

    rot = np.empty((len(euler), 3, 3), dtype=np.float64)
    rot[:, 0, 0] = cy * cp
    rot[:, 0, 1] = cy * sp * sr - sy * cr
    rot[:, 0, 2] = cy * sp * cr + sy * sr
    rot[:, 1, 0] = sy * cp
    rot[:, 1, 1] = sy * sp * sr + cy * cr
    rot[:, 1, 2] = sy * sp * cr - cy * sr
    rot[:, 2, 0] = -sp
    rot[:, 2, 1] = cp * sr
    rot[:, 2, 2] = cp * cr
    return rot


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
    data_test_path = output_dir / "python_nav_result.txt"
    data_test = np.loadtxt(data_test_path)
    data_time = data_test[:, 1] - data_test[0, 1]
    data_pos = data_test[:, 2:5]  # 优化轨迹位置 (x,y,z)

    gnss_path = dataset_dir / "GNSS_RTK.pos"
    gnss_data = np.loadtxt(gnss_path)
    gnss_time = gnss_data[:, 0] - gnss_data[0, 0]
    gnss_pos = gnss_data[:, 1:4]  # GNSS (x,y,z)

    cpp_result_path = output_dir / "cpp_nav_result.txt"
    cpp_data = np.loadtxt(cpp_result_path)
    cpp_idx = nearest_indices(data_test[:, 1], cpp_data[:, 1])
    cpp_aligned = cpp_data[cpp_idx]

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
    plt.plot(data_test[:, 2], data_test[:, 3], label='Theseus GINS AutoDiff')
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
    plt.savefig(output_dir / "python_cpp_nav_result_traj.png", dpi=200, bbox_inches="tight")

    # --------------------------
    # 姿态对比绘图
    # --------------------------
    plot_step = max(1, len(data_test) // 5000)
    t_plot = data_time[::plot_step]
    py_att_plot = data_test[::plot_step, 8:11]
    cpp_att_plot = cpp_aligned[::plot_step, 8:11]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    labels = ["Roll (deg)", "Pitch (deg)", "Yaw (deg)"]
    for i, ax in enumerate(axes):
        ax.plot(t_plot, cpp_att_plot[:, i], label="C++ OB_GINS", linewidth=1.2)
        ax.plot(t_plot, py_att_plot[:, i], label="Theseus GINS AutoDiff", linewidth=1.0, linestyle="--")
        ax.set_ylabel(labels[i])
        ax.grid()
        ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(output_dir / "python_cpp_attitude_compare.png", dpi=200, bbox_inches="tight")

    plt.show()
