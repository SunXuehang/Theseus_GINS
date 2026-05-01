import torch
import copy

from common.mTypes import IMU
from common.angle import R2D
from common.rotation import matrix2euler
from factors.integration_state import IntegrationState

def skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """
    生成一个3x3的反对称矩阵 (skew-symmetric matrix)
    用于向量叉乘的矩阵形式表示。

    输入: v (3,) 或 (1, 3)
    输出: (1, 3, 3)
    """
    if v.ndim == 1:
        v = v.view(1, 3)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zeros = torch.zeros_like(x)
    skew = torch.stack([
        torch.stack([zeros, -z, y], dim=-1),
        torch.stack([z, zeros, -x], dim=-1),
        torch.stack([-y, x, zeros], dim=-1)
    ], dim=-2)
    return skew  # shape: (1, 3, 3)

def isNeedInterpolation(imu0: IMU, imu1: IMU, mid: float) -> int:
    time = mid

    if imu0.time < time and imu1.time > time:
        dt = time - imu0.time

        # 接近前一个历元
        if dt < 0.0001:
            return -1

        # 接近后一个历元
        dt = imu1.time - time
        if dt < 0.0001:
            return 1

        # 需要插值
        return 2

    return 0

def imuInterpolation(imu01: IMU, imu00: IMU, imu11: IMU, mid: float) -> None:
    time = mid
    scale = (imu01.time - time) / imu01.dt

    # 模拟临时缓冲变量（深拷贝）
    buff = IMU(copy.deepcopy(imu01.time), copy.deepcopy(imu01.dt), copy.deepcopy(imu01.acc), copy.deepcopy(imu01.gyr))

    # 填充 imu00（前段）
    imu00.time = time
    imu00.dt = buff.dt - (buff.time - time)
    imu00.gyr = buff.gyr * (1 - scale)
    imu00.acc = buff.acc * (1 - scale)
    # 可扩展：imu00.odovel = buff.odovel * (1 - scale)

    # 填充 imu11（后段）
    imu11.time = buff.time
    imu11.dt = buff.time - time
    imu11.gyr = buff.gyr * scale
    imu11.acc = buff.acc * scale

def readGNSSStartEndTime(gnss_path: str) -> tuple[bool, int, int]:
    try:
        with open(gnss_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"无法打开 GNSS 文件: {gnss_path}")
        return False, 0, 0

    timestamps = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue

        try:
            timestamp = float(line.split()[0])
            timestamps.append(timestamp)
        except ValueError:
            continue  # 非法行跳过

    if len(timestamps) < 3:
        print("数据行不足，无法提取起止时间。")
        return False, 0, 0

    start_time = int(timestamps[1])             # 第二行
    end_time = int(timestamps[-2])              # 倒数第二行

    return True, start_time, end_time

def writeNavResult(time:float, state:IntegrationState, navfile_path:str) -> None:
    """
    保存优化后的导航结果
    :param time: 当前时间 (float)
    :param state: IntegrationState 对象
    :param navfile_path: 导航结果保存路径 (txt)
    """

    p = state.p.tensor.detach().cpu().numpy().reshape(-1)
    R = state.q.to_matrix().detach().cpu().numpy().reshape(3, 3)
    v = state.v.tensor.detach().cpu().numpy().reshape(-1)
    att = matrix2euler(R) * R2D

    with open(navfile_path, "a") as f_nav:
        f_nav.write(
            f"{0.0:.9f}     "
            f"{time:.9f} "
            f"{p[0]:.9f}     {p[1]:.9f}    {p[2]:.9f}   "
            f"{v[0]:.9f}    {v[1]:.9f}    {v[2]:.9f}     "
            f"{att[0]:.9f}     {att[1]:.9f}     {att[2]:.9f}   \n"
        )
