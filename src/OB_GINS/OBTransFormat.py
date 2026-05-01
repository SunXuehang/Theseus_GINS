import numpy as np
from pathlib import Path


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in [path.parent, *path.parents]:
        if (parent / "dataset").exists():
            return parent
    raise FileNotFoundError("Failed to locate top-level dataset directory")
import matplotlib.pyplot as plt
import h5py
import os
import shutil

# WGS-84 常数
WGS84_RA = 6378137.0                 # 地球长半轴 (m)
WGS84_E1 = 6.69437999013e-3          # 第一偏心率平方

def RN(lat_rad):
    """子午圈曲率半径（单位：米），输入为纬度（单位：弧度）"""
    sin_lat = np.sin(lat_rad)
    return WGS84_RA / np.sqrt(1.0 - WGS84_E1 * sin_lat ** 2)

def blh2ecef(blh_rad):
    """
    BLH -> ECEF
    :param blh_rad: np.array([lat, lon, h]) in radians and meters
    :return: np.array([x, y, z]) in meters
    """
    lat, lon, h = blh_rad
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    rn = RN(lat)
    rnh = rn + h

    x = rnh * cos_lat * cos_lon
    y = rnh * cos_lat * sin_lon
    z = (rnh - rn * WGS84_E1) * sin_lat
    return np.array([x, y, z])

def cne(blh_rad):
    """
    计算从 ECEF 到 NED 的方向余弦矩阵（C^n_e）
    :param blh_rad: np.array([lat, lon, h]) in radians and meters
    :return: 3x3 DCM matrix (numpy array)
    """
    lat, lon = blh_rad[0], blh_rad[1]
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    dcm = np.zeros((3, 3))
    dcm[0, 0] = -sin_lat * cos_lon
    dcm[0, 1] = -sin_lon
    dcm[0, 2] = -cos_lat * cos_lon

    dcm[1, 0] = -sin_lat * sin_lon
    dcm[1, 1] = cos_lon
    dcm[1, 2] = -cos_lat * sin_lon

    dcm[2, 0] = cos_lat
    dcm[2, 1] = 0.0
    dcm[2, 2] = -sin_lat
    return dcm

def global2local(origin_blh_rad, global_blh_rad):
    """
    将全局坐标（BLH）转为以 origin 为原点的局部 NED 坐标
    :param origin_blh_rad: np.array([lat, lon, h]) in radians and meters
    :param global_blh_rad: np.array([lat, lon, h]) in radians and meters
    :return: np.array([x, y, z]) in local NED frame (meters)
    """
    ecef0 = blh2ecef(origin_blh_rad)
    ecef1 = blh2ecef(global_blh_rad)
    cn0e = cne(origin_blh_rad)
    return cn0e.T @ (ecef1 - ecef0)


if __name__ == "__main__":
    repo_root = find_repo_root()
    gnss_input_path = repo_root / "dataset/GNSS_RTK.pos"
    imu_input_path = repo_root / "dataset/ADIS16465.txt"
    
    GNSS_output_path = repo_root / "dataset/GNSS_RTK.pos"
    IMU_output_path = repo_root / "dataset/ADIS16465.txt"
    
    gnss_data = np.loadtxt(gnss_input_path)
    # gnss_data = gnss_data[30:, :]
    init_blh = gnss_data[0, 1:4] * np.pi / 180.0  # 转换为弧度
    gnss_data[:, 1:3] = gnss_data[:, 1:3] * np.pi / 180.0  # 转换为弧度
    for i in range(gnss_data.shape[0]):
        gnss_data[i, 1:4] = global2local(init_blh, gnss_data[i, 1:4])
    gnss_data = gnss_data[:, :4]
    np.savetxt(GNSS_output_path, gnss_data, fmt="%.8f", delimiter='\t')
    
    imu_data = np.loadtxt(imu_input_path)
    imu_data = imu_data[:, :7]
    
    R_enu2ned = np.array([[0, 1,  0],
                        [1, 0,  0],
                        [0, 0, -1]])
    R_ned2enu = R_enu2ned.T
    imu_data[:, 1:4] = (R_ned2enu @ imu_data[:, 1:4].T).T  # 转换为 NED 坐标系
    imu_data[:, 4:7] = (R_ned2enu @ imu_data[:, 4:7].T).T
    
    imu_with_rates = np.copy(imu_data)
    for i in range(1, imu_data.shape[0]):
        dt = imu_data[i, 0] - imu_data[i - 1, 0]  # 时间差
        dvel = imu_data[i, 4:7]
        dtheta = imu_data[i, 1:4]
        acc = dvel / dt
        gyro = dtheta / dt
        imu_with_rates[i, 1:4] = gyro
        imu_with_rates[i, 4:7] = acc
    np.savetxt(IMU_output_path, imu_with_rates[1:, :], fmt="%.8f", delimiter='\t')
    
    # plt.figure()
    # # plt.plot(gnss_data[1:, 1], gnss_data[1:, 2], marker='x', label='GNSS RTK')
    # plt.plot(gnss_data[0:, 1], gnss_data[0:, 2], marker='o', label='local')
    # plt.legend()
    # plt.axis('equal')
    # plt.grid()
    # plt.show()
    
    

    
            
            
            
            
        
        
        
        
        
        
    
    
    
