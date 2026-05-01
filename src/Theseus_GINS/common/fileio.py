import numpy as np
import copy
from common.mTypes import IMU, GNSS

class ImuFileLoader:
    def __init__(self, ImuData, rate):
        self.ImuData = np.array(ImuData)
        self.FileIndexMax = len(self.ImuData)
        self.FileIndex = 0
        self.dt_ = 1.0 / rate
        self.imu_ = None
        self.imu_pre_ = None

    def next(self):
        if self.FileIndex >= self.FileIndexMax:
            print(f'ImuData has no {self.FileIndex} line! So OB_GINS Process Finish!')
            return -1

        if self.FileIndex == 0:
            # 第一个样本，直接用固定 dt_
            self.imu_ = IMU(
                time=self.ImuData[self.FileIndex, 0],
                dt=self.dt_,
                acc=self.ImuData[self.FileIndex, 4:7],
                gyr=self.ImuData[self.FileIndex, 1:4]
            )
        else:
            # 保存前一个 imu
            self.imu_pre_ = copy.deepcopy(self.imu_)

            # 新 imu
            time = self.ImuData[self.FileIndex, 0]
            acc = self.ImuData[self.FileIndex, 4:7]
            gyr = self.ImuData[self.FileIndex, 1:4]

            dt = time - self.imu_pre_.time
            if dt < 0.1:
                dt_ = dt
            else:
                dt_ = self.dt_

            self.imu_ = IMU(
                time=time,
                dt=dt_,
                acc=acc,
                gyr=gyr
            )

        self.FileIndex += 1
        return copy.deepcopy(self.imu_)

    def endtime(self):
        return float(self.ImuData[-1, 0])

class GnssFileLoader:
    def __init__(self, GnssData):
        self.FileIndex = 0
        self.FileIndexMax = len(GnssData)
        self.GnssData = np.array(GnssData)

    def next(self):
        if self.FileIndex >= self.FileIndexMax:
            print(f'GNSSData has no {self.FileIndex} line! So OB_GINS Process Finish!')
            return -1

        time = self.GnssData[self.FileIndex, 0]
        xyz  = self.GnssData[self.FileIndex, 1:4]
        gnss = GNSS(time, xyz)  # ✅ 这里传参数初始化

        self.FileIndex += 1
        return copy.deepcopy(gnss)