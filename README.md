# Theseus_GINS

致谢
----

本项目借鉴并基于以下开源项目的思想与部分实现：

- OB_GINS — 惯性/GNSS 图优化组合导航：https://github.com/i2Nav-WHU/OB_GINS
- Theseus — 可微分非线性最小二乘求解库：https://github.com/facebookresearch/theseus

感谢这些项目的作者与维护者开源贡献，使本工作得以开展。
同时感谢 Codex 5.5 在代码生成与示例整理方面提供的帮助。

本项目同时保留 OB_GINS 的 C++ 图优化组合导航实现，以及基于 Theseus 的 Python 图优化组合导航实现。数据集已经统一放在顶层 `dataset/`，C++ 和 Python 都读取同一份配置和输入数据，输出也写入同一个结果目录。

## 目录结构

```text
dataset/
  ADIS16465.txt              # IMU 数据，time gyro(rad/s) acc(m/s^2)
  GNSS_RTK.pos               # GNSS RTK 局部坐标，time east north up
  ob_gins.yaml               # C++ / Python 共用配置
  OB_GINS_test/
    cpp_nav_result.txt       # C++ 解算结果
    cpp_imu_error.bin        # C++ IMU 误差结果
    python_nav_result.txt    # Python Theseus AutoDiff 解算结果
    python_cpp_*.png         # Python 生成的 C++/Python 对比图
src/
  cpp/OB_GINS/               # C++ OB_GINS
  python/Theseus_GINS/
    AutoDiff/                # Theseus 自动差分版本
    SelfDiff/                # Theseus 手写雅可比版本
    Demo4Theseus/            # Theseus 官方 demo 参考
```

## 共享配置

`dataset/ob_gins.yaml` 是当前唯一配置入口。关键路径使用相对项目根目录的写法：

```yaml
imufile: "dataset/ADIS16465.txt"
gnssfile: "dataset/GNSS_RTK.pos"
outputpath: "dataset/OB_GINS_test"
```

程序会从当前脚本或可执行文件所在路径向上查找 `dataset/ob_gins.yaml`，因此一般从项目根目录或源码子目录运行都可以。

## 运行 Python AutoDiff

已验证 Theseus 位于本机虚拟环境 `PedLocEnv`：

```bash
cd /home/sunxuehang/Downloads/Theseus_GINS
/home/sunxuehang/anaconda3/envs/PedLocEnv/bin/python src/python/Theseus_GINS/AutoDiff/ob_gins.py
```

结果输出到：

```text
dataset/OB_GINS_test/python_nav_result.txt
```

常用调试环境变量：

```bash
OB_GINS_MAX_OPT_NODES=10      # 只跑前 N 个优化节点，0 表示全量
OB_GINS_PRINT_OPT=0           # 关闭 Theseus 优化摘要打印
OB_GINS_VERBOSE=1             # 打开优化器 verbose
OB_GINS_PROGRESS=0            # 关闭进度条，默认打开
OB_GINS_PROGRESS_INTERVAL=2   # 进度条最小刷新间隔，单位秒
OB_GINS_DEBUG_FILE=dataset/OB_GINS_test/debug_file_python.txt
```

## 构建和运行 C++

```bash
cd /home/sunxuehang/Downloads/Theseus_GINS
cmake -S src/cpp/OB_GINS -B src/cpp/OB_GINS/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/cpp/OB_GINS/build -j
./src/cpp/OB_GINS/bin/ob_gins
```

C++ 输出默认写入：

```text
dataset/OB_GINS_test/cpp_nav_result.txt
dataset/OB_GINS_test/cpp_imu_error.bin
```

如果需要生成 C++ 侧调试文件，可以显式指定：

```bash
OB_GINS_DEBUG_FILE=dataset/OB_GINS_test/debug_file_cpp.txt ./src/cpp/OB_GINS/bin/ob_gins
```

## 绘制对比结果

Python 绘图脚本会读取共享数据目录中的 GNSS、C++ 结果和 Python 结果：

```bash
cd /home/sunxuehang/Downloads/Theseus_GINS
MPLBACKEND=Agg /home/sunxuehang/anaconda3/envs/PedLocEnv/bin/python src/python/Theseus_GINS/AutoDiff/plotTraj.py
```

输出图片位于：

```text
dataset/OB_GINS_test/python_cpp_nav_result_traj.png
dataset/OB_GINS_test/python_cpp_attitude_compare.png
dataset/OB_GINS_test/python_cpp_attitude_relative_angle.png
```

其中姿态误差使用旋转矩阵相对角度评估，并同时绘制 C++ 与 Python 的 roll / pitch / yaw 曲线。