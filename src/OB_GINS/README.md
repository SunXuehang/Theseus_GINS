# OB_GINS C++ 版本

这是 OB_GINS 的 C++ 图优化组合导航实现。项目已经调整为从仓库顶层共享数据目录读取配置和数据：

```text
dataset/ob_gins.yaml
dataset/ADIS16465.txt
dataset/GNSS_RTK.pos
```

构建和运行：

```bash
cd /home/sunxuehang/Downloads/Theseus_GINS
cmake -S src/cpp/OB_GINS -B src/cpp/OB_GINS/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/cpp/OB_GINS/build -j
./src/cpp/OB_GINS/bin/ob_gins
```

输出目录：

```text
dataset/OB_GINS_test/
```

其中 `cpp_nav_result.txt` 为 C++ 解算结果，可与 `src/python/Theseus_GINS/AutoDiff/plotTraj.py` 生成的 Python 结果一起对比。
