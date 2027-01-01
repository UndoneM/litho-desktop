# 验证与发布工具

按[源码运行说明](../README.md#源码运行)准备环境，从仓库根目录运行 `python -B -m tools.模块名`。例如，`python -B -m tools.audit_optics --strict` 会把边界和接口异常也计为失败。

| 任务 | 工具与用途 |
| --- | --- |
| 复核成像数值 | [audit_optics.py](audit_optics.py) 用独立计算核对成像结果，判据见[数值核验](../docs/NUMERICS.md)。 |
| 检查算法改动 | [regression.py](regression.py) 对曝光成像和联合优化做小规模回归测试与计时。 |
| 检查桌面操作 | [verify_desktop.py](verify_desktop.py) 通过主窗口检查启动、计算、最佳工况选择和文件导出。 |
| 测量大版图性能 | [bench_gds.py](bench_gds.py) 测量读取、建索引和裁窗耗时。`python -B -m tools.bench_gds tmp` 会生成约 150 MiB 的平面 GDS 文件，复测时加 `--reuse`。 |
| 测试整版掩模编辑 | [bench_reticle.py](bench_reticle.py) 生成并校验带层级和重复阵列的 `tmp/reticle18.gds`。 |
| 复核三维视图的六镜光路 | [trace_mirror_reference.py](trace_mirror_reference.py) 用 `--check` 反向追迹并加密采样，用 `--json` 输出几何数据。 |
| 整理发布许可 | [collect_licenses.py](collect_licenses.py) 向已构建的应用目录写入许可文件和 `licenses/INDEX.txt`。 |

[package_release.py](../package_release.py) 在 `--prepare` 阶段会自动调用 `collect_licenses.py` 收集许可，并用 `bench_reticle.py` 生成随包分发的整版 GDS 示例。
