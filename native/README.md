# 整版 GDS 快速概览

[gds_preview.cpp](gds_preview.cpp) 是 Windows 版的只读预览助手。用「整版 GDS」打开 2 MiB 及以上的文件时，助手与[完整读取器](../litho/cad/reticle_worker.py) 并行运行。助手用图形包围盒绘制概览，方便在索引完成前平移、缩放。编辑和框选曝光使用完整读取器载入的几何数据。

- 概览没有出现时，先看[编译说明](../scripts/README.md)，再查 [QuickView](../litho/cad/gds_preview_ui.py) 的启动条件和超时处理。助手缺失或失败时，完整读取仍会继续。
- 修改输出格式时，同步核对 [decode](../litho/cad/gds_preview_ui.py) 和[原生预览测试](../tests/cad/test_gds_native_preview.py)。助手通过 `stdout` 发送 `GQV1` 二进制数据，通过 `stderr` 报告进度。
