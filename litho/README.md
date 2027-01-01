# 计算光刻工具的 Python 源码

桌面程序从仓库根目录的 [main.py](../main.py) 启动。按[源码运行说明](../README.md#源码运行)配好环境后，在根目录运行 `python -B main.py`。想先看数值计算，可以直接运行[单焦面示例](imaging/README.md)。

## 点一次「单焦面曝光」会发生什么

1. [Window.start()](../main.py#L1130) 校验当前配置 `c`，做采样诊断，再由 [Worker.run()](../main.py#L191) 调用 [calculate()](../main.py#L106)。
2. [layout.raster()](imaging/layout.py#L213) 把标准图案或 CAD 版图变成实际掩模 `mask`。默认的计量目标 `goal` 就是这张掩模。复测优化版图时，[layout.reference()](imaging/layout.py#L225) 取回原设计，用它衡量印出的图形有多大偏差。
3. 单焦面固定一个离焦值和一个剂量，仍可沿狭缝积分。「运行扫焦」沿用配置中的焦面和剂量设置。两者都由 [process.run()](imaging/process.py#L428) 计算空中像和计量结果。`calculate()` 将它们放入 `record["result"]`，交给 [Window.present()](../main.py#L1211) 展示。

## 按问题找代码

| 目录 | 从这里看什么 |
| --- | --- |
| [core](core/README.md) | 参数的默认值和单位、载入配置时保留哪些设置、导出哪些结果文件。 |
| [cad](cad/README.md) | 如何从绘图或整版 GDS 中取出一个晶圆侧曝光窗口。 |
| [imaging](imaging/README.md) | 掩模、照明和波像差怎样决定光强，显影后怎样判定线宽和焦深。 |
| [optimization](optimization/README.md) | 「运行联合优化」怎样调整光源和掩模，再按原设计复核曝光结果。 |
| [scanning](scanning/README.md) | 「扫描曝光」单独规划各场轨迹，再用调平残差计算晶圆各点的曝光结果。 |
| [ui](ui/) | [工艺窗口](ui/analysis_ui.py)、[优化对比](ui/optimization/optimization_ui.py)和[扫描页面](ui/scanning/)怎样展示结果。版图编辑器在 [cad_ui.py](cad/cad_ui.py)。 |
