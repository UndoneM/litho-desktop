# 扫描轨迹与晶圆曝光

[返回源码导航](../README.md) · [两套点阵的对照测试](../../tests/scanning/test_scan.py#L25)

同一块局部版图印在晶圆不同位置，面形和调平残差会改变实际离焦。这里先求各曝光场的运动轨迹，再逐点计算成像。只看轨迹和残差时，运行到 `plan` 即可。

```python
from litho.core import config
from litho.scanning import scan, wafer_imaging

c = dict(config.defaults(), scan12c={"extent": "single"})
plan = scan.run(c)
grid = scan.run(c, grid="exposure", planned=plan)
point = wafer_imaging.local(c, grid, 9 * 13 + 6)  # 单场中心，按行展平
```

## 规划点阵与曝光点阵怎样衔接

1. [轨迹规划页](../ui/scanning/scan_ui.py#L146) 调用 [scan.run()](scan.py#L595)，每场按 17 列 × 65 行求解。结果含场序 `fields`、轨迹 `trajectory`、曝光时刻 `time` 和几何残差 `nce`。
2. [晶圆曝光页](../ui/scanning/wafer_ui.py#L178) 指定 `grid="exposure"`，复用匹配的轨迹和补偿指令，在 13 列 × 19 行上重新计算高度、时刻与残差。也可直接调用 `scan.run(c, grid="exposure")`，它会先补算规划。`wafer_imaging` 不能直接接收第一步的 `plan`。
3. [wafer_imaging.py](wafer_imaging.py#L435) 调用[成像模块](../imaging/README.md)，先对狭缝各点的光强加权求和，再显影。`local()` 返回单点的 `image`、`developed` 和 `metrics`，不量化离焦。

需要全片分布时，调用 `wafer_imaging.run(c, grid)`。它按场、行、列展平计量数组，保留片外占位，可按 `focus_step` 量化离焦残差来复用计算。`grid["valid"]` 标记片内位置，计量结果的 `valid` 标记测量是否有效。

## 数据和指令从哪里来

- [wafer_inputs.py](wafer_inputs.py) 将面形、场中心、网格偏移和狭缝权重读成 `c["scan12c"]` 的更新字段。扫描狭缝的设置与局部曝光分开。内部平面坐标用 mm，高度用 nm，时间用 ms。[scatter_surface.py](scatter_surface.py) 负责 XYZ 散点插值或多项式拟合。
- [objective_matrix_io.py](objective_matrix_io.py) 读写标定矩阵，[objective_matrix.py](objective_matrix.py) 把镜组指令映射为波像差增量，[etc_optics.py](etc_optics.py) 计算物镜补偿。[mirror_series.py](mirror_series.py#L28) 从已有结果提取单场 46 通道时序，供回放和 CSV 导出。
