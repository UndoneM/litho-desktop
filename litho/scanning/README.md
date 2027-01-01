# 扫描轨迹与晶圆曝光

[返回源码导航](../README.md) · [两套点阵的对照测试](../../tests/scanning/test_scan.py#L25)

同一块局部版图印在晶圆不同位置，面形和调平残差会改变实际离焦。这里先求各曝光场的运动轨迹，再逐点计算成像。只看轨迹和残差时，运行到 `plan` 即可。

```python
from litho.core import config
from litho.scanning import scan, stage_path, wafer_imaging

c = dict(config.defaults(), scan12c={"extent": "single", "segment_mm": 4.0})
plan = scan.run(c)
parts = stage_path.segments(plan, 0)             # 转场、稳定、匀速扫描
coeff = stage_path.stage_coefficients(plan, 0)  # 默认完整场 (10, 7, 12)
grid = scan.run(c, grid="exposure", planned=plan)
point = wafer_imaging.local(c, grid, 9 * 13 + 6)  # 单场中心，按行展平
```

## 规划点阵与曝光点阵怎样衔接

1. [轨迹规划页](../ui/scanning/scan_ui.py) 调用 [scan.run()](scan.py)，每场按 17 列 × 65 行求解。结果含场序 `fields`、轨迹 `trajectory`、曝光时刻 `time` 和几何残差 `nce`。
2. [晶圆曝光页](../ui/scanning/wafer_ui.py) 指定 `grid="exposure"`，复用匹配的轨迹和补偿指令，在 13 列 × 19 行上重新计算高度、时刻与残差。也可直接调用 `scan.run(c, grid="exposure")`，它会先补算规划。`wafer_imaging` 不能直接接收第一步的 `plan`。
3. [wafer_imaging.py](wafer_imaging.py) 调用[成像模块](../imaging/README.md)，先对狭缝各点的光强加权求和，再显影。`local()` 返回单点的 `image`、`developed` 和 `metrics`，不量化离焦。

需要全片分布时，调用 `wafer_imaging.run(c, grid)`。它按场、行、列展平计量数组，保留片外占位，可按 `focus_step` 量化离焦残差来复用计算。`grid["valid"]` 标记片内位置，计量结果的 `valid` 标记测量是否有效。

## V2.2 双台轨迹与系数

- [scan.py](scan.py) 用 `segment_mm` 限制每段长度（默认 4 mm，范围 0.5～40 mm）。每场从 `entry` 到 `exit`，含前后匀速缓冲，按 `ceil(abs(exit-entry)/segment_mm)` 等分，可超过 10 段。六次样条全场联合求解，向无观测的两端延续控制点一阶差分后限幅。内部段界保持 C⁵ 连续，端点允许非零导数。
- `curves[i]` 为 `(k,7,3)`，存合成面的 Z、X 斜率、Y 斜率。`stage_commands[i]` 保留匀速节点的双台 Z、P、R。[stage_path.py](stage_path.py) 的 `stage_coefficients` 返回 `(k,7,12)`，先 WS 后 RS，每台依次为 X、Y、Z、P、R、Yaw。两种系数均按段内 τ 升幂存放，正反扫均随时间从 0 到 1。
- `segments` 给出 `transfer, settle, scan` 三组 `(N,13)` 数组，首列绝对时间 ms，后接 12 轴。首场无转场，零等待无稳定段。转场与稳定段按端点状态衔接。轨迹图和轨迹 CSV 共用这些节点，XY 用 mm，Z 用 nm，角度用 µrad。单台高度绘图取 −Z，文件保留 Z 原指令。
- [stage_csv.write_coefficients](stage_csv.py) 单独导出匀速段的六阶系数，每段 12 行。转场和稳定段请读轨迹 CSV。详见[分段公式及文件格式](../../docs/SCAN_API.md#双台六轴轨迹与系数-csv)。

## 怎样检查缺测

`wafer_imaging.run` 的顶层计量按原目标汇总，`result["directional"]["H"]` 和 `["V"]` 各含 `cd, ler, lwr, epe, valid, reason`。`local` 用 `point["metrics"]` 读取分向结果。地图 `note` 和最终进度消息给出各方向有效点数及缺测提示。HV 共同目标可因一个方向失效而无读数。排查时仅统计片内点，分别查看各组有效标志和原因，跳过缺测值。方向图不改变晶圆曝光 CSV 的目标判据。详见[分方向计量与失效摘要](../../docs/IMAGE_API.md#分方向计量与失效摘要)。

## 数据和指令从哪里来

- [wafer_inputs.py](wafer_inputs.py) 将面形、场中心、网格偏移和狭缝权重读成 `c["scan12c"]` 的更新字段。扫描狭缝的设置与局部曝光分开。内部平面坐标用 mm，高度用 nm，时间用 ms。[scatter_surface.py](scatter_surface.py) 负责 XYZ 散点插值或多项式拟合。
- [objective_matrix_io.py](objective_matrix_io.py) 读写标定矩阵，[objective_matrix.py](objective_matrix.py) 把镜组指令映射为波像差增量，[etc_optics.py](etc_optics.py) 计算物镜补偿。[mirror_series.py](mirror_series.py#L28) 从已有结果提取单场 46 通道时序，供回放和 CSV 导出。
