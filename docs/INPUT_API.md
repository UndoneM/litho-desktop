# 扫描曝光 · 实测数据导入

本文保留 V1.96 的基线条件与接口说明。V2.0 新增的精度开关、成像 ETC 和参数示例见[精度与求解](V2_MODELS.md)，物理依据和交叉验证见[算法依据](V2_REFERENCES.md)。

`wafer_inputs` 的加载函数返回可序列化的 `scan12c` 参数增量。将增量合并到已有扫描设置，保留方案和场序等其他参数。文件解析、单位换算在导入时完成，片内筛选和面形建模在[轨迹规划](SCAN_API.md)时进行。要核对模型高度，在「单点曝光」选择「晶圆面形高度」并查看 XOZ 或 YOZ 截面。截面取规划网格上的模型值，原始散点请在导入数据中核对。

下例从仓库根目录读取 `wafer.csv`。文件的三列依次为 X、Y 和高度，建议使用表头 `x_mm,y_mm,z_nm`。

```python
from litho.core import config
from litho.scanning import wafer_inputs

c = config.defaults()
surface = wafer_inputs.load_surface("wafer.csv", mode="xyz", xy_unit="mm", z_unit="nm")
c.setdefault("scan12c", {}).update(surface, xyz_method="direct")
```

## 面形文件与单位

**先核对高度正方向。** 晶圆面形高度向上、靠近物镜为正，与离焦 f 同向。沿出射光传播方向为正的轴向位移满足 ΔZ = −f。若仪器按该光轴方向记录相对同一基准的表面位移，导入前将高度差换号。单位换算不会自动改变正方向。已经向上为正的高度保持原值。

例如测点比基准高 20 nm，合成台面补偿高度为 0，则 NCEz = +20 nm。若设定离焦为 +10 nm、扫描倾斜为零，该样本的 f = +30 nm，对应 ΔZ = −30 nm。面形文件只填高度，不叠加设定离焦或波前项。Z4 在[轨迹规划](SCAN_API.md#结果字段与符号)中按 `f_eff = f + 4√3 Z4/NA²` 参与近轴诊断。

`load_surface(path, *, mode="auto", xy_unit=None, z_unit=None, cancel=None, progress=None)` 支持 `auto, xyz, matrix, poly`。进度回调为 `progress(fraction, message)`，`cancel()` 为真时抛出 `InterruptedError`。格式、单位或数值错误通常抛出 `ValueError`。

**优先使用带单位的表头**，例如 `x_mm,y_mm,z_nm`。各列显式单位优先于函数参数，再使用下表默认值。支持 m、mm、um、μm、nm。导入后 X、Y 一律为 mm，高度、偏移和多项式系数一律为 nm。

| 输入 | 未指定单位时的 Python 接口行为 |
|---|---|
| 无表头三列 XYZ 数值表 | 默认 X、Y、Z 全为 m。已有 mm、nm 文件请显式传参 |
| 具名的 X、Y、Z 列 | X、Y 默认 mm，Z 默认 nm |
| 无坐标矩阵、多项式 | 高度及系数默认 nm，指数无量纲 |

仅在 `mode="auto"` 且两个单位参数都为 `None` 时，无头 XYZ 旧表若同时满足行数 ≤ 2000、X/Y 最大绝对值 ≥ 1、Z 最大绝对值 > 0.1，则按 mm、mm、nm 兼容读取。界面导入会显式传入两个单位选择框的值，初始均为 m。无单位文件请先核对选择框。

CSV 支持 UTF-8（可带 BOM）和 GB18030，分隔符可用逗号、分号、制表符或空白，忽略空行和以 `#` 开头的注释行。普通 MAT 由 scipy.io 读取，v7.3 由 h5py 读取根层数值数据集。可用单个数值表、具名列向量，或 X、Y 轴配 Z 或 DX、DY 矩阵（行对应 Y，列对应 X）。带坐标的矩阵按实际坐标展开。输入数值须有限。

## XYZ 直接插值与可选拟合

`surface="xyz"` 时，`xyz` 保存已换算的原始测点。最多 2000 行使用三列文本，更多时使用含 `format="xyz-f64le-base64"`、`count`、`data` 的字典，按行编码小端 float64。两种形式都能写入 JSON。`xyz_count(value)` 读行数，紧凑格式只检查元数据和编码长度。`xyz_array(value)` 解包为 `(N,3)` 数组。手写配置中的 XYZ 文本直接使用 mm、mm、nm，不再按文件规则推断单位。

`scan12c.xyz_method` 决定如何建模。模型使用半径 150 mm 内的测点，高度限 ±10⁸ nm。重复坐标不合并。导入成功后仍可能因片内点数或分布不足而无法建模。

| 方法 | 算法与限制 |
|---|---|
| `"direct"`（默认） | 至少 3 个片内点。用 cKDTree 找最近的至多 8 点，以距离平方的倒数加权。命中测点时直接取首个命中值，重合点不保证取平均。测区外仍按近邻估计。无需选择拟合阶数 |
| `"fit"` | 对 `(X/150)^i (Y/150)^j` 做等权最小二乘，采用分块 QR。`degree=d` 为总阶 2～6，默认 4。至少需 `(d+1)(d+2)/2` 个片内点，四阶至少 15 个。秩不足或分布退化时报错，可降阶或增加测点 |

旧工程兼容规则由 `scan.options` 执行。若 `surface="xyz"`，同时含 `mesh` 和 `degree`，且没有 `xyz_method` 和 `scheme`，则沿用旧版的 `"fit"`。需要直插时请显式写入 `xyz_method="direct"`。

`result["model"](x_mm, y_mm)` 返回高度 nm。散点模型的 `count` 是片内点数，`pv` 是片内原始高度峰谷差。直插时 `coeff=None`、`rms=0`，没有计算拟合残差。拟合时 `rms` 为片内拟合残差均方根 nm。两套网格共用模型，各自在查询位置求值。

## 其他面形与测量数据

- `mode="matrix"` 返回 `surface="matrix"`、矩阵文本和 `bow=0.0`。无坐标矩阵覆盖 X、Y 各 ±150 mm，首行 +Y，左列 −X，行列各 2～201，高度限 ±500 nm。三列矩阵请显式指定模式或以 `matrix_nm` 为表头。先拟合圆片内数据，秩不足时尝试完整矩阵，再叠加 `bow × ((X/150)² + (Y/150)²)`。
- `mode="poly"` 返回 `surface="poly"` 和 `poly` 文本。每行 `i,j,c_nm`，使用上述归一化基函数。指数为非负整数，总阶 ≤ 6，指数对不能重复，系数限 ±10⁸ nm。`surface="flat"` 可直接在配置中选择零平面。
- `load_layout(path, *, xy_unit="mm")` 返回 `extent="custom"` 和 `centers=[[x_mm,y_mm],...]`。中心不得重复，规划时检查每个 26 × 33 mm 场与晶圆有效相交且场间不重叠。
- `load_grid(path, *, xy_unit="mm", z_unit="nm")` 返回 `grid=[[x_mm,y_mm,dx_nm,dy_nm],...]`，偏移为实测减标称，坐标不得重复。`grid_offsets(grid,x,y)` 接受可广播的 mm 坐标，返回两个 nm 数组。三角形内线性插值，凸包外或退化时用最近邻。场中心偏移仅供显示，不改变轨迹、调焦或成像坐标。
- `load_slit(path)` 返回 `profile="custom"`、`samples=N` 和 `weights` 文本。按缝内 Y 从负到正提供 1～41 个非负值，至少一项为正。规划按 `sub=1/3/6` 等分每个样本的权重并归一化。
- `template_csv(kind)` 返回示例字符串，支持 `xyz, matrix, poly, grid, layout, slit`。可用 UTF-8 BOM 保存。
