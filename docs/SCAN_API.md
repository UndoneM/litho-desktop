# 扫描曝光 · 轨迹规划接口

本文保留 V1.96 的基线条件与接口说明。V2.0 新增的精度开关、成像 ETC 和参数示例见[精度与求解](V2_MODELS.md)，物理依据和交叉验证见[算法依据](V2_REFERENCES.md)。

## 规划视图与取值

「全片点阵」下拉切换「二维点阵 / 三维 NCE」，「扫描轨迹」下拉切换「二维轨迹 / 三维轨迹」。二维点阵和「单点曝光」共用 NCEz MA、NCEz MSD、等效离焦 MA、等效离焦 MSD，依次取 `ma, msd, focus_ma, focus_msd`。「单点曝光」另可选晶圆面形高度 `height`。MA 和高度保留正负，MSD 非负。

### 狭缝光强矩阵

在 `scan12c` 中设置 `slit_map_on=true`，`slit_map` 填 `samples` 行、13 列的非负相对光强。每行内从 X = −12 mm 到 +12 mm，间隔 2 mm。行序沿缝内 −Y 到 +Y，每列至少一个正值。每个 X 列只沿 Y 归一化，使本列权重之和为 1。17 列规划网格线性插值的是这些权重，任何一整列乘以正数都不会影响相邻列。各分区权重平分给 `sub` 个子采样。未启用矩阵时，所有列使用 `profile` 和 `weights` 给出的一维分布。

局部成像的同名字段位于顶层，行数取 `scan_count`，缝宽 `slit_width` 的单位为 mm，`slit_column` 从 1 编号，默认 7。两组参数独立保存。

### 单点曝光

点击左图选最近的片内规划点 `(i,j,k)`。用下拉菜单切换右图。

| 视图 | 横轴 | 纵轴与标记 |
|---|---|---|
| 时间曲线 | `time[i,j,k,:]` 按全程时刻升序显示（ms） | 始终为对应的几何 `nce`（nm），虚线为 `ma[i,j,k]`，灰柱为各时刻的归一权重 |
| XOZ 截面 | 固定 Y，取 `x[i,j,:]` | 当前指标的 `[i,j,:]` |
| YOZ 截面 | 固定 X，取 `y[i,:,k]` | 当前指标的 `[i,:,k]` |

截面用全片坐标（mm），Z 为指标值（nm）。保留当前场原采样位置，`valid` 为假或指标非有限处断线，不跨场插值。整条无有效值时提示「截面无有效数据」。这些视图只读取规划结果，不生成空中像或 13 × 19 曝光点阵。

### 三维规划视图

「三维轨迹」与「三维 NCE」复用同一次轨迹规划，无需先运行逐点曝光。拖动旋转、滚轮缩放，双击或点「重置视角」复位。全程图中高亮当前场，可用场号切换。XY 用 mm，Z 用 nm，竖向比例根据当前数据范围放大。

- 晶圆台名义坐标为 (场心 X, 场心 Y + 场内 y, −z_ws)。掩模台名义坐标为 (0, 倍率 × 场内 y, −z_rs)。高度从 stage_commands 的第 1、4 列取反，不再做倍率换算。CSV 的台指令仍用原符号。名义轨迹不含完整转角耦合、横向反馈和闭环误差。
- 规划结果仅提供晶圆侧转场 XY，图中以底面虚线投影表示。稳定段 Z 用扫描起点高度示意。未提供的独立掩模台转场和转场 Z 不做插值。
- 三维 NCE 采用每场 17 × 65 网格的几何残差 MA（光强加权均值，保留正负）及 MSD（加权标准差）。全片默认抽样显示并保留每场极值，勾选「全片全部点」显示所有有效点。统计始终使用全量有效点。单场以场心为 XY 原点，仅连接相邻有效样点，不跨场和缺测区插值。等效离焦另见二维视图。

## 调用约定

`scan.run(c, progress=None, cancel=None, *, grid="plan", planned=None)` 返回内存字典。主配置 `c` 中的 `scan12c` 保存扫描设置，`scan.options(c)` 补齐默认值并校验。输入错误通常抛出 `ValueError`，进度回调为 `progress(fraction, message)`，取消回调 `cancel()` 返回真时抛出 `InterruptedError`。

界面入口为 [`scan_ui.edit(parent, c)`](../litho/ui/scanning/scan_ui.py) 和 [`wafer_ui.edit(parent, c)`](../litho/ui/scanning/wafer_ui.py)。两者共用扫描设置，确认时返回新配置，取消时返回 `None`。

## 先规划，再按曝光位置求值

```python
from litho.core import config
from litho.scanning import scan

c = config.defaults()
c["scan12c"] = dict(extent="single", scheme="4", surface="matrix", bow=25.0)
planned = scan.run(c)
exposure = scan.run(c, grid="exposure", planned=planned)
assert exposure["planning"] is planned
assert planned["valid"].shape == (1, 65, 17)
assert exposure["valid"].shape == (1, 19, 13)
```

网格名称按列 × 行书写。数组按场、行、列存放。下表坐标相对场中心，单位 mm。

| `grid` | 每场点数 | X 列坐标 | Y 行坐标 | 用途 |
|---|---:|---|---|---|
| `"plan"`（默认） | 17 × 65 = 1105 | −12 到 12，步长 1.5 | −16 到 16，步长 0.5 | 求解轨迹和动态指令，统计规划残差 |
| `"exposure"` | 13 × 19 = 247 | −12 到 12，步长 2 | −9 到 9 的整数乘以 33/19 | 按曝光点重算高度、过缝时刻、残差和波前响应，供[晶圆成像](IMAGE_API.md)使用 |

旧工程的 `mesh` 载入后统一为 19，不能调节任一网格。`scan12c.grid` 是[实测面内偏移](INPUT_API.md)，与函数关键字 `grid` 无关。

曝光复用面形模型、基准、场序、样条、轨迹和动态指令。每个曝光点按自己的时刻求值，不从规划残差图插值。静态五镜始终以固定 13 列拟合，各网格按自身横坐标计算波前和灵敏度。返回的 `exposure["planning"]` 指向实际采用的规划。两份结果共享对象，请按只读使用。

只有 `grid="exposure"` 会检查 `planned`。省略、传入非规划结果或签名不匹配时，函数自动重新规划。签名包括补齐后的全部扫描设置（除 `focus_step`）及顶层 `mag, na, focus, scan_tilt, aberration_on, coeff, field_coeff, arc_delta, scan_count, drift_x, drift_y`。只改剂量、图形或离焦缓存步长可复用规划，仍需重新成像。修改波前或方案后请重新调用曝光网格接口。

## 四种 ETC 与无补偿对照

`scan12c.scheme` 使用字符串。默认 `"1"`。旧配置的 `mode="off"` 会转换为 `mode="plane"`，未显式指定方案时同时取 `scheme="0"`。

| `scheme` | 方案 | 台面拟合与物镜指令 |
|---|---|---|
| `"0"` | 无补偿 | 合成台面为零，保留初始基准、输入波前和设定焦移 |
| `"1"` | 仅双台 | 按晶圆高度减基准拟合合成台面 |
| `"2"` | 双台＋静态五镜 | 有界加权拟合静态波前修正，台面目标加入设定焦移、扫描倾斜和静态修正后的 Z4 等效项 |
| `"3"` | 双台＋动态五镜 | 在方案 2 上逐场求解 30 个刚体动态增量 |
| `"4"` | 双台＋动态五镜＋变形镜 | 在方案 3 的求解中加入 16 个变形镜通道（内置为 4 × 4，仅响应 Z4） |

`mode="plane"` 拟合 Z 和两个斜率，`"z"` 只拟合 Z。轴限值为零时该轴停用。`f.limited` 标记台面样条系数裁剪。动态求解考虑等效离焦、Z2/Z3 与漂移、正则化、行程、速率及首尾归零，迭代中的临时调焦量不写回台面。内置五镜灵敏度为教学模型，双台指令由合成平面分配得到。结果不能验证独立伺服跟踪、反馈误差或补偿后整机动力学。

## 物镜灵敏度矩阵

`c["scan12c"]["objective_matrix"]` 缺省或为 `None` 时沿用内置模型。自定义值是仅含 `units` 和 `values` 的字典。`values` 为有限实数嵌套列表，最后两维依次为 Fringe Z1–64 和指令通道，响应系数按晶圆侧 RMS nm 计。Z1 活塞保留在文件中，拟合与成像均忽略。

| `values` 形状 | 应用范围 |
|---|---|
| `(64,30)` 或 `(64,46)` | 所有位置共用一块矩阵 |
| `(5,13,64,30)` 或 `(5,13,64,46)` | 按缝内 Y、场内 X、Z、通道索引，各曝光场共用同一套标定 |

逐场表的外层 Y 为归一化缝内位置 −0.8、−0.4、0、0.4、0.8，内层 X 从 −12 到 +12 mm，步长 2 mm。仅自定义逐场表按这两轴双线性插值，越界轴取最近边界值。内置模型按连续 X 求值。将内置节点导出后再作为逐场表导入，非节点响应可能改变，进而影响规划指令。

- 前 30 列按 M1、M2、M3、M4、M6 逐镜排列，每镜依次为 Tx、Ty、Tz、Rx、Ry、Rz。30 列替换方案 2～4 的五镜响应，方案 4 保留内置 DM 和 `dm_gain`。46 列追加 DM01–16，方案 4 直接使用这 16 列，不再乘 `dm_gain`。方案 0、1 不调镜。
- `units="normalized"` 表示每单位标称行程的 nm 响应。每镜六轴标称行程依次为 100、100、50 nm 和 2、2、5 μrad。`units="physical"` 表示平移列用 nm/nm、转动列用 nm/μrad。DM 始终为 nm/单位指令。`etc.static` 和 `commands[i]` 中的五镜指令始终按标称行程计。

### 文件交换与最小示例

下例在项目根目录运行，取内置五镜的逐场样本，将 M1 的 Tx 响应放大 10% 后做单场规划。示例文件写入已有的 `tmp` 目录。

```python
from tempfile import TemporaryDirectory

from litho.core import config
from litho.scanning import objective_matrix as om, scan
from litho.scanning.objective_matrix_io import load, save

a = om.nominal()[..., :30].copy()
a[..., om.CHANNELS.index("M1_Tx")] *= 1.1
with TemporaryDirectory(dir="tmp") as folder:
    path = f"{folder}/objective.csv"
    save(path, om.make(a))
    spec = load(path)

c = config.defaults()
c["scan12c"] = dict(extent="single", scheme="4", objective_matrix=spec)
planned = scan.run(c)
```

`objective_matrix_io.save(path, spec)` 按扩展名保存原单位数值和通道数。`load(path, units="normalized")` 返回可直接写入工程的字典，文件内单位优先，参数仅为缺省单位。导入上限 16 MiB。文件可省略每块的 Z1 行，仅给 Z2–64，导入时自动在首行补零。直接构造工程字典须给足 64 行。

- CSV、TSV、TXT 使用 UTF-8。导出首行为 `# units=normalized` 或 `# units=physical`，表头为 `Z,M1_Tx,…`，逐场时前置 `Y_norm,X_mm`。每块按 Z1 到 Z64 排列，X 先变化。导入会核对所给标签和顺序。
- MAT 的实数数组名为 `S`，可附字符串 `units`。NPY 只存数值，物理单位文件应显式调用 `load(path, units="physical")`，以免误读。
- `objective_matrix.make(values, units="normalized")` 生成经校验的字典，`validate(spec)` 返回原值或抛出 `ValueError`，`matrix(spec)` 读取原单位的 float64 数组。`convert(values, src, dst)` 返回换算后的数组。`CHANNELS` 和 `SCALES` 分别给出 46 个通道名和换算因子。`nominal(dm_gain=.15)` 返回形状为 `(5,13,64,46)` 的归一化内置样本，后 16 列已含所给增益。

## 双台调焦与调平分配

`p = scan.options(c)` 中的 `p['share_z']` 对应网页 `shareZ`，表示掩模台（RS）分担合成 Z 和两个斜率的百分比。通过 `c["scan12c"]["share_z"]` 设置，范围 0～100，默认 15。取 0 时全部由晶圆台（WS）承担，取 100 时全部由掩模台承担。

`plan['stage_commands'][i]` 为第 i 场的双台指令数组，形状 `(T,6)`。T 为该场匀速段的轨迹节点数，时间取 `plan['trajectory'][i][:,0]`。六列依次为 `z_ws_nm, P_ws_urad, R_ws_urad, z_rs_nm, P_rs_urad, R_rs_urad`。物镜动态增量另见 `commands[i]`。

在同一节点，取轨迹最后三列为合成高度 S（nm）、X 方向斜率 A 和 Y 方向斜率 B（μrad）。令 β = share_z / 100，M 为缩小倍率 `c["mag"]`。按网页 `encode` 的符号约定，两台的指令均按 (Z, P, R) 排列。

```text
WS = (−(1−β)S, −(1−β)B, +(1−β)A)
RS = (   M²βS,    MβB,    −MβA)
```

折算到晶圆侧，Z 分量引起的几何离焦变化为 `z_ws_nm − z_rs_nm / M² = −S`。两个斜率也按相同比例互补。只改变 `share_z` 会改变两台各自的指令，合成补偿面和 NCEz 保持不变。

## 结果字段与符号

晶圆靠近物镜时离焦 f 为正，沿出射光传播方向的轴向位移为 ΔZ = −f。台面补偿已在 NCEz 中扣除。对每个缝内样本，先算传播离焦，再算近轴等效离焦（单位 nm）。

```text
NCEz = height − reference − 合成台面高度
f = NCEz + c["focus"] + pos × c["scan_tilt"]
f_eff = f + 4√3 × Z4 / NA²
```

Z4 为该位置和时刻的第四项 Fringe 系数（单位 RMS 基底，含所选方案的静态及动态响应）。正 Z4 增大等效离焦。若要抵消这一增量，所需的离焦改变量为负。[晶圆成像](IMAGE_API.md#轴向虚化横向波动与实际成像)用 f 和完整波前传播，等效离焦供补偿和诊断使用。

令 `F` 为场数，`R,C` 为当前网格行列数，`S = samples × sub`。默认 96 场 A、5 个缝内样本。`extent` 可选 `"96"/"shift"/"87"/"single"/"custom"`。首场向 +Y，`route="nn"` 可重排后续场。场序按访问顺序，行从 −Y 到 +Y，列从 −X 到 +X，索引从 0 开始。

- `grid, scheme, settings, model, reference, total` 分别为网格名、方案码、扫描设置副本、可调用面形模型、基准高度 nm、总时长 ms。`datum="center"/"zero"/"manual"` 分别取模型中心高度、零、`origin`。
- `x, y, valid, height, ma, msd, focus_ma, focus_msd` 形状均为 `(F,R,C)`。全片坐标单位 mm，`valid` 表示半径 150 mm 内含边界。高度和离焦统计单位 nm，片外为 NaN。可选 `grid_dx, grid_dy` 是各场中心偏移，形状 `(F,)`。
- `pos, weights` 为 `(S,)`，按缝内 Y 递增的小区中心归一化位置和中心列的归一化权重。`weights_by_x` 为 `(C,S)`，各列的权重和为 1。计算场内第 k 列的 MA、MSD 和成像时使用 `weights_by_x[k]`。`time, nce` 为 `(F,R,C,S)`，分别是绝对时刻 ms 和几何残差 nm，片外为 NaN。正扫样本时刻递减，反扫递增，无需翻转权重。
- `ma, msd` 是 NCEz 的曝光加权均值、标准差。`focus_ma, focus_msd` 对逐样本的 `f_eff` 做相同统计。仅一个正权样本时两种标准差均为 NaN。
- `fields[i]` 给出中心 `x,y`、方向 `sign`、场内起止 Y `entry,exit`、匀速段起止时刻 `start,end` 和此前转场耗时 `transfer`。`path` 为 `(P,3)` 的绝对时间、弧缝顶点全片 X、Y，含转场和稳定段。总时长包括转场、等待、缓冲和扫描。
- `curves[i]` 为合成台面样条，`trajectory[i]` 为匀速段 `(N,5)`，依次为时间 ms、场内 Y mm、Z nm、X 和 Y 方向斜率 μrad。`commands[i]` 在方案 0～2 为 `None`，方案 3、4 为同时间节点的 `(N,46)` 动态增量。前 30 列按 M1、M2、M3、M4、M6 各 Tx、Ty、Tz、Rx、Ry、Rz 排列，后 16 列仅方案 4 启用。
- `etc` 在方案 0、1 为 `None`。其余方案的 `etc.static` 为 30 项静态指令，已计入 `etc.wave`，形状 `(C,S,64)`。`etc.sensitivity` 形状为 `(C,S,64,46)`，用于把动态增量映射到波前。

## 单场镜组时序

```python
from litho.scanning import scan
from litho.scanning.mirror_series import build_series, sample_at, save_csv

# 场序从 0 开始，时间按整片扫描的绝对毫秒计。
planned = scan.run({"scan12c": {"extent": "single", "scheme": "4"}})
t, q = build_series(planned, 0, 'total')
mid = sample_at(t, q, (t[0] + t[-1]) / 2)
save_csv('field001_total.csv', t, q, 'total')
```

`component` 取 `static`、`dynamic` 或 `total`。`build_series` 输出的两份数组独立于求解结果。`t` 为严格递增的 `(N,)` 时间数组，`q` 为完成单位换算的 `(N,46)` 指令。五面刚体镜的每组六列依次乘 100、100、50 nm 和 2、2、5 µrad，DM01–16 保留单位指令。无相应指令时补零。M5 是固定参考，不占导出列。`sample_at` 在相邻节点间线性插值，超出范围时取最近的端点。`save_csv` 使用带 BOM 的 UTF-8，首列为 `absolute_time_ms`，其余列名含通道、单位和所选分量。切换播放速度及显示倍率不改变 CSV 样本。原始 `commands` 仍是动态增量，静态修正已在 `etc.wave` 中，计算波前时需避免重复叠加。
