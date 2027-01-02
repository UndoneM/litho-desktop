# 扫描曝光 · 轨迹规划接口

V2.28 按每场实际匀速行程等分，提供[双台六轴轨迹与系数 CSV](#双台六轴轨迹与系数-csv)。精度开关和成像 ETC 见[精度与求解](V2_MODELS.md)，物理依据见[算法依据](V2_REFERENCES.md)。

只改 `rcwa_workers` 不会改变规划或曝光的物理输入。新工程默认 20，手动可用 1～64，0 表示自动。原规划和晶圆图可以复用，改变物理模型、截断阶数或容差时仍须重算受影响的结果。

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

### 扫描轨迹与三维视图

「二维轨迹」左图始终显示晶圆台名义 XY。右图以本场匀速扫描起点为 0 ms，金色为进入本场的转场，灰色为稳定段，青色为匀速扫描，虚线标记扫描段边界。切换合成面、晶圆台 WS 或掩模台 RS 可分别查看高度和两向斜率，或单台的 −Z、P、R。

「三维轨迹」与「三维 NCE」复用同一次轨迹规划。拖动旋转、滚轮缩放，双击或点「重置视角」复位。全程图中高亮当前场，可用场号切换。

- 三维轨迹可选双台的全程或当前场。当前场包含进入该场的转场和稳定段。匀速扫描时，WS 坐标为 `(场心 X, 场心 Y + 场内 y, −z_ws)`，RS 为 `(0, M × 场内 y, −z_rs)`，M 为缩小倍率。XY 用 mm，高度用 nm，竖向采用独立比例。标题中的峰谷差只统计所选场的扫描段。
- 两种轨迹图均使用 `stage_path.segments`。**只有单台高度绘图取负**。合成补偿高度与 CSV 中的原始台指令各自保持原符号。名义轨迹不含闭环反馈和实际跟踪误差。
- 三维 NCE 采用每场 17 × 65 网格的几何残差 MA（光强加权均值，保留正负）及 MSD（加权标准差）。全片默认抽样显示并保留每场极值，勾选「全片全部点」显示所有有效点。统计始终使用全量有效点。单场以场心为 XY 原点，仅连接相邻有效样点，不跨场和缺测区插值。等效离焦另见二维视图。

## 调用约定

`scan.run(c, progress=None, cancel=None, *, grid="plan", planned=None)` 返回内存字典。主配置 `c` 中的 `scan12c` 保存扫描设置，`scan.options(c)` 补齐默认值并校验。输入错误通常抛出 `ValueError`，进度回调为 `progress(fraction, message)`，取消回调 `cancel()` 返回真时抛出 `InterruptedError`。

界面入口为 [`scan_ui.edit(parent, c)`](../litho/ui/scanning/scan_ui.py) 和 [`wafer_ui.edit(parent, c)`](../litho/ui/scanning/wafer_ui.py)。两者共用扫描设置，确认时返回新配置，取消时返回 `None`。

## 先规划，再按曝光位置求值

```python
from litho.core import config
from litho.scanning import scan

c = config.defaults()
c["scan12c"] = dict(extent="single", scheme="4", surface="matrix", bow=25.0, segment_mm=4.0)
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

只有 `grid="exposure"` 会检查 `planned`。省略、传入非规划结果或签名不匹配时，函数自动重新规划。签名涵盖生效的扫描设置（含 `segment_mm`）、面形、物镜矩阵、倍率、波前、焦移、漂移及追迹等输入。`scan12c.focus_step` 控制地图的离焦量化与缓存复用，不参与规划签名。关闭成像 ETC 时，仅改剂量或图形可复用规划。开启 `image_etc_on` 后，固定剂量、版图、源、计量目标和成像模型也参与签名。修改这些输入后请重新调用曝光网格接口。

**几何复核**　以 `scan.run({})` 的默认 96 场 A 为例，规划有 90,744 个片内点，曝光网格有 20,272 个片内点，总时长约 14,541.13 ms。片内点数与[显影后可测点数](IMAGE_API.md#分方向计量与失效摘要)分开统计。

## 成像 ETC 权重与返回值

在配置顶层开启 `image_etc_on` 后，`image_cd_weight`、`image_epe_weight`、`image_focus_weight`、`image_msd_weight` 分别调节线宽偏差、边缘偏差、等效离焦 MA 和垂向虚化 MSD。新建工程的默认值为 1、1、0.05、0.05。载入已保存 MA 权重且尚无 MSD 字段的旧工程，补入 MSD 权重 0。四项均须非负，启用时至少一项大于零。权重参与规划签名。

规划结果的 `image_etc.quality_weights` 按 `cd/epe/ma/msd` 记录。比较 `baseline` 和 `optimized` 下的 `ma_rms_nm`、`msd_rms_nm` 及三类损失 `image_cost`、`ma_cost`、`msd_cost`。`unresolved_points` 统计只有一次有效受光的点，计算 MSD 的 RMS 时排除这些点。全部不可估时该 RMS 为 NaN。`moment_fields` 统计采用新加权拟合或动态调镜候选的场数，`protected_fields` 记录因新增不可测点而拒绝过候选的场数。曝光复用同一份规划报告。另取 `focus_ma` 和 `focus_msd` 可看当前网格逐点结果。

## 四种 ETC 与无补偿对照

`scan12c.scheme` 使用字符串。默认 `"1"`。旧配置的 `mode="off"` 会转换为 `mode="plane"`，未显式指定方案时同时取 `scheme="0"`。

| `scheme` | 方案 | 台面拟合与物镜指令 |
|---|---|---|
| `"0"` | 无补偿 | 合成台面为零，保留初始基准、输入波前和设定焦移 |
| `"1"` | 仅双台 | 按晶圆高度减基准拟合合成台面 |
| `"2"` | 双台＋静态五镜 | 有界加权拟合静态波前修正，台面目标加入设定焦移、扫描倾斜和静态修正后的 Z4 等效项 |
| `"3"` | 双台＋动态五镜 | 在方案 2 上逐场求解 30 个刚体动态增量 |
| `"4"` | 双台＋动态五镜＋变形镜 | 在方案 3 的求解中加入 16 个变形镜通道（内置为 4 × 4，仅响应 Z4） |

`mode="plane"` 拟合 Z 和两个斜率，`"z"` 只拟合 Z。轴限值为零时该轴停用。`f.limited` 标记合成面样条控制点发生限幅。动态镜组求解考虑等效离焦、Z2/Z3 与漂移、正则化、行程和速率。首尾回零约束针对镜组动态增量，迭代中的临时调焦量不写回台面。上表为基础方案，开启成像 ETC 后还会按固定剂量的焦面查表结果比较候选轨迹。结果不能验证独立伺服跟踪、反馈误差或补偿后整机动力学。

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

## 匀速扫描的等分与外拓

`scan12c.segment_mm` 是单段最大长度，默认 4.0 mm，范围 0.5～40 mm。对 `f = planned["fields"][i]`，取场内 Y 行程 `L = abs(f.exit - f.entry)`，每场独立计算 `k = ceil(L / segment_mm)`，等分后每段长 `L/k`，历时 `f.duration/k`。L 包括裁剪后的曝光范围、两端的弓高与半缝宽、入场和退场匀速缓冲。转场及稳定等待单独计时。总行程可超过 40 mm，段数可超过 10。默认完整场为 39.5 mm，等分 10 段，每段 3.95 mm。

`planned["curves"][i]` 的形状为 `(k, 7, 3)`，按扫描时间、幂次 0～6、合成面分量 `(Z, sx, sy)` 排列。Z 用 nm，斜率用 µrad（数值等于 nm/mm）。对第 j 段（从 0 起），用晶圆侧场内坐标 y 或全程绝对时间 t 求值。

```text
y_start = f.entry + j × (f.exit − f.entry) / k
y_end   = f.entry + (j + 1) × (f.exit − f.entry) / k
t_start = f.start + j × f.duration / k
t_end   = f.start + (j + 1) × f.duration / k
τ = (y − y_start) / (y_end − y_start) = (t − t_start) / (t_end − t_start)
q(τ) = c0 + c1 τ + … + c6 τ⁶
```

反扫时 `y_end < y_start`，τ 仍从 0 增至 1。整场归一化进度为 `(j + τ)/k`。最后一个出口用末段 τ = 1。系数对应无量纲的 τ，按时间求 d 阶导数时还要除以该段时长的 d 次方。

整场共用六次均匀 B 样条，内部段界保持 C⁵ 连续。按片内正权样本的过缝时刻联合拟合，平滑项惩罚控制点二阶差分。对两端缺少观测的区域，延续相邻控制点的一阶差分向外补齐控制点，再按 `z_limit, x_limit, y_limit` 限幅。扫描入口和出口允许非零速度及高阶导数。为避免欠约束外拓发散，平滑系数设为零时仍保留边缘曲率约束。坡面先验通过中心化坐标估计，仅余一行或一列有效点时，对应不可辨识的倾角取零。缓冲内的值属于模型外拓，不能当作新增测点。

## 双台调焦与调平分配

`p = scan.options(c)` 中的 `p['share_z']` 对应网页 `shareZ`，表示掩模台（RS）分担合成 Z 和两个斜率的百分比。通过 `c["scan12c"]["share_z"]` 设置，范围 0～100，默认 15。取 0 时全部由晶圆台（WS）承担，取 100 时全部由掩模台承担。

`planned["stage_commands"][i]` 为零基场索引 i 对应的双台指令数组，形状 `(T,6)`。T 为该场匀速段的轨迹节点数，时间取 `planned["trajectory"][i][:,0]`。六列依次为 `z_ws_nm, P_ws_urad, R_ws_urad, z_rs_nm, P_rs_urad, R_rs_urad`。物镜动态增量另见 `commands[i]`。

在同一节点，取轨迹最后三列为合成高度 Z（nm）、X 方向斜率 sx 和 Y 方向斜率 sy（μrad）。令 β = share_z / 100，M 为缩小倍率 `c["mag"]`。两台的指令均按 (Z, P, R) 排列，P 绕 X，R 绕 Y。

```text
WS = (−(1−β)Z, −(1−β)sy, +(1−β)sx)
RS = (   M²βZ,    Mβsy,    −Mβsx)
```

折算到晶圆侧，Z 分量引起的几何离焦变化为 `z_ws_nm − z_rs_nm / M² = −Z`。由两台指令还原斜率时，`sx = R_ws − R_rs/M`，`sy = P_rs/M − P_ws`。只改变 `share_z` 会改变两台各自的指令，合成补偿面和 NCEz 保持不变。

## 双台六轴轨迹与系数 CSV

```python
from litho.scanning import stage_path, stage_csv

# 使用上文的 planned，Python 场索引从 0 开始
parts = stage_path.segments(planned, 0)
coeff = stage_path.stage_coefficients(planned, 0)
assert coeff.shape == (len(planned["curves"][0]), 7, 12)
assert parts["transfer"].shape == (0, 13)
stage_csv.write_coefficients("scan_coefficients.csv", planned)
```

`stage_coefficients(r, i)` 返回匀速段的 `(k, 7, 12)` 升幂系数，段界和 τ 与合成面相同。末维先 WS 后 RS，各为 `X, Y, Z, P, R, Yaw`。X、Y 为名义位置（mm），Z 为原始指令 `z_ws, z_rs`（nm），三个角为 µrad。RS 的 X 和两台的 Yaw 为零。即使某台分担比例为零，仍保留其名义 XY 运动。

`segments(r, i)` 按下表返回三个浮点数组，每行先列全程绝对时间 `t_ms`，再列上述 12 轴。各段形状为 `(N, 13)`，空段为 `(0, 13)`。相邻非空段均保留共用端点，拼接为严格递增时间序列时应只保留一次交界节点。

| 键 | 范围与衔接 |
|---|---|
| `transfer` | 从上一场扫描出口到本场稳定段起点。首场为空。名义 XY 按九次 Bézier 连接，RS 的 Y 按场内坐标独立连接。Z、P、R 根据两端位置和一至四阶时间导数衔接，必要时缩短端部导数项作用区间并加密采样，保持 C⁴ 连续。 |
| `settle` | 从本场扫描入口向前推算 `wait` ms。Y 保持匀速，Z、P、R 向前延续最多一个扫描分段的时长，更早部分保持常值。`wait=0` 时为空，转场直接连到扫描入口。 |
| `scan` | 从 `entry` 到 `exit`，含前后缓冲。沿用 `trajectory[i]` 的时间节点及 `stage_commands[i]` 的双台指令。 |

规划页提供四种 CSV，均使用带 BOM 的 UTF-8。界面在后台写入同目录临时文件，成功后替换目标文件。

- **导出点阵 CSV** 逐点输出规划网格坐标、片内标志、面形高度、几何 NCEz 与等效离焦的 MA、MSD 及方案信息。
- **导出轨迹 CSV** 按场和阶段输出 `segments` 的全部节点。原 16 列顺序不变，`X_mm, Y_mm` 为 WS 名义坐标，`Z_nm, X斜率_μrad, Y斜率_μrad` 为合成面。转场和稳定段按双台指令折回晶圆侧。原有 `z_ws_nm, P_ws_urad, R_ws_urad, z_rs_nm, P_rs_urad, R_rs_urad` 保留，方案列后追加 `X_ws_mm, Y_ws_mm, Yaw_ws_urad, X_rs_mm, Y_rs_mm, Yaw_rs_urad`。以上 22 列保持顺序，末尾加一列 `类型`。
- **导出指令 CSV** 按 `scan12c.command_hz` 在独立的全局时钟上求双台六轴参考值。只影响导出，不影响场序、指令曲线、NCEz 或曝光积分。
- **导出六阶系数** 调用 `stage_csv.write_coefficients(path, result, progress=None, cancel=None)`。仅导出匀速扫描，每段 12 行，按场、段、台、轴排列。`field_id, segment_id` 从 1 起，`y_start_mm, y_end_mm` 为晶圆侧场内 Y，`t_start_ms, t_end_ms` 为绝对时间。按 `unit` 读取 `c0` 至 `c6`。末列 `1/n` 等于本场的 `1/k`，用于换算整场进度，无需乘到段内多项式上。取消抛出 `InterruptedError`，原文件保留。

六阶系数表的 17 列按以下顺序写入，`stage` 取 `WS` 或 `RS`，`axis` 取上述六轴名。

```text
field_id,segment_id,stage,axis,unit,y_start_mm,y_end_mm,t_start_ms,t_end_ms,c0,c1,c2,c3,c4,c5,c6,1/n
```

### 固定控制周期的双台指令

```python
from litho.scanning import stage_sampling
hz = 10000
n = stage_sampling.sample_count(planned, hz)
written = stage_sampling.write_commands("scan_commands.csv", planned, hz)
assert written == n
```

两函数的 hz 均可省略，缺省时读取规划快照中的 command_hz，旧工程取 10,000 Hz。可传 10～1,000,000 的整数。界面导出时使用当前输入值。write_commands 还接收 progress(fraction, text) 和 cancel() 回调。按块写入，取消抛出 InterruptedError，保留旧文件。高频全片导出前请查看预计行数，并确认磁盘空间充足。

```text
sample_id,time_ms,field_id,phase,segment_id,tau,X_ws_mm,Y_ws_mm,z_ws_nm,P_ws_urad,R_ws_urad,Yaw_ws_urad,X_rs_mm,Y_rs_mm,z_rs_nm,P_rs_urad,R_rs_urad,Yaw_rs_urad,frequency_hz,扫描标识计数器,类型
```

- 第 k 拍 t = 1000 k / hz 毫秒，k 从 0 至 floor(total_ms × hz / 1000)。首场从稳定段起点开始，零等待时从扫描入口开始。全程不重置时钟，结束时刻若落在两拍之间就不补点。采样频率低时，短阶段可能没有任何一拍。
- 每个区间含起点、不含终点，恰好采到全程终点时保留最后一行。扫描段按系数表的 t_start_ms 和 t_end_ms 归一化求 τ，反扫同样从 0 走向 1。场号及段号从 1 起，转场归目标场。稳定和转场的 segment_id 与 tau 为空。扫描段直接求六次多项式，其他时刻按与 segments 相同的限幅和九次曲线求值。
- 仅定频指令表增加倒数第二列 `扫描标识计数器`。本场从扫描入口到出口的实际采样行数记为 n，含匀速外拓，不含稳定和转场。令 a 是首个扫描拍号，b 是扫描区间之后的第一个拍号，则 n = b − a。转场为 0，稳定为 n。扫描第 k 拍（全局拍号）的值为 b − k，含当前拍，依次为 n、n−1、…、1。新场单独计算，反扫仍按时间递减，换分段不重置。若该场没有落在扫描区间的整拍，n 为 0。不要用时长乘频率四舍五入，末场终点和非整拍边界都会影响行数。
- 指令和轨迹节点表的最后一列 `类型` 统一按 WS 的 Y 轴分类。匀速扫描（scan）为 0，扫描前匀速稳定（settle）为 3。转场时根据九次曲线的解析导数判断。vY · aY < 0 为 1（减速缓冲），vY · aY > 0 为 2（加速转场）。换向点和极值点取右侧状态，轨迹节点表保留的转场终点取左侧状态。不能按时间中点切分或按速度正负判别。
- 默认 wait = 6 ms、10 kHz。首场第 0～59 拍为类型 3，第 60 拍进入类型 0。零等待时没有类型 3。类型 0 包含匀速外拓区间，不能直接用作光源开关。
- 此表供离线参考输入，未加入伺服、采样保持或跟踪误差。它不包含物镜驱动命令，也不模拟整机起步和最终制动。

## 结果字段与符号

晶圆靠近物镜时离焦 f 为正，沿出射光传播方向的轴向位移为 ΔZ = −f。台面补偿已在 NCEz 中扣除。对每个缝内样本，先算传播离焦，再算近轴等效离焦（单位 nm）。

```text
h = sag × (x / 13)² + pos × slit / 2
NCEz = height − reference − (Z + sx × x + sy × h)
f = NCEz + c["focus"] + pos × c["scan_tilt"]
f_eff = f + 4√3 × Z4 / NA²
```

x 是场内 X，h 是晶圆点相对弧缝顶点的 Y 偏移，均用 mm。将该点的场内 Y 减去 h，得到曝光时刻的扫描位置，在此求值 `Z, sx, sy`。Z4 为该位置和时刻的第四项 Fringe 系数（单位 RMS 基底，含所选方案的静态及动态响应）。正 Z4 增大等效离焦。若要抵消这一增量，所需的离焦改变量为负。[晶圆成像](IMAGE_API.md#轴向虚化横向波动与实际成像)用 f 和完整波前传播，等效离焦供补偿和诊断使用。

令 `F` 为场数，`R,C` 为当前网格行列数，`S = samples × sub`。默认 96 场 A、5 个缝内样本。`extent` 可选 `"96"/"shift"/"87"/"single"/"custom"`。首场向 +Y，`route="nn"` 可重排后续场。场序按访问顺序，行从 −Y 到 +Y，列从 −X 到 +X，索引从 0 开始。

- `grid, scheme, settings, model, reference, total` 分别为网格名、方案码、扫描设置副本、可调用面形模型、基准高度 nm、总时长 ms。`datum="center"/"zero"/"manual"` 分别取模型中心高度、零、`origin`。
- `x, y, valid, height, ma, msd, focus_ma, focus_msd` 形状均为 `(F,R,C)`。全片坐标单位 mm，`valid` 表示半径 150 mm 内含边界。高度和离焦统计单位 nm，片外为 NaN。可选 `grid_dx, grid_dy` 是各场中心偏移，形状 `(F,)`。
- `pos, weights` 为 `(S,)`，按缝内 Y 递增的小区中心归一化位置和中心列的归一化权重。`weights_by_x` 为 `(C,S)`，各列的权重和为 1。计算场内第 k 列的 MA、MSD 和成像时使用 `weights_by_x[k]`。`time, nce` 为 `(F,R,C,S)`，分别是绝对时刻 ms 和几何残差 nm，片外为 NaN。正扫样本时刻递减，反扫递增，无需翻转权重。
- `ma, msd` 是 NCEz 的曝光加权均值、标准差。`focus_ma, focus_msd` 对逐样本的 `f_eff` 做相同统计。仅一个正权样本时两种标准差均为 NaN。
- `fields[i]` 给出中心 `x,y`、方向 `sign`、场内起止 Y `entry,exit`、匀速段起止时刻 `start,end` 和此前转场耗时 `transfer`。`path` 为 `(P,3)` 的绝对时间、弧缝顶点全片 X、Y，含转场和稳定段。总时长包括转场、等待、缓冲和扫描。
- `curves[i]` 为合成台面分段升幂系数 `(k,7,3)`，`trajectory[i]` 为匀速段 `(N,5)`，依次为时间 ms、场内 Y mm、Z nm、X 和 Y 方向斜率 μrad。`commands[i]` 在方案 0～2 为 `None`，方案 3、4 为同时间节点的 `(N,46)` 动态增量。前 30 列按 M1、M2、M3、M4、M6 各 Tx、Ty、Tz、Rx、Ry、Rz 排列，后 16 列仅方案 4 启用。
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
