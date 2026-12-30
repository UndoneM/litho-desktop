# 扫描曝光 V1.4 · 轨迹规划接口

`scan_ui.edit(parent, c)` 打开轨迹规划，确认时返回完整新配置，取消时返回 `None`。`wafer_ui.edit(parent, c)` 打开晶圆曝光，可调用轨迹规划。两者共用扫描参数，均不修改传入配置。

- 用 `scan.options(c)` 读取补齐默认值的规划参数。它们独立于「曝光成像」的 `scan_on`、`scan_count` 等局部积分参数。
- [实测数据导入](INPUT_API.md) 提供面形、场中心、栅格和狭缝数据。[晶圆曝光](IMAGE_API.md) 使用 `scan.run` 的完整结果计算逐点成像。
- 规划仅给出几何补偿，不包含双台控制或反馈。

## scan.run(c, progress=None, cancel=None) -> dict

c 为主程序完整配置。progress(fraction,中文消息)，cancel() 为真抛 InterruptedError，输入问题 ValueError。默认 96 场 A，13 列 × 19 行，5 个缝内时间样本。结果只在内存中使用，不写入 c。

- r["fields"] 为按访问顺序排列的 Field 列表。f.x, f.y 为中心 mm，f.sign 为 +1 或 -1，f.entry, f.exit 为场内扫描起止 Y mm，f.start, f.end 为匀速扫描起止绝对时间 ms，f.transfer 为此前转场 ms，f.path 为 (P,3) 数组，列为绝对时间 ms、弧缝顶点晶圆 X 和 Y mm，包含转场与稳定段。
- r["x"], r["y"], r["valid"], r["height"], r["ma"], r["msd"] 均为 (F,R,13) 数组，依次为全片 X、Y mm、片内有效 bool、原始晶圆高度 nm、规划 NCEz MA 和 MSD nm。场、行、列索引均从 0 开始，行从 -Y 到 +Y，列从 -X 到 +X。无效指标为 nan。仅一个正权样本时 MSD 为 nan。
- r["pos"], r["weights"] 为 (S,) 缝内归一化 Y 位置（-1 到 1，按 Y 递增）和归一化曝光权重。r["nce"], r["time"] 均为 (F,R,13,S)，逐点逐样本的规划几何残差 nm 与绝对时刻 ms，片外 nan。样本轴同 pos，正扫时刻递减，反扫递增，勿再反转权重。NCE = 晶圆高度 − 初始基准 − ETC 补偿面，向上为正，与 CONTRACT.md 的向物镜为正同号。未加 c["focus"]、光学像差、振动等。
- r["reference"] 为初始基准 nm，r["total"] 为全程 ms，r["settings"] 为补齐默认值的扫描参数 dict。r["trajectory"][i] 为第 i 场匀速段 (N,5) 数组，列为绝对时间 ms、场内 Y mm、合成 Z nm、X 和 Y 方向高度斜率 μrad。
- scan.options(c) 返回扫描参数 dict，常用键 extent（"96"/"shift"/"87"/"single"）、mesh（行数）、speed（mm/s）、slit、sag（mm）、samples、sub、profile、mode（"plane"/"z"/"off"）。以结果数组形状为准。


## 数据导入和显示

- 以 [实测数据导入](INPUT_API.md) 的六类模板为准。自定义场序使用 extent="custom" 和 centers=[[cx_mm,cy_mm],...]，首场向 +Y。route="nn" 时会重排后续访问次序。
- surface="matrix" 用等距高度残差矩阵文本 matrix 进行最小二乘，叠加 bow。surface="xyz" 按片内 XYZ 测点文本 xyz 拟合。surface="poly" 使用 poly 文本，每行 i,j,c，基函数为 (X/150)^i (Y/150)^j。surface="flat" 为零平面。r["model"](X_mm,Y_mm) 返回原始面形模型高度 nm。
- 可选 grid 非空时附加 r["grid_dx"]、r["grid_dy"]，均为 (F,) 数组，场中心面内栅格误差 nm，独立显示，不参与 ETC 或成像。
- f.limited 表示已启用轴的样条控制系数发生过限幅。设为零的轴限值表示不参与拟合。
- 默认参数见 scan.DEFAULTS。全程时间包含场间转场、逐场等待、入退场缓冲和匀速扫描。扫描用 C⁵ 六次样条，名义转场用 C⁴ 九次 Bézier 曲线，未校验补偿叠加后的整机动态。曲线图和 CSV 仅报告匀速段的合成补偿。
