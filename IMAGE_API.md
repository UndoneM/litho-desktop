# 扫描曝光 V1.3 · 晶圆曝光接口

先用 `plan = scan.run(c)` 生成[轨迹规划结果](SCAN_API.md)，再用 `wafer_imaging.run` 计算地图，或用 `wafer_imaging.local` 复核片内单点。

## 地图与局部精算

- wafer_imaging.run(c, plan, progress=None, cancel=None, mask=None) -> dict。plan 为 scan.run 的完整返回值，mask 缺省 layout.raster(c)。不修改输入。progress(fraction, 中文消息)，cancel() 为真抛 InterruptedError。
- 输出 cd, ler, lwr, epe, focus, blur, valid, reason, error 均为按 plan 采样点原顺序展平的一维 ndarray。长度单位 nm。focus 为曝光加权平均离焦（含 c.focus），blur 为曝光期间离焦标准差（轴向虚化），error 为缓存近似引入的最大离焦偏差，非 CD 误差。valid 为测量有效布尔值，reason 为中文原因字符串。不可用指标 NaN。另有 stats 字典，含 points, unique（独立显影次数）, images（光学计算次数）, max_error, step；note 中文方法说明。
- wafer_imaging.local(c, plan, index, progress=None, cancel=None, mask=None) -> dict。index 为上述零基扁平索引。逐狭缝精算，返回 image 二维强度，developed 为 resist.develop 完整结果，metrics 为 resist.measure 完整结果，另有同名 cd/ler/lwr/epe/focus/blur/error/valid/reason 标量，focuses 一维各狭缝离焦 nm，weights 一维归一权重，note 中文说明。

## 采样与误差

- 扫描参数中的 `focus_step` 默认 0.1 nm，地图逐狭缝规划 NCEz 按此步长就近量化复用，0 精算。局部始终精算。按 c.target='both'/'H'/'V' 选择指标。随机显影沿用 c.stochastic_on 与固定 seed。

- 片外保留占位；stats.points 只统计片内点。focuses = NCEz + focus + pos × scan_tilt，focus 和 blur 均使用未量化值。只有一个正权样本时 blur 为 NaN。量化仅影响地图光强和显影，局部调用只接受片内索引。
- 轨迹规划的 `pos`、`weights` 取代「曝光成像」的扫描网格与权重。field_coeff 和可选 arc_delta（局部扫描积分点数 × 13 × 64）按等宽小区中心插值到 pos，横向漂移按 pos 缩放。无横向场差时各列共享波前。只使用规划 NCEz，未将场中心栅格偏移作为缝内运动。
- 两接口另含 motion（横向漂移相对均值的二维均方根，nm）及 effective_focus（近轴等效离焦，focus 减去 4√3 × 加权平均 Z4 / NA²，nm）。Z4 修正只用于诊断，全波前已进入光学传播。
