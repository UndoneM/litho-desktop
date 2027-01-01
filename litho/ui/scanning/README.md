# 扫描曝光

- **轨迹规划与调焦调平**　[scan_ui.py](scan_ui.py#L146) 的 `_plan()` 调用 [scan.run()](../../scanning/scan.py#L595)，以 `grid="plan"` 求轨迹、补偿指令和几何残差。点阵和轨迹 CSV 见 [export_csv()](scan_ui.py#L206)。
- **晶圆曝光**　[Window.sync_scan()](../../../main.py#L852) 传递 `scan12c` 参数和已有规划。[wafer_ui.py](wafer_ui.py#L178) 的 `calculate()` 用 `grid="exposure"` 取曝光点，规划不匹配时由 `scan.run()` 重算。
- **地图与选点**　[Map](wafer_ui.py#L249) 处理选点，[Results.export()](wafer_ui.py#L212) 导出全片 CSV。[wafer_imaging.py](../../scanning/wafer_imaging.py#L435) 的 `run()` 计算全片数据，`local()` 对选点逐狭缝精算，不量化离焦。

| 任务 | 桌面操作 | 数据与计算 |
| --- | --- | --- |
| 导入面形、场布局或狭缝数据 | [scan_ui.py](scan_ui.py) 选文件、单位和模板 | [wafer_inputs.py](../../scanning/wafer_inputs.py) 读文件并换算单位，[scatter_surface.py](../../scanning/scatter_surface.py) 由 XYZ 散点构建面形 |
| 编辑二维狭缝光强 | [scan_ui.py](scan_ui.py) 复用 [slit_map_ui.py](../imaging/slit_map_ui.py)，扫描设置保存在 `scan12c` | [scan.py](../../scanning/scan.py) 的 `illumination()` 按场内 X 取权重，[slit_profile.py](../../imaging/slit_profile.py) 先逐列归一化再插值 |
| 修改物镜灵敏度矩阵 | [机台数据](../machine_ui.py)和扫描规划共用 [objective_matrix_ui.py](objective_matrix_ui.py) | [矩阵文件读写](../../scanning/objective_matrix_io.py)、[单位换算与场点响应](../../scanning/objective_matrix.py)和[光学补偿](../../scanning/etc_optics.py) |
| 切换三维视图或选场 | [scan_track3d.py](scan_track3d.py) 画双台轨迹，[scan_nce3d.py](scan_nce3d.py) 画 NCEz 残差点阵 | 轨迹和残差来自 [scan.py](../../scanning/scan.py) 的规划结果 |
| 拖动镜组回放时间轴 | [mirror_playback.py](mirror_playback.py) 同步[指令曲线](mirror_curves.py)与[六镜姿态](mirror_scene.py) | [mirror_series.py](../../scanning/mirror_series.py) 提取单场指令、按时间插值并导出 CSV |

验证地图选点和导出用 [test_wafer_ui.py](../../../tests/scanning/test_wafer_ui.py)，验证积分、离焦量化和缓存用 [test_wafer_imaging.py](../../../tests/scanning/test_wafer_imaging.py)。[运行方法](../../../tests/README.md) · [返回桌面界面](../README.md)
