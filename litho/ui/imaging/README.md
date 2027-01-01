# 曝光成像

单焦面曝光和扫焦都由 [main.py](../../../main.py#L106) 的 `calculate()` 调用 [process.run()](../../imaging/process.py#L428)。空中像看 [optics.py](../../imaging/optics.py)，显影与线宽计量看 [resist.py](../../imaging/resist.py)，结果选点和剖面显示见[桌面界面](../README.md)。

| 任务 | 桌面操作 | 数据与计算 |
| --- | --- | --- |
| 编辑照明瞳、选择参考光源 | [source_ui.py](source_ui.py) 编辑照明点，[nxe_gallery.py](nxe_gallery.py) 选参考图，[pupil_view.py](pupil_view.py) 画瞳图和权重色标 | [source.py](../../imaging/source.py) 采样并分配权重，NXE 参考瞳见 [nxe3400.py](../../imaging/nxe3400.py) |
| 改波像差系数或拟合弧形视场 | [wave_ui.py](wave_ui.py) 处理表格、预览与应用 | [zernike.py](../../imaging/zernike.py) 合成波前、计算各视场系数和权重 |
| 编辑狭缝积分权重 | [slit_profile_ui.py](slit_profile_ui.py) 编辑一维分布，[slit_map_ui.py](slit_map_ui.py) 逐点编辑二维光强 | [slit_profile.py](../../imaging/slit_profile.py) 校验并重采样。启用二维光强时，局部成像和优化取 `slit_column` 指定列，[扫描曝光](../scanning/README.md)另读 `scan12c` |
| 生成 ±45° 线条 | [diagonal_ui.py](diagonal_ui.py) 预览并检查采样 | [diagonal_examples.py](../../imaging/diagonal_examples.py) 生成周期图形，[layout.py](../../imaging/layout.py) 栅格化 |
| 查看光子统计 | [metrology_ui.py](metrology_ui.py) 管理重复抽样、直方图和 CSV 导出 | 每次抽样调用 [resist.py](../../imaging/resist.py) 的 `develop()` 和 `measure()` |

## 衍射级次

[OrdersDialog.set_reader()](orders_ui.py#L484) 在三种模式间切换。它们共用 [Spectrum](orders_ui.py#L14) 频谱快照，切换时不会重算曝光。

- **严格衍射级次**　[StrictPanel](order_modes_ui.py#L203) 设置一维理想线栅参数，[strict_plot.py](../strict_plot.py) 绘制瞳图，[exact_orders.py](../../imaging/exact_orders.py) 求解析解。
- **频带积分**　[orders_ui.py](orders_ui.py#L77) 的 `Spectrum.bands()` 对实际版图频谱分带，[order_axes.py](../../imaging/order_axes.py) 定义方向和级次符号。[all_orders_ui.py](all_orders_ui.py) 显示全照明点瞳图并支持反查，功率投射见 [pupil_orders.py](../../imaging/pupil_orders.py)。
- **二维衍射级次**　[GridPanel](order_modes_ui.py#L441) 处理选格，[grid_orders.py](../../imaging/grid_orders.py) 对实际版图频谱分格并投射选中格。

验证模式切换用 [test_order_modes_ui.py](../../../tests/imaging/test_order_modes_ui.py)，核对狭缝权重是否传到曝光和优化用 [test_profile_transport.py](../../../tests/imaging/test_profile_transport.py)。[运行方法](../../../tests/README.md)
