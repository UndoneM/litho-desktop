# 光源与掩模优化

「优化前后对照」只展示已有结果。[optimization_ui.py](optimization_ui.py#L363) 的 `prepare_result()` 整理图像、指标和迭代记录，[Comparison.set_prepared()](optimization_ui.py#L676) 刷新面板。搜索策略和候选接受条件见 [optimize.run()](../../optimization/optimize.py#L240)。

| 要查的问题 | 源码入口 |
| --- | --- |
| 前后图的色标、缩放或迭代明细 | [_heat()](optimization_ui.py#L47) 生成热图，[_Zoom](optimization_ui.py#L217) 同步缩放前后图，[_history_table()](optimization_ui.py#L154) 列出每步决策。光源对照图和照明瞳编辑器共用 [pupil_view.py](../imaging/pupil_view.py)。 |
| 「显影偏差」图与指标表的错印面积不同 | [prepare_comparison()](../../../main.py#L178) 用 [replay_resist.py](../../optimization/replay_resist.py) 在设定剂量下做确定性显影。偏差图按原设计统计本次错印面积，表格优先显示优化器的 `before`、`after` 记录。 |
| 调整光源、边缘或辅助条的生成规则 | [illumination_solve.py](../../optimization/illumination_solve.py) 生成自由照明候选，[segment_opc.py](../../optimization/segment_opc.py) 处理成对长边，[assist_rules.py](../../optimization/assist_rules.py) 生成辅助条，[mask_rules.py](../../optimization/mask_rules.py) 检查掩模尺寸约束。 |
| 优化后如何复算工艺窗口 | [main.py](../../../main.py#L106) 的 `calculate()` 将优化后的光源和掩模交给 [process.py](../../imaging/process.py)，保留原版图作计量目标。辅助条在窗口内的显影检查见 [sraf_check.py](../../optimization/sraf_check.py)。 |
| 只采用光源、回到 CAD 或检查采样收敛 | [Window.adopt_source()](../../../main.py#L1042) 保留当前版图，[Window.edit_result()](../../../main.py#L1048) 通过 [layout.replay()](../../imaging/layout.py#L240) 回编掩模。「收敛检查」入口在 [fidelity.py](../../optimization/fidelity.py)。 |

只改面板可用 [test_optimization_ui.py](../../../tests/optimization/test_optimization_ui.py) 验证对照显示。改搜索或评分用 [test_optimize.py](../../../tests/optimization/test_optimize.py) 核对优化结果。[运行方法](../../../tests/README.md) · [返回桌面界面](../README.md)
