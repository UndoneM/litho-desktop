# 光源与掩模联合优化

[返回源码导航](../README.md) · [优化复算测试](../../tests/optimization/test_optimize.py)

[主程序](../../main.py#L122-L133) 把原设计 `goal` 传给 [optimize.run(c, mask, progress, cancel)](optimize.py#L240)。输入掩模是 `n × n`、振幅在 0 到 1 之间的实数矩阵。优化器把振幅 ≥ 0.5 的区域固定为期望印出的图形，按表中顺序执行已启用的步骤。

| 开关 | 每轮尝试的改动 |
| --- | --- |
| `smo_on` | 调整光源权重。[illumination_solve.py](illumination_solve.py) 在全瞳方格或参考环带上搜索，`smo_mode="locked"` 时只调整已亮方向的权重。 |
| `opc_on` | 修正主图形边缘（OPC）。[mask_rules.py](mask_rules.py) 生成受约束的候选并检查尺寸，规则锤头模式还会用 [segment_opc.py](segment_opc.py) 分段调整长边。 |
| `sraf_on` | 尝试添加亚分辨率辅助图形（SRAF）。[assist_rules.py](assist_rules.py) 提出矩形辅助条，辅助条参与成像，计量目标仍是原设计。 |

启用 OPC 或 SRAF 时，规则锤头和严格矩形模式要求二值掩模，并按倍率将最小线宽、间距和辅助条宽度从掩模侧 nm 换算为像素。自由探索跳过这三项检查。

优化器对候选方案重新[成像](../imaging/optics.py)和[显影](../imaging/resist.py)。只有平均损失下降，且目标区和全图的错印面积在标称和最坏工况下都没有增加，才会采纳。默认只评估标称焦面和剂量，设置离焦半幅 `opt_df`（nm）和相对剂量半幅 `opt_de` 后，最多评估九个工况。搜索结果不保证全局最优或可制造。

## 优化后怎样复核

- `history` 记录每一步是否采纳及误差。返回的 `mask` 已合并主图和辅助层，`sraf` 单独标出辅助区。主程序把 `source` 设为 `custom`，配上返回的 `source_points`，再调用 [process.run()](../imaging/process.py#L428)，传入 `target_mask=goal` 和 `assist_mask=sraf`。
- [sraf_check.py](sraf_check.py) 复查辅助区及周围一像素。有效剂量峰值超过显影阈值的 90% 时，该采样点判为不合格。这个检查只覆盖采样工况。
- [编辑优化版图](../../main.py#L1048)会保留原目标。此时可直接曝光或扫焦，想再次优化需先点「改用当前图为目标」。

查看优化前后的[显影对比](../../main.py#L178)时，[replay_resist.py](replay_resist.py) 负责复算显影。要判断网格、照明或狭缝采样是否够密，看[收敛检查](fidelity.py#L116)。
