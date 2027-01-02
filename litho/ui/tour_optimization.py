"""光源与掩模优化示教。只解说候选、验收和回编，不应用结果。"""

from PySide6.QtWidgets import QPushButton, QWidget

from .tour_imaging import diagnostics, preview


def steps(w) -> list[tuple[str, str, QWidget]]:
    items = w.settings.items
    locked = w.unlock.isVisible()
    compared = w.record and w.record.get("opt") is not None and w.tabs.isTabEnabled(2)
    mrc = next((b for b in w.settings.findChildren(QPushButton) if "（MRC）" in b.text()),
               items["mask_rule"])
    return [
        (
            "先确定用哪张图评分",
            ("当前锁定原目标，只能复测。若要重新优化，先保存配置，确认辅助图形也要印出后，才选「改用当前图为目标」。"
             if locked else
             "优化要让显影开口贴合原设计。H + V 线组可优先照顾横线或竖线，其他图案按全图评分。先试单项，再组合 SMO、OPC 和 SRAF，便于分辨改善来自哪里。"),
            w.unlock if locked else items["target"],
        ),
        preview(w),
        (
            "SMO｜让光从哪些方向照来？",
            "只勾「优化光源权重」可保持掩模不变。「已亮方向调权」只能改现有亮点的比例。"
            "选全瞳方格或参考环带时，可从均匀分布起步，也可映射现有照明，允许点亮新方向。",
            items["smo_mode"] if items["smo_on"].isChecked() else items["smo_on"],
        ),
        (
            "OPC｜补偿线端缩短",
            "勾选 OPC 后选掩模优化方法。分段 OPC 移动局部边缘，逆向光刻 ILT 用梯度提出二值候选，"
            "曲线 OPC 再平滑轮廓。都要用所选成像模型复核。",
            items["opc_method"] if items["opc_on"].isChecked() else items["opc_on"],
        ),
        (
            "SRAF｜辅助条不能印出来",
            "主图有开口没洗开时，可让程序在附近试加辅助条。逐工况检查辅助条和周围一格，"
            "这些位置不能显影，有效剂量也不能超过阈值的 90%。",
            items["sraf_on"],
        ),
        (
            "把掩模尺寸换算到晶圆",
            "要允许线端加宽，选「规则锤头」。只改矩形长宽，选「严格矩形」。"
            "最小线宽、净间距和辅助条宽按掩模侧填写，除以缩小倍率后向上取整到晶圆网格。「自由探索」跳过这三项。",
            items["mask_rule"],
        ),
        (
            "设置轮数和调权步数",
            "每轮依次调光源、改边缘、试辅助条，跳过未勾选项。没有改善时可能提前结束。"
            "「光源内迭代」只限制全瞳或环带搜索时每轮的调权步数。",
            items["rounds"],
        ),
        (
            "只看标称点，还是兼顾焦面和剂量？",
            "两项验证半幅都为零时，只检查标称点。「九工况复核」组合中心及 ±15 nm 的离焦和标称及 ±4% 的剂量。"
            "这九个点中最大的错印面积就是最坏错印。",
            items["opt_df"],
        ),
        (
            "运行联合优化，核对采纳条件",
            "至少勾选一项算法。运行后，候选要降低平滑损失，且目标区和全图的标称、最坏错印面积都不增加，才会被采纳。"
            "优化结束还会用最终掩模与光源复算工艺窗口。",
            w.opt,
        ),
        (
            "对照上下两排，定位多洗和少洗",
            ("配置已变更，图表仍为上次优化结果。" if w.stale else "")
            + "在「优化前后对照」中，上排是优化前，下排是优化后。选「显影偏差」，红色多洗、蓝色少洗，两者面积相加就是错印面积。"
            "单击图像可放大对照。",
            w.comparison.mode if compared else w.opt,
        ),
        (
            "从逐轮明细追查改动",
            "优化后点「逐轮明细」，按轮次看光源、主图边缘和辅助条哪些被采纳。"
            "若平均损失下降，仍要看最坏错印，再到「焦面 × 剂量」检查合格范围。",
            w.comparison.details if compared else items["rounds"],
        ),
        (
            "用制造规则检查复核最终图形",
            ("当前检查的是优化后的掩模，包含辅助条。" if compared and not w.stale else
             "现阶段检查当前版图。只有优化结果与设置一致时，才检查优化后的掩模。")
            + "这里的距离阈值用晶圆侧 nm。逐项定位窄缝、孤岛和孔洞，作为制造前初筛。",
            mrc,
        ),
        *diagnostics(w),
        (
            "只复核光源，保留当前版图",
            "优化完成后点「只采用优化光源」，把最终方向和权重带回曝光成像。"
            "保留当前版图和计量目标。保持焦面、剂量相同，重新曝光，查看只改照明能改善多少。",
            w.light_only,
        ),
        (
            "回编掩模，再按原目标曝光",
            "要一起复核光源和掩模，优化后选「编辑优化版图」。在 CAD 确认修改并应用，回到曝光成像核对原目标锁定状态。"
            "重扫焦面和剂量，特别检查线端、窄缝和辅助条。",
            w.use,
        ),
    ]
