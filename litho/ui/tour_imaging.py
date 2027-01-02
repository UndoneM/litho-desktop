"""曝光成像示教。优化页复用光路预览和曝光结果的读法。"""

from PySide6.QtWidgets import QPushButton, QWidget


def model_settings(w):
    return w.precision_bar.findChild(QPushButton, "details")


def preview(w):
    return (
        "瞳面预览｜先看光从哪里来",
        "「瞳面预览」先用热图看能量集中在哪些方向。切到「切趾分布」单看物镜各处能通过多少光。"
        "要看掩模衍射和物镜传输，再点「当前快照精算」补算入瞳、出瞳。原曝光结果会保留。",
        w.pupil_preview,
    )


def diagnostics(w):
    """只有报告和入口都在时才指向结果按钮。旧记录可能只有部分报告。"""
    result = w.record["result"] if w.record else {}
    run = w.opt if w.mode == 1 else w.once
    sweep = w.opt if w.mode == 1 else w.run
    details = model_settings(w)
    check = next((b for b in w.editables if b.text() == "收敛检查" and b.isVisible()), details)
    selected = w.record and w.displayed is not None and not w.stale and not w.refresh_failed
    pupil = result.get("pupil_energy") is not None and w.pupil_btn.isVisible()
    blur = "slit_budget" in result and w.budget_btn.isVisible()
    drift = "centroid_nm" in result and w.drift_btn.isVisible()
    verdict = result.get("rcwa_convergence")
    ready = verdict and w.rcwa_btn.isVisible()
    if ready:
        status = verdict.get("headline", "")
        action = {
            "unconfirmed": "选「未确认权重最大」查原因。若有有效增阶记录，再用「有效误差最大」定位变化最明显的方向。",
            "confirmed": "已检查的复谱达标。仍需比较实际成像，尤其是接近公差边界的线条。",
            "unchecked": "未检查的源不能算作已确认。固定阶可改用自适应重算。仅有解析背景时，没有可比较的增阶记录。",
        }.get(verdict.get("status"), "点选光源查看实际阶数和判定原因。")
        reading = f"{status}。{action}" if status else action
    else:
        reading = ("在「模型设置」启用 RCWA，重算并生成报告后，结果栏才有「RCWA 判定」。"
                   "按光源看已确认、未确认和未检查的照明权重，先复核未确认源中最亮的方向。")
    return [
        (
            "瞳面能量｜沿光路比较功率",
            ("「瞳面能量」沿用上次曝光的实际掩模和光源。" if pupil else
             f"运行「{run.text()}」后，在结果栏找「瞳面能量」。")
            + "用「共用色标」比较照明、入瞳和出瞳。「原始光点」可核对级次位置，「切趾分布」单看透过率。均值闭合差比较预测值和首焦面的实际平均光强。",
            w.pupil_btn if pupil else run,
        ),
        (
            "光学虚化｜分清偏移和展宽",
            ("在当前焦面点「光学虚化」。" if blur else "曝光后在结果栏点「光学虚化」。")
            + "先看满瞳近轴估计。各点同向平移会改变均值，位置分散才会增大点间虚化。"
            "要核对实际图案，设好扫焦范围后再点「逐点衍射复算」。",
            w.budget_btn if blur else run,
        ),
        (
            "穿焦漂移｜追踪亮度重心",
            ("点「穿焦漂移」，看相对参考焦面的 ΔX、ΔY。" if drift else
             "将离焦半宽设为正值，至少取两个焦面。算完后在结果栏点「穿焦漂移」。")
            + "全图重心受图形变形和裁切影响，单线位置另看截面。若提供对照，可仅关闭六镜投影镀膜复算同一组焦面。",
            w.drift_btn if drift else sweep,
        ),
        (
            "RCWA 判定｜按光强权重读报告",
            reading + "权重占比不能换算成线宽误差。",
            w.rcwa_btn if ready else details,
        ),
        (
            "怎样才算增阶收敛？",
            "自适应须覆盖显著频谱峰，主峰后连续两次有效增阶的通光复谱变化都满足容差。余量不足可提高上限。"
            "分区和混合只检查实际求解的严格块。一块未通过，该源就计入未确认权重，且只计一次。拼接误差需另查。",
            w.rcwa_btn if ready else details,
        ),
        (
            "用两个固定阶数复核成像",
            "启用 RCWA 后打开「收敛检查 → RCWA 增阶复核」。"
            + ("沿用所选点的实际掩模和照明。" if selected else "使用当前设置的标称点。")
            + "基准阶需覆盖通光级次，复核阶更高。比较光强差、CD、EPE 和工艺判定。两阶接近仍不能证明收敛。",
            check,
        ),
    ]


def steps(w) -> list[tuple[str, str, QWidget]]:
    items = w.settings.items
    locked = w.unlock.isVisible()
    image = w.record is not None and not w.refresh_failed and w.tabs.isVisible()
    sweep = image and w.tabs.isTabEnabled(1)
    return [
        (
            "先认清要印出的图案",
            ("当前锁定原目标。曝光用回编后的实际掩模，计量仍对照原设计。只有确认要把辅助图形也作为目标时，才点「改用当前图为目标」。"
             if locked else
             "从「H + V 线组」开始，左边看横线，右边看竖线。新建工程示例的线宽和净间距各为 32 nm，相邻线中心距为 64 nm。自绘图案可用「版图 CAD」。"),
            w.unlock if locked else items["pattern"],
        ),
        (
            "先确认网格能分清边缘",
            "版图边长除以网格边数，就是每格对应的晶圆尺寸。先看最窄线条能占几格，再用「采样诊断」检查分辨率和边界留白。"
            "加密网格后可比较线宽是否稳定。",
            items["n"],
        ),
        (
            "选照明，再检查实际采样",
            "在「物镜与照明」选环形等照明模式，也可从 3400B 参考图谱选取。"
            "「照明瞳」能编辑方向和权重。改变照明后，留意横线和竖线是否都能分开。",
            items["source"],
        ),
        preview(w),
        (
            "按任务选择计算模型",
            "快速模式可先检查图案，工程模式计入偏振和膜系。研究掩模衍射时，在「模型设置 → RCWA 掩模」启用 RCWA。"
            "先核对通光所需阶数，再为自适应增阶留出余量。",
            model_settings(w),
        ),
        (
            "检查波像差和扫描漂移",
            "勾选「波像差」，在「波像差 Z64」核对各视场系数。若想单独看过缝运动的影响，可固定系数，只改变横向漂移半幅，"
            "再比较同一焦面下的开口和虚化。",
            items["aberration_on"],
        ),
        (
            "给狭缝各位置分配剂量",
            "启用「狭缝积分」后，先按光强合成各点的像，再显影。用「逐点编辑」设置二维光强时，"
            "曝光和优化只取「局部曝光列」，沿 Y 归一化。扫描全片要在「狭缝与 ETC」另设。",
            items["profile"] if items["scan_on"].isChecked() else items["scan_on"],
        ),
        (
            "先约定什么算合格",
            "以 32 nm 线宽为例，相对公差 0.1 允许 28.8 到 35.2 nm。线组要查偏差最大的单线，不能只看平均值。"
            "自绘图案则用参考尺寸乘相对公差来限制边缘误差。",
            items["tolerance"],
        ),
        (
            "固定焦面和剂量试印一次",
            "退出示教后，确认「中心离焦」和「剂量」，再点「单焦面曝光」。它只算这一个工况，仍保留已启用的狭缝积分。"
            "先看显影开口能否分开，再决定怎样扫焦。",
            w.once,
        ),
        (
            "沿金线检查显影边缘",
            ("设置已改动，图表和结果栏仍对应上次计算。重算后再判断。" if w.stale else "")
            + "在「成像与计量」中，金线标出目标边界。点图选截面，量竖线选「沿 X」，量横线选「沿 Y」。"
            "线宽 CD 合格时，仍要看边缘位置误差 EPE 是否超限。",
            w.view.direction if image else items["epe_limit"],
        ),
        (
            "沿光轴观察图案怎样失焦",
            "曝光后把截面方向切到「XOZ 空中像」或「YOZ 空中像」。扫焦结果可直接查看各焦面。"
            "只有单焦面时，点「计算轴向截面」再补算。这里观察的是空中像，显影边界仍要回到平面图核对。",
            w.view.direction if image else items["focus_steps"],
        ),
        (
            "设定扫焦范围",
            "以中心离焦 0 nm、半宽 80 nm、9 个焦面为例，从 −80 到 +80 nm 每隔 20 nm 取一点。"
            "要包含中心，选奇数个焦面。先粗扫定位，再缩小范围。",
            items["focus_span"],
        ),
        (
            "选剂量，再运行扫焦",
            "只看离焦的影响可选「固定剂量」。想找横线和竖线都能印准的区间，选「自动搜索」或「指定范围」，"
            "再点右下角的「运行扫焦」。只有指定范围需要填上下限。",
            items["dose_mode"],
        ),
        (
            "从工艺窗口选点复查",
            ("到「焦面 × 剂量」选「工艺窗口」。" if sweep else "运行扫焦后，打开「焦面 × 剂量 → 工艺窗口」。")
            + "点格子回看显影图。没有合格点时，候选点仍超差。焦深触边可扩大范围重扫。"
            "「采用当前点」才把选中的焦面和剂量写回设置。",
            w.analysis.tabs if sweep else w.run,
        ),
        *diagnostics(w),
        (
            "保留本次结果和后续设置",
            "「导出结果」保存这次计算的结果和当前查看的工况。「保存配置」记录当前输入。"
            "改过参数时，先核对结果栏是否仍是上一次曝光，再决定是否重算。",
            w.export_btn if image else w.file_actions[1],
        ),
        (
            "把局部条件用于全芯片分块",
            "定好焦面和剂量，再开「全芯片分块」。选择 GDS、顶层和图层，检查版图，设核心边长与重叠。"
            "在空目录生成一次任务，各机共用该目录启动 Worker，全部完成后合并。改参数后需重新打开工具。",
            w.chip_btn,
        ),
    ]
