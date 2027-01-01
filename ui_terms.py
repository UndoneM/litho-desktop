"""Short, shared explanations for the optical terms shown in the desktop UI."""

METRIC_TIPS = {
    'cd': '关键尺寸（CD，Critical Dimension）\n线条测线宽，圆点测直径。',
    'epe': '边缘位置误差（EPE，Edge Placement Error）\n显影边缘偏离目标边缘的距离。这里报告最大绝对值。',
    'dof': '焦深（DOF，Depth of Focus）\n最佳剂量下，包含最佳焦面的连续合格离焦区间的宽度。\n“≥”表示合格区延伸到扫焦边界。',
    'ler': '线边粗糙度（LER，Line Edge Roughness）\n描述单侧边缘起伏。这里按去除直线趋势后的 3σ 计算。',
    'lwr': '线宽粗糙度（LWR，Line Width Roughness）\n描述两侧边缘之间的宽度变化。这里按去除直线趋势后的 3σ 计算。',
}

PITCH_TIP = ('节距（Pitch）是相邻图形的中心距。规则线组沿垂直于线条的方向测量。\n'
             '节距 = 线宽（CD）+ 净间距（Space）。线栅占空比（Duty Cycle）= 线宽 ÷ 节距。')

FIELD_TIPS = {
    'gap': '净间距（Space）是相邻图形边缘之间的空隙。\n' + PITCH_TIP,
    'focus': '离焦（Defocus）是相对参考焦面的轴向偏移。这里设置扫焦区间的中心，最佳焦面由仿真结果确定。',
    'dose': '曝光剂量（Dose）是单位面积接收的曝光能量。',
    'epe_limit': METRIC_TIPS['epe'] + '\n设为 0 可关闭额外的 EPE 限值。自定义图形仍检查全图 EPE。',
    'na': '数值孔径（NA，Numerical Aperture）\n描述物镜在晶圆侧能接收多大角度范围的光。',
    'aberration_on': '波像差（Wavefront Aberration）\n按瞳面各处相对于参考波前的光程差计算相位变化。',
    'apo_on': '切趾（Apodization）\n用瞳边缘振幅控制物镜对不同角度光的透过权重。',
    'flare_on': '杂散光（Flare）\n部分光散射到周围，原来较暗的区域也会收到光。',
    'oob_on': '带外光（OOB，Out of Band）\n工作波段以外的光。这里用均匀背景近似它对图像的影响。',
    'jitter': '运动抖动的均方根值（RMS，Root Mean Square）\n这里用每个方向的高斯位移标准差描述运动模糊。',
    'smo_on': '光源与掩模联合优化（SMO，Source Mask Optimization）\n这个开关控制光源权重求解。只开这一项时，掩模不变。',
    'opc_on': '光学邻近效应校正（OPC，Optical Proximity Correction）\n调整掩模主图形，让显影轮廓更接近目标。',
    'sraf_on': '亚分辨率辅助图形（SRAF，Sub-Resolution Assist Feature）\n在主图形附近加入小图形来改善成像，同时检查辅助图形是否会印出。',
}


def cd_caption(pattern):
    if pattern == 'dot':
        return '目标直径（CD）/ nm', '关键尺寸（CD，Critical Dimension）\n这里指晶圆侧圆点的目标直径。'
    if pattern == 'custom':
        return '参考尺寸（CD）/ nm', ('参考尺寸（CD，Critical Dimension）\n自定义版图用它乘以相对公差来确定边缘误差容限，改变此值不会缩放版图。')
    return '目标线宽（CD）/ nm', '关键尺寸（CD，Critical Dimension）\n这里指晶圆侧的目标线宽，沿垂直于线条的方向测量。'


DOT_TIP = ('圆点阵列的 X、Y 节距相同，均为相邻圆心的距离。\n'
           '节距（Pitch）= 圆点直径（CD）+ 净间距（Space）。')


def pattern_summary(c):
    """Nominal design spacing, never a pitch inferred from an arbitrary mask."""
    if c['pattern'] not in ('H', 'V', 'HV', 'dot') or c['count'] < 2:
        return '', ''
    pitch = c['cd'] + c['gap']
    if c['pattern'] == 'dot':
        return f'节距（Pitch） {pitch:.9g} nm', DOT_TIP
    return f'节距（Pitch） {pitch:.9g} nm  ·  占空比 {c["cd"]/pitch:.2%}', PITCH_TIP
