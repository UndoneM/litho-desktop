"""扫描规划双台轨迹。XY 为名义台坐标 (mm)，高度为台读数的负值 (nm)。"""
import numpy as np
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

_INK = "#153858"
_FONT = ["Microsoft YaHei", "DejaVu Sans"]


def _paths(r, i, rs, local):
    """按 CSV 的稳定、扫描与转场节点分段。单场从稳定段开始。"""
    fields = r["fields"]
    # scan.run 只在规划签名中保留物镜倍率。即使 RS 分担为零也有名义行程。
    mag = float(r["_signature"][0]["mag"] or 4.) if rs else 1.
    scans, transfers, settles = {}, [], []
    for j in ([i] if local else range(len(fields))):
        f = fields[j]
        y = r["trajectory"][j][:, 1]
        z = -r["stage_commands"][j][:, 3 if rs else 0]
        x = 0. if rs else f.x
        scans[j] = np.column_stack((np.full_like(y, x), mag*y if rs else f.y+y, z))
        if f.start > f.path[-3, 0]:
            settles.append(np.array([[x, mag*f.settle if rs else f.path[-3, 2], z[0]],
                                     scans[j][0]]))
        if not local and not rs and j:
            # CSV 只给出晶圆转场 XY，独立投影到底面，不补造 Z 或掩模台回程。
            transfers.append(f.path[:-3, 1:3])
    current = scans.pop(i)
    return current, list(scans.values()), transfers, settles


def _navigate(event):
    ax = event.inaxes
    if not getattr(ax, "_track_home", None):
        return
    aspect, elev, azim = ax._track_home
    if event.name == "scroll_event":
        ax._track_zoom = np.clip(ax._track_zoom * 1.13**event.step, .45, 5.)
    elif event.dblclick:
        ax.view_init(elev, azim)
        ax._track_zoom = 1.
    else:
        return
    ax.set_box_aspect(aspect, zoom=ax._track_zoom)
    event.canvas.draw_idle()


def draw(fig, r, i, mode):
    """在 Figure 中绘制 ws、rs、ws_field 或 rs_field，i 为零基场索引。"""
    if mode not in ("ws", "rs", "ws_field", "rs_field"):
        raise ValueError("未知双台轨迹视图")
    if not 0 <= i < len(r["fields"]):
        raise IndexError("场号越界")
    rs, local = mode.startswith("rs"), mode.endswith("_field")
    current, scans, transfers, settles = _paths(r, i, rs, local)
    points = np.vstack([current, *scans, *settles])
    lo, hi = points.min(axis=0), points.max(axis=0)
    if transfers:
        xy = np.vstack(transfers)
        lo[:2] = np.minimum(lo[:2], xy.min(axis=0))
        hi[:2] = np.maximum(hi[:2], xy.max(axis=0))
    span = hi-lo
    padding = np.where(span > 0, span*.055, .5)
    # 恒高面拟合的舍入误差不应被放大成可见起伏，最小显示范围为 1 pm。
    padding[2] = max(padding[2], (.001-span[2])/2)
    floor = lo[2]-padding[2]
    projections = [np.column_stack((xy, np.full(len(xy), floor))) for xy in transfers]
    if fig.axes:
        fig.clear()
    ax = fig.add_axes([.035, .085, .93, .81], projection="3d",
                      proj_type="ortho", computed_zorder=False)
    flat_x = span[0] == 0
    aspect = (.32 if flat_x else 1., 1.35 if flat_x else 1.1, .84)
    elev, azim = (18, -24) if flat_x else (29, -55)
    ax.view_init(elev, azim)
    ax.set_box_aspect(aspect)
    ax.mouse_init(pan_btn=[], zoom_btn=[])
    ax._track_home = aspect, elev, azim
    ax._track_zoom = 1.
    # 同一画布重复连接同一函数由 Matplotlib 去重，不持有已清除的坐标轴或计划。
    fig.canvas.mpl_connect("scroll_event", _navigate)
    fig.canvas.mpl_connect("button_press_event", _navigate)

    def layer(paths, label, color, width, style, alpha, order):
        if paths:
            lines = Line3DCollection(paths, colors=color, linewidths=width,
                                     linestyles=style, alpha=alpha, label=label,
                                     zorder=order)
            ax.add_collection3d(lines, autolim=False)
            return lines

    background = layer(scans, "扫描", "#007e83", 1.1, "-", .48 if rs else .8, 2)
    layer(projections, "转场 XY 投影", "#cb792f", 1., "--", .78, 1)
    layer(settles, "稳定示意", "#657794", 1.7, "--", .9, 3)
    ax.plot(*current.T, color="#3155ce", lw=2.6, label=f"第 {i+1} 场", zorder=4)
    for point, marker, color, label in ((current[0], "o", "#009772", "起点"),
                                         (current[-1], "s", "#cf4761", "终点")):
        ax.plot(*point, marker=marker, ms=7, color=color, mec="white",
                linestyle="none", label=label, zorder=5)

    for k, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
        set_limits = (ax.set_xlim, ax.set_ylim, ax.set_zlim)[k]
        set_limits(lo[k]-padding[k], hi[k]+padding[k])
        if span[k]:
            axis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        else:
            axis.set_ticks([lo[k]])
        axis.set_pane_color((.94, .97, .99, .55))
        axis.line.set_color("#88a3bb")
        axis.set_label_text(("X / mm", "Y / mm", "−Z / nm")[k], color=_INK, fontsize=10)
    ax.tick_params(labelsize=8, colors=_INK, pad=1)
    stage = "掩模台 RS" if rs else "晶圆台 WS"
    scope = "当前场" if local else "全程"
    def title(index, path):
        return f"{stage}  ·  {scope}    |    第 {index+1} 场  −Z 峰谷差 {np.ptp(path[:, 2]):.4g} nm"

    heading = fig.suptitle(title(i, current), y=.98, fontfamily=_FONT, fontsize=11, color=_INK)
    columns = 3 if fig.get_figwidth() < 6.7 and len(ax.collections) > 1 else 6
    legend = fig.legend(loc="lower center", ncol=columns, frameon=False, labelcolor=_INK,
               prop={"family": _FONT, "size": 9}, columnspacing=1.1, handlelength=1.7)
    notes = [f"{stage} · 高度 = −z_{'rs' if rs else 'ws'}（nm）"]
    if not local and len(r["fields"]) > 1:
        notes.append("RS 转场省略" if rs else "转场仅投影 XY，Z 缺失")
    if settles:
        notes.append("稳定段 Z 按入场值示意")
    notes.append("双击复位")
    note = " · ".join(notes)
    if background is not None:
        # 全程坐标范围和转场与场号无关。复用原始节点，保持扫描顺序及当前视角。
        paths = scans[:i] + [current] + scans[i:]
        line, start, end = ax.lines
        label = legend.get_texts()[-3]

        def select(index):
            path = paths[index]
            background.set_segments(paths[:index] + paths[index+1:])
            line.set_data_3d(*path.T)
            start.set_data_3d(*path[:1].T)
            end.set_data_3d(*path[-1:].T)
            line.set_label(f"第 {index+1} 场")
            label.set_text(line.get_label())
            heading.set_text(title(index, path))
            return note

        ax._track_mode = mode
        ax._track_select = select
    return note
