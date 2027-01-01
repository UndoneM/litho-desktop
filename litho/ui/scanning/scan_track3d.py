"""扫描规划双台轨迹。XY 为名义台坐标 (mm)，高度为台 Z 指令的负值 (nm)。"""
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from litho.scanning import stage_path

_INK = "#153858"
_FONT = ["Microsoft YaHei", "DejaVu Sans"]


def _paths(r, i, rs, local):
    """当前场包含进入该场的转场。保持各段的时间顺序，绘图时只反转 Z。"""
    xyz = slice(7, 10) if rs else slice(1, 4)
    scans, transfers, settles = [], [], []
    for j in ([i] if local else range(len(r["fields"]))):
        parts = stage_path.segments(r, j)
        for name, paths in (("transfer", transfers), ("settle", settles), ("scan", scans)):
            rows = parts[name]
            if name == "scan" or len(rows):
                paths.append(rows[:, xyz] * (1., 1., -1.))
    current = scans.pop(0 if local else i)
    return current, scans, transfers, settles


def _axes_box(ax, renderer):
    """按物理尺寸为轴名、标题和图例留白，窗口缩放后仍有效。"""
    w, h = ax.figure.get_size_inches()
    return Bbox.from_extents(.55/w, .76/h, 1-.85/w, 1-.30/h)


def _navigate(event):
    ax = event.inaxes
    if not getattr(ax, "_track_home", None):
        return
    aspect, elev, azim = ax._track_home
    if event.name == "scroll_event":
        ax._track_zoom = np.clip(ax._track_zoom * 1.13**np.clip(event.step, -20, 20), .45, 5.)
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
    points = np.vstack([current, *scans, *transfers, *settles])
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = hi-lo
    # 同列转场的 X 可能因浮点运算略有变化，不能放大为横向运动。
    flat = span <= (1e-10, 1e-10, 1e-7)
    padding = np.where(flat, .5, span*.055)
    # 恒高面拟合的舍入误差不应被放大成可见起伏，最小显示范围为 1 pm。
    padding[2] = max(span[2]*.055, (.001-span[2])/2)
    if fig.axes:
        fig.clear()
    compact = min(fig.get_size_inches()) < 4.5
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", proj_type="ortho", computed_zorder=False)
    ax.set_axes_locator(_axes_box)
    # XY 按行程比例显示，短轴留出刻度空间。Z 使用独立的 nm 量程。
    if flat[0]:
        aspect, elev, azim = (.25, 1., .65), 18, -24
    else:
        xy = span[:2] / max(span[:2])
        aspect = (*np.maximum(xy, .45), .8)
        elev, azim = 26, -48 if xy[0] < 1 else -42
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
    layer(transfers, "转场", "#c5681d", 1.25, "--", .55 if rs and not local else .9, 1)
    layer(settles, "稳定", "#8a49ac", 1.9, "-", .95, 3)
    ax.plot(*current.T, color="#3155ce", lw=2.6, label=f"第 {i+1} 场", zorder=4)
    # 空心起点避免遮住短稳定段。
    ax.plot(*current[0], marker="o", ms=7, color="#008766", mfc="none", mew=1.6,
            linestyle="none", label="扫描起点", zorder=5)
    ax.plot(*current[-1], marker="s", ms=7, color="#cf4761", mec="white",
            linestyle="none", label="扫描终点", zorder=5)

    # 三维轴的科学计数偏移文字会覆盖轴名，直接标注绝对坐标。
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    for k, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
        set_limits = (ax.set_xlim, ax.set_ylim, ax.set_zlim)[k]
        set_limits(lo[k]-padding[k], hi[k]+padding[k])
        if not flat[k]:
            bins = 2 if aspect[k] < .6 else (3 if compact else 5)
            axis.set_major_locator(MaxNLocator(nbins=bins, min_n_ticks=2))
        else:
            axis.set_ticks([(lo[k]+hi[k]) / 2])
        axis.set_pane_color((.94, .97, .99, .55))
        axis.line.set_color("#88a3bb")
        axis.set_label_text(("X / mm", "Y / mm", "−Z / nm")[k], color=_INK,
                            fontsize=9 if compact else 10)
        axis.labelpad = 0 if compact else 4
    ax.tick_params(labelsize=7 if compact else 8, colors=_INK, pad=0 if compact else 1)
    # 大基准下长刻度向外让位，避免压住轨迹或轴名。
    longest = max(len(t.get_text()) for t in ax.get_zticklabels())
    extra = max(0, longest-4)
    ax.tick_params(axis="z", pad=extra * 1.2)
    ax.zaxis.labelpad += extra * 2.5

    stage = "掩模台 RS" if rs else "晶圆台 WS"
    scope = "当前场" if local else "全程"

    def title(index, path):
        return f"{stage} · {scope} · 第 {index+1} 场扫描  −Z PV {np.ptp(path[:, 2]):.4g} nm"

    heading = fig.suptitle(title(i, current), y=.98, fontfamily=_FONT, fontsize=10, color=_INK)
    legend = fig.legend(loc="lower center", ncol=6, frameon=False, labelcolor=_INK,
                        prop={"family": _FONT, "size": 8},
                        columnspacing=.65, handlelength=1.25, handletextpad=.36)
    note = f"{stage} · 高度 = −z_{'rs' if rs else 'ws'}（nm） · 扫描含前后缓冲 · 双击复位"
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
