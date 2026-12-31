"""扫描规划 NCEz 三维点阵。坐标为 mm，几何残差为 nm。"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection


_COLORS = LinearSegmentedColormap.from_list(
    "nce", ["#263c91", "#138ca9", "#55c89a", "#ffcf55", "#db462f"], N=257)
_INK = "#193b52"
_FONT = ["Microsoft YaHei", "DejaVu Sans"]


def _sample(z, good):
    """全片按场稀疏显示，另保留每场极值，含仅有少数有效点的边缘场。"""
    if good.sum() <= 12000:
        return good
    keep = np.zeros_like(good)
    rows = np.linspace(0, z.shape[1]-1, 11, dtype=int)
    cols = np.linspace(0, z.shape[2]-1, 9, dtype=int)
    keep[:, rows[:, None], cols] = True
    for j, mask in enumerate(good):
        indices = np.flatnonzero(mask)
        if indices.size:
            values = z[j][mask]
            keep[j].flat[indices[values.argmin()]] = True
            keep[j].flat[indices[values.argmax()]] = True
    return keep & good


def _mesh(ax, x, y, z, good):
    # 仅连接相邻的两个有效采样点。跳过缺测点，不能直接压缩行列。
    xyz = np.stack((x, y, z), axis=-1)
    segments = []
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        pair = good[a] & good[b]
        segments.append(np.stack((xyz[a][pair], xyz[b][pair]), axis=1))
    ax.add_collection3d(Line3DCollection(np.concatenate(segments),
                        colors="#37657870", linewidths=.55), autolim=False)


def _navigate(event):
    # Matplotlib 按函数去重，回调不持有已清除的坐标轴或规划结果。
    ax = event.inaxes
    if not hasattr(ax, "_nce_zoom"):
        return
    if event.name == "scroll_event":
        ax._nce_zoom = np.clip(ax._nce_zoom * 1.15 ** np.clip(event.step, -10, 10), .65, 6.)
    elif event.dblclick:
        ax.view_init(elev=34, azim=-58)
        ax._nce_zoom = 1.
    else:
        return
    ax.set_box_aspect(ax._nce_aspect, zoom=ax._nce_zoom)
    event.canvas.draw_idle()


def draw(fig, r, i, mode):
    """绘制全片或以第 i 场中心为原点的 NCEz，返回状态栏说明。"""
    if mode not in ("ma", "msd", "ma_field", "msd_field"):
        raise ValueError(f"未知 NCEz 视图 {mode}")
    local = mode.endswith("_field")
    key = mode.split("_")[0]
    label = "NCEz " + key.upper()
    field = r["fields"][i]
    scope = f"第 {i+1} 场 · 场心相对坐标" if local else "全片 · 晶圆坐标"
    section = slice(i, i+1) if local else slice(None)
    x, y, z, valid = (r[k][section] for k in ("x", "y", key, "valid"))
    good = valid & np.isfinite(z) & (x*x + y*y <= 150**2)
    count = int(good.sum())
    if fig.axes or fig.texts:
        fig.clear()
    if not count:
        reason = "无片内采样点" if not valid.any() else "无有效值"
        if key == "msd" and valid.any():
            reason += "，MSD 需要至少两个正权重样本"
        msg = f"{scope} · {label} {reason}"
        fig.text(.5, .5, msg, ha="center", va="center", color=_INK, family=_FONT)
        return msg

    values = z[good]
    lo, hi = float(values.min()), float(values.max())
    # 零极差时保留平面，避免 Matplotlib 自动拉伸到负 MSD。
    lower, upper = lo, hi
    if lo == hi:
        pad = max(.001, abs(lo)*.05)
        lower = max(0., lo-pad) if key == "msd" else lo-pad
        upper = hi+pad
    norm = Normalize(lower, upper)
    ax = fig.add_axes([.02, .07, .76, .85], projection="3d", proj_type="ortho",
                      computed_zorder=False)
    ax.view_init(elev=34, azim=-58)
    ax.set_title(f"{scope}   |   {label}", family=_FONT, color=_INK, fontsize=11)
    ax.set(xlabel="X / mm", ylabel="Y / mm", zlabel=f"{label} / nm")
    for axis, color in zip((ax.xaxis, ax.yaxis, ax.zaxis),
                           ("#f3f8fa", "#edf5f7", "#e5eff3")):
        axis.set_pane_color(color)
        axis.set_major_locator(MaxNLocator(5))
        axis.label.set_color(_INK)
    ax.tick_params(labelsize=8, pad=1, colors=_INK)
    if local:
        x, y = x-field.x, y-field.y
        _mesh(ax, x[0], y[0], z[0], good[0])
        bx, by = [-13, 13, 13, -13, -13], [-16.5, -16.5, 16.5, 16.5, -16.5]
        width, height = 13, 16.5
    else:
        t = np.linspace(0, 2*np.pi, 241)
        bx, by = 150*np.cos(t), 150*np.sin(t)
        width = height = 150
    ax.plot(bx, by, zs=lower, color="#597888", lw=1, zorder=0)
    shown = good if local or getattr(fig, "_all_nce", False) else _sample(z, good)
    dots = ax.scatter(x[shown], y[shown], z[shown], c=z[shown], cmap=_COLORS,
                      norm=norm, depthshade=False, marker="s", linewidths=0,
                      s=9 if local else 2.6, zorder=3)
    if not local and good[i].any():
        # 当前场边缘用实际片内点标记，场框不向晶圆外延伸。
        mask = good[i]
        p = np.pad(mask, 1)
        edge = mask & ~(p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1])
        ax.scatter(x[i][edge], y[i][edge], z[i][edge], facecolors="none",
                   edgecolors=_INK, depthshade=False, linewidths=.65, s=6, zorder=4)
    ax.set(xlim=(-width, width), ylim=(-height, height), zlim=(lower, upper))
    ax._nce_aspect = (width, height, .5*height)
    ax.set_box_aspect(ax._nce_aspect)
    bar = fig.colorbar(dots, cax=fig.add_axes([.84, .22, .024, .56]))
    bar.set_label(f"{label} / nm", fontsize=9, color=_INK)
    bar.ax.tick_params(labelsize=8, colors=_INK)
    bar.set_ticks([lo] if lo == hi else np.linspace(lo, hi, 5))
    ax._nce_zoom = 1.
    fig.canvas.mpl_connect("scroll_event", _navigate)
    fig.canvas.mpl_connect("button_press_event", _navigate)
    note = "MA 以晶圆向上为正" if key == "ma" else "MSD 为加权标准差"
    sampled = f"（显示 {shown.sum():,}）" if shown.sum() < count else ""
    return (f"{label} {lo:.5g} ～ {hi:.5g} nm · 有效 {count:,} 点{sampled} · "
            f"{note} · Z 按当前范围放大")
