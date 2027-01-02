"""V2.27 桌面后台文件操作。调用方持有只读快照并在 GUI 线程取得 QImage。

函数在调用线程同步执行。progress(fraction, message) 和 stop() 也在该线程调用。
保存成功时原子替换所选配置，导出始终新建目录。提交之后不再响应取消。
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import numpy as np

import litho.imaging.layout as layout
import litho.core.budget_export as budget_export
import litho.core.project_io as project_io
from litho.core.version import VERSION


_CHUNK = 512 * 1024


def _check(stop):
    if stop():
        raise InterruptedError("文件操作已取消")


def _report(progress, stop, fraction, message):
    _check(stop)
    progress(fraction, message)
    _check(stop)


def load_config(path, current, progress, stop):
    """沿用完整的项目校验、旧版迁移与网页版图继承规则。"""
    _report(progress, stop, 0., "正在读取并校验配置")
    result = project_io.load_config(Path(path), current)
    _report(progress, stop, 1., "配置校验完成")
    return result


def _json_chunks(value, encode):
    # 限制单次 C JSON 编码持有 GIL 的时间。大 XYZ 字符串分段转义，
    # 数值表按行分组，保留 Python 的浮点往返表示。
    if isinstance(value, dict):
        yield b"{"
        for i, (key, item) in enumerate(value.items()):
            if i:
                yield b","
            if not isinstance(key, str):
                if not isinstance(key, (int, float, type(None))):
                    raise TypeError("JSON 键类型无效")
                key = encode(key)
            yield encode(key).encode("utf8") + b":"
            yield from _json_chunks(item, encode)
        yield b"}"
    elif isinstance(value, str) and len(value) > _CHUNK:
        yield b'"'
        for i in range(0, len(value), _CHUNK):
            yield encode(value[i:i + _CHUNK])[1:-1].encode("utf8")
        yield b'"'
    elif ((isinstance(value, (list, tuple)) and value) or
          (isinstance(value, np.ndarray) and value.ndim and len(value))):
        first = value[0]
        if isinstance(first, np.ndarray):
            width = first.size
        else:
            width = len(first) if isinstance(first, (list, tuple)) else 1
        batch = max(1, min(512, 4096 // max(width, 1)))
        yield b"["
        for i in range(0, len(value), batch):
            if i:
                yield b","
            if batch == 1 and width > 4096:
                yield from _json_chunks(value[i], encode)
            else:
                yield encode(value[i:i + batch])[1:-1].encode("utf8")
        yield b"]"
    else:
        yield encode(value).encode("utf8")


def _write_json(path, value, stop, *, fingerprint=False):
    encode = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                              default=lambda a: a.tolist()).encode
    digest = hashlib.sha256() if fingerprint else None
    with path.open("wb") as stream:
        for chunk in _json_chunks(value, encode):
            _check(stop)
            stream.write(chunk)
            if digest is not None:
                digest.update(chunk)
    if digest is not None:
        return digest.hexdigest()


def save_config(path, c, progress, stop):
    """写入同目录临时文件，成功后替换用户指定的路径。"""
    path = Path(path)
    _report(progress, stop, 0., "正在保存配置")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        _write_json(stage, c, stop)
        _report(progress, stop, .98, "正在提交配置")
        os.replace(stage, path)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise
    progress(1., "配置已保存")
    return path


def _write_npz(path, arrays, progress, stop):
    """标准 NPY 成员，按原 dtype、字节序和存储顺序无损分块压缩。"""
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    total = max(1, sum(a.nbytes for a in arrays.values()))
    done = 0
    last = -1.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, a in arrays.items():
            _check(stop)
            if a.dtype.hasobject:
                raise ValueError("结果数组不能包含 Python 对象")
            header = np.lib.format.header_data_from_array_1_0(a)
            order = "F" if header["fortran_order"] else "C"
            with archive.open(name + ".npy", "w", force_zip64=True) as out:
                np.lib.format.write_array_header_1_0(out, header)
                if not a.nbytes:
                    continue
                for block in np.nditer(a, flags=["external_loop", "buffered"],
                                       order=order, buffersize=max(1, _CHUNK // a.itemsize)):
                    _check(stop)
                    out.write(block.tobytes())
                    done += block.nbytes
                    fraction = .25 + .60 * done / total
                    if fraction - last >= .005:
                        _report(progress, stop, fraction, "正在压缩结果数组 · " + name)
                        last = fraction


def _write_tables(folder, r, opt, stop):
    if "centroid_nm" in r:
        with (folder / "focus_centroids.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            table = csv.writer(stream)
            comparison = r.get("centroid_no_tmm_nm")
            lines = [k for k in ("h_center_nm","h_no_tmm_nm") if k in r]
            table.writerow(["focus_nm", "centroid_x_nm", "centroid_y_nm"] +
                           (["no_projection_tmm_x_nm", "no_projection_tmm_y_nm"] if comparison is not None else []) + lines)
            for i, (f, xy) in enumerate(zip(r["focus"], r["centroid_nm"], strict=True)):
                _check(stop)
                table.writerow([f, *xy] + (list(comparison[i]) if comparison is not None else [])
                               + [r[k][i] if np.isfinite(r[k][i]) else "" for k in lines])
    with (folder / "window.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        table = csv.writer(stream)
        names = ("cd", "ler", "lwr", "epe", "passed")
        table.writerow(["focus_nm", "dose_mJ_cm2", *names, "best", "sraf_peak_ratio"])
        for i, f in enumerate(r["focus"]):
            _check(stop)
            for j, d in enumerate(r["dose"]):
                table.writerow([f, d, *[r[k][i, j] for k in names], (i, j) == r["best"],
                                r["sraf_peak"][i, j] if "sraf_peak" in r else ""])
    if opt:
        with (folder / "illumination.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            table = csv.writer(stream)
            table.writerow(["stage", "sigma_x", "sigma_y", "weight"])
            for key in ("initial_source_points", "source_points"):
                for i, row in enumerate(opt[key]):
                    if i % 512 == 0:
                        _check(stop)
                    table.writerow([key, *row])
        _write_json(folder / "optimization.json", opt["history"], stop)
        with (folder / "exposure.json").open("rb") as src, (folder / "optimized_layout.json").open("wb") as dst:
            while chunk := src.read(_CHUNK):
                _check(stop)
                dst.write(chunk)


def export_results(folder, record, dev, focus, dose, image, progress, stop):
    """导出已完成的曝光快照并返回最终目录。image 为 GUI 线程传入的 QImage。"""
    folder = Path(folder)
    _report(progress, stop, 0., "正在导出曝光配置")
    stage = Path(tempfile.mkdtemp(prefix=".litho-", dir=folder))
    try:
        r, opt = record["result"], record["opt"]
        (stage / "run.log").write_text(record.get("log", ""), encoding="utf8")
        digest = _write_json(stage / "settings.json", record["original"], stop, fingerprint=True)
        summary = dict(version=VERSION, mode=record["kind"], settings_sha256=digest,
                       seconds=record["seconds"], selected_focus_nm=focus, selected_dose=dose,
                       best_indices=[int(x) for x in r["best"]] if r["found"] else None,
                       limits_nm=r["limits"], interpolated_nm=r.get("limits_interp"),
                       clipped=bool(r["clipped"]))
        if r.get("rcwa_reports"):
            summary["rcwa"] = "rcwa.json"
            _write_json(stage / "rcwa.json", r["rcwa_reports"], stop)
            if r.get("rcwa_convergence"):
                summary["rcwa_convergence"] = r["rcwa_convergence"]
                with (stage / "rcwa_sources.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                    table = csv.writer(stream)
                    fields = ("sx", "sy", "weight", "status", "cause", "required_order",
                              "order", "min_order", "limit", "tolerance", "effective_error",
                              "guard_order", "minimum_limit", "checked", "failed", "reused",
                              "strict_tiles", "total_tiles", "method", "backend")
                    table.writerow(("source_number", "json_index", *fields))
                    for i, row in r["rcwa_reports"].items():
                        _check(stop)
                        table.writerow((int(i)+1, i, *(row.get(k) for k in fields)))
        reports, metrics = budget_export.prepare(r, focus)
        if reports:
            _report(progress, stop, .08, "正在导出狭缝积分预算")
            summary["slit_budget"] = metrics
            _write_json(stage / "slit_budget.json", dict(selected_focus_nm=focus, **reports), stop)
            budget_export.write_tables(stage, reports, focus, lambda: _check(stop))
        pupil = r.get("pupil_energy")
        grids = ("axis", "source", "entrance", "exit")
        if pupil is not None:
            summary["pupil_energy"] = dict(
                file="pupil_energy.npz", **{k:v for k,v in pupil.items() if k not in grids})
        _write_json(stage / "summary.json", summary, stop)
        _report(progress, stop, .13, "正在保存复算配置")
        exposure = layout.replay(record) if opt else dict(record["c"])
        if exposure.get("mask_reference"):
            exposure["pattern"] = "custom"
        _write_json(stage / "exposure.json", exposure, stop)
        _report(progress, stop, .25, "正在保存结果数组")
        arrays = dict(mask=record["mask"], goal=record["goal"], sraf=record["sraf"],
                      images=r["images"], focus_nm=r["focus"], dose=r["dose"],
                      selected_nm=focus, selected_dose=dose, **dev)
        if pupil is None:
            _write_npz(stage / "arrays.npz", arrays, progress, stop)
        else:
            _write_npz(stage / "arrays.npz", arrays, lambda f,m:progress(.25+(f-.25)*.85,m), stop)
            _write_npz(stage / "pupil_energy.npz", {k:pupil[k] for k in grids},
                       lambda f,m:progress(.76+(f-.25)*.15,m), stop)
        _report(progress, stop, .86, "正在保存计量与优化结果")
        _write_tables(stage, r, opt, stop)
        _report(progress, stop, .95, "正在保存界面截图")
        if not image.save(str(stage / "overview.png")):
            raise OSError("无法保存界面截图")
        _report(progress, stop, .99, "正在提交导出目录")
        dest = folder / (time.strftime("Litho_%Y%m%d_%H%M%S_") + str(time.time_ns() % 1000000000))
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    except BaseException:
        shutil.rmtree(stage)
        raise
    progress(1., "导出完成")
    return dest
