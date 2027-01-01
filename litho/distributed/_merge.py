"""按全局像素格分箱，逐块校验并汇总。"""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
from PIL import Image

from ._storage import claim, save_json
from ._tiles import check, region

_FIELDS = ("mask", "image", "resist", "binary")


def _read(job, number, path):
    i, j, w, h = region(job, number)
    with np.load(path, allow_pickle=False) as tile:
        stats = json.loads(str(tile["stats"]))
        if (not isinstance(stats, dict) or not np.isfinite(stats["epe_nm"])
                or stats["epe_nm"] < 0 or not isinstance(stats["limited"], bool)
                or not isinstance(stats["hotspot"], bool)
                or (stats["mismatch_px"] and len(stats["peak_nm"]) != 2)):
            raise ValueError("分块计量无效")
        if (str(tile["batch_id"]) != job["batch_id"] or stats["tile"] != number
                or float(tile["pixel_nm"]) != job["pixel_nm"]):
            raise ValueError("分块不属于本批次或位置不匹配")
        arrays = {}
        for key in _FIELDS:
            a = tile[key]
            dtype = bool if key in ("mask", "binary") else np.float32
            if a.shape != (h, w) or a.dtype != dtype or not np.isfinite(a).all():
                raise ValueError("分块数组无效")
            arrays[key] = a
    delta = arrays["mask"] ^ arrays["binary"]
    missing = int(np.count_nonzero(delta & arrays["mask"]))
    if (stats["missing_px"] != missing or stats["mismatch_px"] != int(delta.sum())
            or stats["extra_px"] != stats["mismatch_px"]-missing):
        raise ValueError("分块计量与显影开口不符")
    return i, j, stats, arrays


def _bins(start, size, stride):
    first = start // stride
    edges = np.arange((first+1)*stride-start, size, stride)
    indices = np.r_[0, edges]
    return slice(first, first+len(indices)), indices


def _add(sums, arrays, i, j, stride):
    h, w = arrays["mask"].shape
    rows, y = _bins(j, h, stride)
    cols, x = _bins(i, w, stride)
    for key, a in arrays.items():
        if stride == 1:
            sums[key][rows, cols] = a
        else:
            b = np.add.reduceat(a, y, axis=0, dtype=np.float64)
            sums[key][rows, cols] += np.add.reduceat(b, x, axis=1)


def _normalize(sums, w, h, stride):
    # 首尾像素及跨分块的预览格都按实际参与的采样点数加权。
    widths = np.minimum(stride, w-np.arange(0, w, stride))
    heights = np.minimum(stride, h-np.arange(0, h, stride))
    for key, a in sums.items():
        a /= widths
        a /= heights[:, None]
        sums[key] = a.astype(np.float32)


def _digest(directory, cancel):
    digest = hashlib.sha256()
    for name in ("hotspots.csv", "preview.npz", "preview.png", "summary.json"):
        with (directory / name).open("rb") as stream:
            while data := stream.read(1 << 20):
                check(cancel)
                digest.update(data)
    return digest.hexdigest()


def _output(root, stage, job, sums, result, cancel):
    np.savez_compressed(stage / "preview.npz", **sums, bounds_nm=job["bounds_nm"],
                        pixel_nm=job["pixel_nm"], stride=job["preview_stride"])
    # PNG 原点在左上角，白色表示显影开口。NPZ 原点仍为左下角。
    Image.fromarray(np.rint(255*sums["binary"][::-1]).astype("uint8")).save(stage / "preview.png")
    save_json(stage / "summary.json", dict(result, batch_id=job["batch_id"],
                                          bounds_nm=job["bounds_nm"], pixel_nm=job["pixel_nm"],
                                          preview_stride=job["preview_stride"]))
    # 对相同的汇总内容幂等，修复重算若有差异则保留先前版本。
    digest = _digest(stage, cancel)
    dest = root / ("merged-" + digest[:24])
    if dest.exists():
        try:
            intact = _digest(dest, cancel) == digest
        except FileNotFoundError:
            intact = False
        if not intact:
            dest = root / ("merged-" + uuid4().hex)
    check(cancel)
    if not dest.exists():
        stage.rename(dest)
    return dict(result, summary=str(dest / "summary.json"), preview=str(dest / "preview.png"),
                preview_npz=str(dest / "preview.npz"), hotspots_csv=str(dest / "hotspots.csv"))


def assemble(root, job, paths, cancel, progress):
    w, h, stride = job["width_px"], job["height_px"], job["preview_stride"]
    shape = ((h+stride-1)//stride, (w+stride-1)//stride)
    sums = {k: np.zeros(shape, dtype=np.float64) for k in _FIELDS}
    total = job["total"]
    invalid = missing = extra = hotspots = limited = 0
    worst = None
    examples = []
    with TemporaryDirectory(dir=root, prefix=".merge-") as temp:
        stage = Path(temp)
        with (stage / "hotspots.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["tile", "x_nm", "y_nm", "epe_nm", "limited",
                             "missing_px", "extra_px", "hotspot"])
            for number, path in paths:
                check(cancel)
                if progress is not None and number % max(1, total//1000) == 0:
                    progress(.1+.85*number/total, f"正在校验和拼合 {number+1}/{total}")
                try:
                    i, j, stats, arrays = _read(job, number, path)
                except (BadZipFile, ZlibError, EOFError, KeyError, TypeError, ValueError) as exc:
                    # 隔离损坏的已发布文件，保留现场，交下次 work 补算。
                    with claim(root, number) as owned:
                        if owned:
                            path.rename(path.with_suffix(f".{uuid4().hex}.bad"))
                    invalid += 1
                    if len(examples) < 10:
                        examples.append(dict(tile=number, error=str(exc)))
                    continue
                _add(sums, arrays, i, j, stride)
                missing += stats["missing_px"]
                extra += stats["extra_px"]
                hotspots += stats["hotspot"]
                limited += stats["limited"]
                if stats["hotspot"] or stats["limited"]:
                    writer.writerow([number, *stats["peak_nm"], stats["epe_nm"], stats["limited"],
                                     stats["missing_px"], stats["extra_px"], stats["hotspot"]])
                if worst is None or stats["epe_nm"] > worst["epe_nm"]:
                    worst = stats
        check(cancel)
        if invalid:
            return dict(status="incomplete", done=total-invalid, missing=invalid,
                        invalid=invalid, errors=examples)
        _normalize(sums, w, h, stride)
        result = dict(status="complete", done=total, missing=0, hotspot_count=hotspots,
                      limited_tiles=limited, max_epe_nm=worst["epe_nm"], worst=worst,
                      missing_px=missing, extra_px=extra, mismatch_fraction=(missing+extra)/(w*h),
                      preview_shape=list(shape))
        return _output(root, stage, job, sums, result, cancel)
