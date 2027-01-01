"""离线整版批次。一次 prepare，多台电脑分别 work，最后 merge。

folder 须在各 Windows PC 都支持字节锁和原子改名的共享盘上。各机使用
同版本程序，无需相同盘符或访问源 GDS。取消回调返回真时抛 InterruptedError。
重跑 work 可领取失败、中断和退出进程遗留的块。merge 不发布缺块的拼图。

目录 job/manifest.json 记录晶圆侧 nm 和完整传播配置。tiles/ 内各 NPZ
的编号从左下角按行递增，保存核心区 mask、image、resist、binary 和
stats JSON。核心末格向上取整，采样点为左下原点加 (索引 + 0.5) × 格距。
preview.npz 为各通道的分箱均值，PNG 显示白色显影开口，+Y 朝上。

热点按漏印/多印点到最近目标异色像素中心的距离判定，阈值为正的
epe_limit，关闭时取 cd × tolerance。limited 标记窗口所限的下界。
周期传播、有限 halo 及逐块独立的随机采样可能产生接缝，宜加大 halo 复核。
"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _tiles
from ._storage import claim, load_json, publish, save_json
from ._tiles import check

_SHARD = 1024


def _report(progress, fraction, message):
    if progress is not None:
        progress(fraction, message)


def _digest(path, cancel, report, target=None):
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as stream:
        while block := stream.read(4 << 20):
            check(cancel)
            digest.update(block)
            if target is not None:
                target.write(block)
            report(min(1., stream.tell()/max(1, size)))
        if stream.tell() != size:
            raise ValueError("读取期间 GDS 长度改变")
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"非 JSON 配置值：{type(value).__name__}")


def _fingerprint(job):
    raw = json.dumps(job, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _load(root):
    job = load_json(root / "manifest.json")
    key = job.pop("batch_id")
    if job.get("version") != 1 or _fingerprint(job) != key:
        raise ValueError("批次清单已更改或版本不支持")
    _tiles.check_physics(job["config"])
    job["batch_id"] = key
    return job


def _summary(root, job):
    info = {k: v for k, v in job.items() if k not in ("config", "source_sha256")}
    c = job["config"]
    return dict(info, folder=str(root.parent), manifest=str(root / "manifest.json"),
                mag=c["mag"], focus_nm=c["focus"], dose=c["dose"],
                hotspot_limit_nm=c["epe_limit"] or c["cd"]*c["tolerance"])


def prepare(gds, folder, config, *, core_nm=512., halo_nm=64., layer=None,
            top=None, cancel=None, progress=None):
    """按所选层全局包围盒建隐式网格。layer 为层号、(层号, 数据类型) 或 None。

    以输入 size/n 为最大像素间距。core 精确等分，halo 向外取整。
    所有块用同一 focus、dose。窗口上限为 4096²。原配置及源 GDS 不变。
    暂不支持 edge_roughness_on 和 defect_on。动态镀膜沿用相同的场点配置，
    不将分块中心映射为扫描场坐标。详见 docs/CHIP_BATCH.md。
    """
    check(cancel)
    job = _tiles.settings(config, core_nm, halo_nm)
    job = json.loads(json.dumps(job, allow_nan=False, default=_json_value))
    folder = Path(folder)
    root = folder / "job"
    folder.mkdir(parents=True, exist_ok=True)
    _report(progress, 0., "正在保存 GDS 快照")
    check(cancel)
    with TemporaryDirectory(dir=folder, prefix=".prepare-") as temp:
        stage = Path(temp)
        path = stage / "source.gds"
        with publish(path) as out:
            job["source_sha256"] = _digest(
                Path(gds), cancel, lambda f: _report(progress, .4*f, "正在复制 GDS"), out)

        def report(f):
            _report(progress, .4+.55*f, "正在建立层级索引")
            check(cancel)

        report(0.)
        job["top"], index = _tiles.open_index(path, top, report)
        _tiles.plan(job, index, layer)
        job["version"] = 1
        job["batch_id"] = _fingerprint(job)
        save_json(stage / "manifest.json", job)
        check(cancel)
        try:
            stage.rename(root)
            reused = False
        except OSError:
            if not (root / "manifest.json").is_file():
                raise
            if _load(root)["batch_id"] != job["batch_id"]:
                raise FileExistsError("目录已有其他批次，请另选目录") from None
            reused = True
    _report(progress, 1., f"批次就绪，共 {job['total']} 块")
    return dict(_summary(root, job), status="ready", reused=reused)


def _groups(root, total, *, inspect=False):
    """每层最多 1024 项。检查时一次跳过整个尚未创建的子树。"""
    def visit(directory, start, span):
        stop = min(start+span, total)
        if span == _SHARD:
            yield directory, range(start, stop)
            return
        step = span // _SHARD
        if inspect:
            try:
                existing = {p.name for p in directory.iterdir()}
            except FileNotFoundError:
                existing = set()
            if not existing:
                yield None, range(start, stop)
                return
        for pos in range(start, stop, step):
            name = f"{(pos-start)//step:03x}"
            if inspect and name not in existing:
                yield None, range(pos, min(pos+step, stop))
            else:
                yield from visit(directory / name, pos, step)

    span = _SHARD**2
    while span < total:
        span *= _SHARD
    yield from visit(root / "tiles", 0, span)


def _files(group):
    with os.scandir(group) as entries:
        return {entry.name for entry in entries
                if entry.name.endswith(".npz") and entry.is_file()}


def _filename(number):
    return f"{number:012d}.npz"


def _worker_index(root, job, cancel, progress):
    def report(f):
        _report(progress, f*.1, "正在校验版图快照并建立索引")
        check(cancel)

    path = root / "source.gds"
    if _digest(path, cancel, lambda f: report(f*.4)) != job["source_sha256"]:
        raise ValueError("批次 GDS 快照校验失败")
    return _tiles.open_index(path, job["top"], lambda f: report(.4+.6*f))[1]


def _execute(path, job, index, number, cancel):
    stats, arrays = _tiles.simulate(job, index, number, cancel)
    check(cancel)
    with publish(path) as out:
        np.savez_compressed(out, **arrays, batch_id=job["batch_id"],
                            pixel_nm=job["pixel_nm"], stats=json.dumps(stats, allow_nan=False))
        check(cancel)


def work(folder, *, cancel=None, progress=None):
    """处理一轮可认领的任务。每块最多试两次，繁忙的块交给持锁者。

    processed 为本次成功写入数，skipped 为扫描时已完成数。busy 是遇到的
    在途任务数，其他机器可能随后完成。全局完成情况以 merge 核验为准。
    """
    check(cancel)
    root = Path(folder) / "job"
    job = _load(root)
    total = job["total"]
    processed = skipped = busy = failed = retries = 0
    errors = []
    index = None
    _report(progress, 0., "正在查找未完成的分块")
    for group, numbers in _groups(root, total):
        check(cancel)
        group.mkdir(parents=True, exist_ok=True)
        existing = _files(group)
        for number in numbers:
            name = _filename(number)
            if name in existing:
                skipped += 1
                continue
            check(cancel)
            if index is None:
                index = _worker_index(root, job, cancel, progress)
            path = group / name
            with claim(root, number) as owned:
                if not owned:
                    busy += 1
                    continue
                if path.exists():
                    skipped += 1
                    continue
                _report(progress, .1+.89*number/total, f"正在计算分块 {number+1}/{total}")
                check(cancel)
                for attempt in range(2):
                    try:
                        _execute(path, job, index, number, cancel)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        if path.is_file():
                            skipped += 1
                            break
                        if attempt == 0:
                            retries += 1
                            check(cancel)
                            continue
                        failed += 1
                        if len(errors) < 10:
                            errors.append(dict(tile=number, error=f"{type(exc).__name__}: {exc}"))
                    else:
                        processed += 1
                    break
    check(cancel)
    status = "failed" if failed else "pending" if busy else "complete"
    message = f"本机完成 {processed} 块，跳过 {skipped} 块，忙碌 {busy} 块，失败 {failed} 块"
    _report(progress, 1., message)
    return dict(_summary(root, job), status=status, processed=processed, skipped=skipped,
                busy=busy, failed=failed, retries=retries, errors=errors, done=processed+skipped)


def merge(folder, *, cancel=None, progress=None):
    """流式校验和拼合。缺块或坏块返回 incomplete，补算后再调用。"""
    from ._merge import assemble

    check(cancel)
    root = Path(folder) / "job"
    job = _load(root)
    total = job["total"]
    info = _summary(root, job)
    _report(progress, 0., "正在检查批次完整性")
    check(cancel)
    with claim(root, total) as owned:
        if not owned:
            return dict(info, status="busy")
        missing = 0
        examples = []
        last = 0.
        for group, numbers in _groups(root, total, inspect=True):
            check(cancel)
            if group is None:
                missing += len(numbers)
                examples.extend(numbers[:10-len(examples)])
            else:
                names = _files(group)
                for number in numbers:
                    if _filename(number) not in names:
                        missing += 1
                        if len(examples) < 10:
                            examples.append(number)
            fraction = .1*numbers.stop/total
            if fraction >= last + .001:
                _report(progress, fraction, "正在检查批次完整性")
                last = fraction
        check(cancel)
        if missing:
            _report(progress, 1., f"尚缺 {missing} 块，请继续运行 worker")
            return dict(info, status="incomplete", done=total-missing, missing=missing,
                        missing_tiles=examples)

        paths = ((i, group / _filename(i)) for group, nums in _groups(root, total) for i in nums)
        result = assemble(root, job, paths, cancel, progress)
    _report(progress, 1., "拼合完成" if result["status"] == "complete" else "请重算损坏分块")
    return dict(info, **result)
