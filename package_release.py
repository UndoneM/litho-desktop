"""V2.28 本地发布工具。默认只检查输入，不构建或上传。"""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from litho.core.version import VERSION
from tools import collect_licenses as licenses

OLD_VERSION = re.compile(r"(?<![A-Za-z0-9])(?:V1\.(?:95|96)|V2\.(?:[012]|21|22|23|24|25|26|27))(?![A-Za-z0-9]|\.\d)", re.I)
ROOT = licenses.ROOT
APP = licenses.APP
WORK = ROOT / "tmp/v228"
OUTPUT = ROOT.parent / f"计算光刻研究工具-{VERSION}"
HELP = ("README.md", "docs/HANDBOOK.md", "docs/references.md", "docs/AUDIT.md",
        "docs/V2_REFERENCES.md", "docs/V2_MODELS.md", "docs/ENGINEERING_GAPS.md", "docs/RCWA_21.md",
        "docs/RESEARCH_22.md", "docs/MASK_PHYSICS.md", "docs/MRC.md",
        "docs/CHIP_BATCH.md", "docs/ILT.md")
ARCHIVE = OUTPUT / "LithoDesktop-Windows-x64.zip"


def require(path):
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"文件缺失或为空：{path}")


def examples():
    from litho.core import config, precision
    from main import dump
    from math import exp

    single = {"extent": "single", "surface": "matrix", "bow": 25.0}
    demo_wave = [0.]*64
    # 五个等宽缝内区间。每相邻场点的 Z3 等效倾斜差为晶圆侧 1 nm。
    slit_wave = [[0.,0.,.165*k,.10*k]+[0.]*60 for k in range(-2,3)]
    demo_wave[3],demo_wave[6],demo_wave[9]=.35,.52,-.47
    # A controlled example: only M1 Tz changes Z4. The other channels are zero.
    response = [[0.]*30 for _ in range(64)]
    response[3][2] = .02
    sample = dict(units="physical", values=response)
    # One common Y profile replicated along the arc. All 65 entries remain editable.
    slit = [[round(exp(-2*y*y), 5)]*13 for y in (-.8,-.4,0.,.4,.8)]
    # 同一 64 nm 节距的单胞和双周期视场，单点照明便于在 CPU 上复算。
    benchmark = precision.benchmark()
    cell = dict(benchmark, compute_backend="cpu", n=128, size=64., length=64.,
                pattern="V", target="V", count=1, cd=32., gap=32., source="point",
                source_count=1, scan_on=False, focus_steps=5, focus_span=40.)
    tiled = dict(cell, size=128., length=128., count=2, rcwa_adaptive=False,
                 rcwa_tile_nm=96., rcwa_overlap=.2, rcwa_order=2)
    presets = {
        f"20 V{VERSION} 快速标量": precision.preset(config.defaults(), "fast"),
        f"21 V{VERSION} 工程矢量": precision.engineering_example(),
        "26 工程模式 96场双向线条": dict(precision.engineering_example(),
            scan12c=dict(extent="96", scheme="1", segment_mm=4.)),
        "27 伴随逆向光刻": dict(precision.engineering_example(), opc_method="ilt",
            rounds=1, ilt_steps=4, n=128, source_count=9, smo_on=False, sraf_on=False),
        "28 曲线 OPC": dict(precision.engineering_example(), opc_method="curve",
            rounds=1, ilt_steps=4, n=128, source_count=9, smo_on=False, sraf_on=False),
        "29 掩模粗糙度与膜内缺陷": dict(precision.engineering_example(), n=512,
            edge_roughness_on=True, edge_rms_nm=1.5, defect_on=True, source_count=9),
        "30 逐场六镜偏振": dict(precision.engineering_example(), dynamic_coating=True,
            source_count=9, scan_count=3),
        "31 旧版20nm线条可测对照": dict(precision.preset(config.defaults(),"engineering"),
            source="quad45", dose=40., focus=-40., scan12c=dict(extent="96", scheme="1")),
        "32 光学虚化 五点波像差与扫描": dict(precision.engineering_example(),
            field_coeff=slit_wave,drift_x=1.5,scan_tilt=-5.,scan_count=5,profile="gauss"),
        "33 成像 ETC 平均离焦与垂向虚化": dict(pattern="H", n=128, source="point", dose=40.,
            dose_mode="fixed", compute_backend="cpu", scan_tilt=12., image_etc_on=True,
            image_etc_steps=5, image_etc_span=40., image_cd_weight=0., image_epe_weight=0.,
            image_focus_weight=1., image_msd_weight=20.,
            scan12c=dict(extent="single", surface="flat", scheme="3", mode="z",
                         samples=3, profile="flat", sag=0., slit=2.5)),
        "34 RCWA 双光源收敛与成像复核": dict(benchmark, compute_backend="cpu", rcwa_order=10,
            rcwa_adaptive=True, rcwa_tol=.01, source="custom", source_count=2,
            source_points=[[0.,0.,1.],[.8,0.,3.]], rcwa_workers=2),
        f"22 V{VERSION} 高精度小窗口": benchmark,
        f"23 V{VERSION} RCWA 全域自适应": dict(cell, rcwa_method="full", rcwa_tol=.01,
                                       **precision.RCWA_PRESET),
        f"24 V{VERSION} RCWA 重叠分区": dict(tiled, rcwa_method="tiles"),
        f"25 V{VERSION} RCWA 混合": dict(tiled, rcwa_method="hybrid", rcwa_fraction=.3),
        "18 弧形狭缝逐点光强": dict(slit_map_on=True, slit_map=slit, slit_column=7,
            scan_tilt=60., focus=30., scan12c=dict(single, slit_map_on=True, slit_map=slit)),
        "01 规则锤头": {"mask_rule": "regular"},
        "02 严格矩形": {"mask_rule": "strict"},
        "04 高剂量观察主图内缩": {"dose":65.},
        "05 参考环带与九工况": {"n":128,"smo_mode":"annulus","rounds":2,"opt_de":.05,"opt_df":10.},
        "06 V1.0 优化对照": {"smo_mode":"legacy","smo_seed":"preset","mask_rule":"free"},
        "03 加密采样": {"n": 512, "source_count": 256, "focus_steps": 33},
        "07 单场静态五镜": {"coeff": demo_wave,"scan12c": {**single, "scheme": "2"}},
        "08 动态五镜+变形镜": {"coeff": demo_wave,"scan12c": {**single, "scheme": "4","focus_step":0.}},
        "19 五镜动态指令回放": {"coeff": demo_wave, "scan12c": {
            "extent": "custom", "centers": [[0, -33], [0, 0], [0, 33]],
            "scheme": "4", "focus_step": 0.0, "surface": "matrix", "bow": 180.0,
        }},
        "12 看清正负二级衍射": {"size":500., "n":512, "pattern":"V", "target":"V",
            "cd":30., "gap":70., "length":500., "count":5, "source":"point",
            "polarization":"scalar","mask3d_on":False,"scan_on":False,"apo_on":False},
        "13 叶形双极与密集 V 线条": {"pattern":"V","target":"V","source":"nxe12",
            "cd":13.,"gap":13.,"count":5,"source_count":100},
        "11 大窗口单点照明与自动扫焦": {"size":8192., "n":1024, "pattern":"V",
            "target":"V","cd":160., "gap":320., "length":1600., "count":3,
            "source":"point", "polarization":"scalar", "focus_steps":5,
            "dose_mode":"auto", "mask3d_on":False, "scan_on":False, "jitter_on":False,
            "flare_on":False, "oob_on":False, "apo_on":False},
        "10 物镜标定示例 M1 轴向与 Z4": {"coeff": demo_wave,
            "scan12c": {**single, "scheme": "2", "objective_matrix": sample}},
    }
    from litho.imaging.diagonal_examples import examples as diagonal_presets
    presets.update(diagonal_presets())
    # Six cells on each side. Example 17 keeps the same window but stops
    # the array early, making the physical difference between cell and DC visible.
    for name, count in (("16 二维方孔阵列与零级带",6), ("17 有限方孔阵列与邻频",4)):
        centers = [(i-(count-1)/2)*60. for i in range(count)]
        presets[name] = dict(pattern="custom", layout=[[x,y,20.,20.] for x in centers for y in centers],
                             cd=20.,gap=40.,size=360.,n=512,source="point",polarization="scalar",
                             mask3d_on=False,scan_on=False,apo_on=False,jitter_on=False,
                             flare_on=False,oob_on=False)
    for name, params in presets.items():
        data = config.validate({**config.defaults(), **params})
        content = dump(data)
        if config.validate(json.loads(content)) != data:
            raise SystemExit(f"示例配置回读不一致：{name}")
        yield APP / "示例配置" / f"{name}.json", content


def check_loadable(samples):
    """使用桌面文件入口验证字段、版图和光源，避免只通过 JSON 语法校验。"""
    from litho.core import precision, project_io
    from litho.imaging import source

    with TemporaryDirectory(dir=WORK) as folder:
        for dest, content in samples.items():
            path = Path(folder) / dest.name
            path.write_text(content, encoding="utf-8")
            data = project_io.load_config(path, {})
            if data != json.loads(content):
                raise SystemExit(f"桌面载入后示例配置不一致：{dest.name}")
            if data["em_on"]:
                precision.check_coverage(data, source.samples(data))


def document_copies(docs):
    for src in docs:
        relative = src.relative_to(ROOT)
        yield src, APP / relative
        if src.suffix.lower() == ".md":
            yield src, APP / "_internal" / relative


def verify(docs, samples):
    for path in (APP / (APP.name + ".exe"), APP / "_internal/base_library.zip",
                 APP / "_internal/gds_preview.exe", APP / "_internal/app.ico",
                 APP / "licenses/INDEX.txt"):
        require(path)
    for src, dest in document_copies(docs):
        require(dest)
        if dest.read_bytes() != src.read_bytes():
            raise SystemExit(f"文档与源码不一致：{dest}")
    for path, content in samples.items():
        require(path)
        if path.read_text("utf-8") != content:
            raise SystemExit(f"示例需要更新：{path}")
    index = (APP / "licenses/INDEX.txt").read_text("utf-8-sig")
    _, marker, entries = index.partition("\n本次复制的文件\n")
    if not marker or not any(line.startswith("licenses/") for line in entries.splitlines()):
        raise SystemExit("许可索引缺少文件清单")
    for entry in entries.splitlines():
        require(APP / entry)


def portable_zip():
    OUTPUT.mkdir(exist_ok=True)
    partial = ARCHIVE.with_suffix(".zip.part")
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for path in sorted(APP.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(APP.parent))
        with ZipFile(partial) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise SystemExit(f"ZIP 校验失败：{bad}")
        partial.replace(ARCHIVE)
    finally:
        partial.unlink(missing_ok=True)
    print(ARCHIVE, ARCHIVE.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="检查源码输入和示例（默认）")
    mode.add_argument("--prepare", action="store_true", help="向已构建应用添加文档、示例和许可")
    mode.add_argument("--verify", action="store_true", help="检查已准备的应用目录")
    mode.add_argument("--zip", action="store_true", help="检查应用目录并生成免安装 ZIP")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / ".deps"))
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"
    os.environ["QT_API"] = "pyside6"
    if APP != ROOT / "dist-v228/计算光刻研究工具" or licenses.WORK != WORK / "build/work/LithoDesktop":
        raise SystemExit(f"许可收集目录与 V{VERSION} 构建目录不一致")
    WORK.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(WORK)
    os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
    docs = [*sorted(ROOT.glob("*.md")), *sorted((ROOT / "docs").glob("*.md")), ROOT / "LICENSE"]
    for name in (*HELP, "CODE_SIGNING.md", "THIRD_PARTY.md", "requirements.txt", "app.ico",
                 "LithoDesktop.spec", "main.py", "installer.iss", "scripts/build-preview.ps1",
                 "litho/imaging/rcwa_adaptive.py", "litho/imaging/rcwa_tiles.py",
                 "litho/imaging/rcwa_linalg.py", "litho/imaging/rcwa_cuda.py",
                 "native/gds_preview.cpp", "tools/bench_reticle.py", "tools/collect_licenses.py",
                 "tools/__init__.py", "tools/trace_mirror_reference.py"):
        require(ROOT / name)
    for path in docs:
        require(path)
    installer = (ROOT / "installer.iss").read_text("utf-8-sig").splitlines()
    if f'#define Product "{APP.name}"' not in installer or f'#define Version "{VERSION}"' not in installer:
        raise SystemExit(f"installer.iss 与 V{VERSION} 发布产品名或版本不一致")
    old = []
    for path in [ROOT / "main.py", *docs]:
        content = path.read_text("utf-8-sig")
        if OLD_VERSION.search(content if path.name == "main.py" else content.partition("\n")[0]):
            old.append(path.relative_to(ROOT).as_posix())
    if old:
        print("请核对旧版标识：" + "、".join(old))
    samples = dict(examples())
    check_loadable(samples)
    if not (args.prepare or args.verify or args.zip):
        print(f"已检查 {len(docs)} 份文档及许可、{len(samples)} 份示例配置。")
        return
    # 先识别重组前的发布目录，避免 --prepare 在旧程序旁写入新文档。
    for src in docs:
        if src.parent == ROOT or (ROOT / src.name).is_file():
            continue
        for base in (APP, APP / "_internal"):
            stale = base / src.name
            if stale.is_file():
                raise SystemExit(f"发现旧目录结构的文档，请重新构建：{stale}")
    if args.prepare:
        require(licenses.WORK / "PYZ-00.toc")
        licenses.main()
        for src, dest in document_copies(docs):
            if dest not in (APP / "THIRD_PARTY.md", APP / "LICENSE"):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for path, content in samples.items():
            path.parent.mkdir(exist_ok=True)
            path.write_text(content, encoding="utf-8")
    from tools import bench_reticle
    mask_sample = APP / "示例配置" / "09 整版掩模 104x132mm.gds"
    if args.prepare:
        bench_reticle.generate(mask_sample)
    bench_reticle.verify(mask_sample)
    from litho.scanning import objective_matrix_io
    sample_file = APP / "示例配置" / "10 物镜标定示例 M1 轴向与 Z4.csv"
    spec = json.loads(samples[sample_file.with_suffix(".json")])["scan12c"]["objective_matrix"]
    if args.prepare:
        objective_matrix_io.save(sample_file, spec)
    if objective_matrix_io.load(sample_file) != spec:
        raise SystemExit("物镜矩阵示例文件校验失败")
    verify(docs, samples)
    print(f"发布目录检查通过：{APP}")
    if args.zip:
        portable_zip()


if __name__ == "__main__":
    main()
