# -*- mode: python ; coding: utf-8 -*-
import re
from pathlib import Path

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

root = Path(SPECPATH)
installer = (root / "installer.iss").read_text(encoding="utf-8-sig")
defines = dict(re.findall(r'^#define\s+(Product|Version)\s+"([^"]+)"', installer, re.MULTILINE))
name = defines.get("Product")
version = defines.get("Version", "")
if not name or not re.fullmatch(r"[0-9]+\.[0-9]+", version):
    raise SystemExit("installer.iss 缺少有效的 Product 或 Version 定义。")

# 与安装程序的 VersionInfoVersion 一致，ProductVersion 字符串保留原始版本号。
fixed_version = (*map(int, version.split(".")), 0, 0)
version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=fixed_version, prodvers=fixed_version),
    kids=[
        StringFileInfo([StringTable("080404B0", [
            StringStruct("FileDescription", name),
            StringStruct("FileVersion", f"{version}.0.0"),
            StringStruct("InternalName", name),
            StringStruct("OriginalFilename", f"{name}.exe"),
            StringStruct("ProductName", name),
            StringStruct("ProductVersion", version),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0804, 1200])]),
    ],
)

resources = [root / "app.ico", *sorted(root.glob("*.md")), *sorted((root / "docs").glob("*.md"))]

# 也收集按需打开的编辑器和计算模块，避免缺失模块时仍生成看似成功的包。
modules = (
    "litho.core.config", "litho.core.desktop_io", "litho.core.machine", "litho.core.project_io",
    "litho.imaging.diagonal_examples", "litho.imaging.exact_orders", "litho.imaging.grid_orders",
    "litho.imaging.layout", "litho.imaging.nxe3400", "litho.imaging.optics",
    "litho.imaging.order_axes", "litho.imaging.process", "litho.imaging.pupil_orders",
    "litho.imaging.resist", "litho.imaging.sampling", "litho.imaging.slit_profile",
    "litho.imaging.source", "litho.imaging.zernike",
    "litho.optimization.assist_rules", "litho.optimization.fidelity",
    "litho.optimization.illumination_solve", "litho.optimization.mask_rules",
    "litho.optimization.optimize", "litho.optimization.replay_resist",
    "litho.optimization.segment_opc", "litho.optimization.sraf_check",
    "litho.scanning.etc_optics", "litho.scanning.mirror_series", "litho.scanning.objective_matrix",
    "litho.scanning.objective_matrix_io", "litho.scanning.scan", "litho.scanning.scatter_surface",
    "litho.scanning.wafer_imaging", "litho.scanning.wafer_inputs",
    "litho.cad.cad_ui", "litho.cad.drc_ui", "litho.cad.gds_compat", "litho.cad.gds_lod",
    "litho.cad.gds_navigation", "litho.cad.gds_patch", "litho.cad.gds_preview_ui",
    "litho.cad.gds_save", "litho.cad.gds_ui", "litho.cad.gds_window", "litho.cad.gds_worker",
    "litho.cad.reticle", "litho.cad.reticle_cad", "litho.cad.reticle_fullscreen",
    "litho.cad.reticle_worker",
    "litho.ui.analysis_ui", "litho.ui.guided_tour", "litho.ui.machine_ui",
    "litho.ui.result_browser", "litho.ui.strict_plot", "litho.ui.tour_imaging",
    "litho.ui.tour_optimization", "litho.ui.tour_scan", "litho.ui.ui_terms", "litho.ui.viewer",
    "litho.ui.window_chrome",
    "litho.ui.imaging.all_orders_ui", "litho.ui.imaging.diagonal_ui",
    "litho.ui.imaging.metrology_ui", "litho.ui.imaging.nxe_gallery",
    "litho.ui.imaging.order_modes_ui", "litho.ui.imaging.orders_ui", "litho.ui.imaging.pupil_view",
    "litho.ui.imaging.slit_map_ui", "litho.ui.imaging.slit_profile_ui",
    "litho.ui.imaging.source_ui", "litho.ui.imaging.wave_ui",
    "litho.ui.scanning.mirror_curves", "litho.ui.scanning.mirror_playback",
    "litho.ui.scanning.mirror_scene", "litho.ui.scanning.objective_matrix_ui",
    "litho.ui.scanning.scan_nce3d", "litho.ui.scanning.scan_track3d", "litho.ui.scanning.scan_ui",
    "litho.ui.scanning.wafer_ui",
    "litho.ui.optimization.optimization_ui",
)
v2_modules = (
    "litho.scanning.stage_path", "litho.scanning.stage_csv", "litho.cad.mrc",
    "litho.distributed.batch", "litho.distributed._merge", "litho.distributed._tiles",
    "litho.distributed._storage", "litho.ui.chip_batch",
    "litho.imaging.rcwa_eig", "litho.imaging.rcwa_cpu", "litho.imaging.source_pool",
    "litho.imaging.mask_physics", "litho.optimization.ilt", "litho.optimization.adjoint",
    "litho.core.precision", "litho.ui.precision_ui", "litho.ui.model_bar",
    "litho.imaging.rcwa", "litho.imaging.rcwa_adaptive", "litho.imaging.rcwa_tiles",
    "litho.imaging.rcwa_linalg", "litho.imaging.rcwa_cuda",
    "litho.imaging.multilayer", "litho.imaging.jones",
    "litho.imaging.compute_backend", "litho.imaging.em_response", "litho.imaging.coating_pupil",
    "litho.imaging.mirror_trace", "tools.trace_mirror_reference", "litho.scanning.image_etc",
)
modules += v2_modules
preview = "tmp/v220/native/gds_preview.exe"
required = [
    "main.py", "tools/__init__.py", preview, "app.ico", "README.md", "CODE_SIGNING.md", "THIRD_PARTY.md",
    "docs/HANDBOOK.md", "docs/references.md", "docs/AUDIT.md",
    "docs/V2_REFERENCES.md", "docs/V2_MODELS.md", "docs/ENGINEERING_GAPS.md", "docs/RCWA_21.md",
    "docs/RESEARCH_22.md", "docs/MASK_PHYSICS.md", "docs/MRC.md",
    "docs/CHIP_BATCH.md", "docs/ILT.md",
    *(module.replace(".", "/") + ".py" for module in modules),
]
missing = [file for file in required if not (root / file).is_file()]
if missing:
    raise SystemExit("缺少发布文件 " + ", ".join(missing))

a = Analysis(
    [str(root / "main.py")],
    pathex=[str(root), str(root / ".deps")],
    # onedir 模式下 "." 对应运行时的 sys._MEIPASS。
    binaries=[(str(root / preview), ".")],
    datas=[(str(file), str(file.parent.relative_to(root))) for file in resources],
    hiddenimports=[*modules, "tools", "gdstk", "pyqtgraph", "scipy.fft", "scipy.ndimage",
                   "scipy.special", "scipy.optimize"],
    hooksconfig={"matplotlib": {"backends": ["QtAgg"]}},
    # 阻止可选计算后端和其他 Qt 绑定从开发机混入发布目录。
    excludes=[
        "PySide2", "PyQt5", "PyQt6", "tkinter", "wx",
        "torch", "cupy", "jax", "tensorflow", "numba", "llvmlite",
        "pandas", "pyarrow", "sklearn", "IPython", "pytest",
    ],
)

# PyInstaller 对未解析的 hidden import 可能只记录日志，发布时必须阻止缺模块的包。
missing = {"tools", *v2_modules} - {entry[0] for entry in a.pure}
if missing:
    raise SystemExit("未收集 V2 模块 " + ", ".join(sorted(missing)))
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=name,
    console=False,
    icon=str(root / "app.ico"),
    version=version_info,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=name, upx=False)

