# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

root = Path(SPECPATH)
name = "计算光刻工具"
resources = ("HANDBOOK.md", "references.md", "README.md", "AUDIT.md", "app.ico")

# 也收集按需打开的编辑器和计算模块，避免缺失模块时仍生成看似成功的包。
modules = (
    "window_chrome", "layout", "source", "nxe3400", "nxe_gallery", "zernike", "optics", "resist", "optimize", "process",
    "guided_tour", "tour_imaging", "tour_optimization", "tour_scan",
    "ui_terms", "slit_profile", "slit_profile_ui", "slit_map_ui", "cad_ui", "source_ui", "wave_ui", "machine_ui", "analysis_ui", "scan", "scan_ui", "scan_track3d", "scan_nce3d",
    "objective_matrix", "objective_matrix_io", "objective_matrix_ui", "etc_optics",
    "exact_orders", "grid_orders", "order_modes_ui", "strict_plot", "order_axes", "diagonal_examples", "diagonal_ui", "pupil_orders", "all_orders_ui", "desktop_io", "replay_resist", "result_browser", "wafer_ui", "wafer_imaging", "wafer_inputs", "fidelity", "metrology_ui",
    "orders_ui", "optimization_ui", "gds_ui", "gds_window", "gds_worker", "gds_preview_ui",
    "gds_compat", "gds_navigation", "gds_lod", "gds_patch", "gds_save", "reticle_cad", "reticle_fullscreen", "reticle_worker", "drc_ui",
)
preview = "tmp/native/gds_preview.exe"
required = [preview, *resources, *(f"{module}.py" for module in modules)]
missing = [file for file in required if not (root / file).is_file()]
if missing:
    raise SystemExit("缺少发布文件 " + ", ".join(missing))

a = Analysis(
    [str(root / "main.py")],
    pathex=[str(root), str(root / ".deps")],
    # onedir 模式下 "." 对应运行时的 sys._MEIPASS。
    binaries=[(str(root / preview), ".")],
    datas=[(str(root / file), ".") for file in resources],
    hiddenimports=[*modules, "gdstk", "pyqtgraph", "scipy.fft", "scipy.ndimage",
                   "scipy.special", "scipy.optimize"],
    hooksconfig={"matplotlib": {"backends": ["QtAgg"]}},
    # 阻止可选计算后端和其他 Qt 绑定从开发机混入发布目录。
    excludes=[
        "PySide2", "PyQt5", "PyQt6", "tkinter", "wx",
        "torch", "cupy", "jax", "tensorflow", "numba", "llvmlite",
        "pandas", "pyarrow", "sklearn", "IPython", "pytest",
    ],
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=name,
    console=False,
    icon=str(root / "app.ico"),
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=name, upx=False)

