"""Collect notices for the existing Windows onedir release, without building it."""
import ast
import json
import re
import shutil
import sys
from email.parser import BytesHeaderParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dist-v228" / "计算光刻研究工具"
INTERNAL = APP / "_internal"
OUT = APP / "licenses"
WORK = ROOT / "tmp/v228/build/work/LithoDesktop"
PREFIX = Path(sys.prefix)
SITE = PREFIX / "Lib/site-packages"
DEPS = ROOT / ".deps"
BUILD = ROOT / ".builddeps"
ALIASES = {
    "_pyi_rth_utils": "PyInstaller",
    "pyside6": "PySide6-Essentials", "pil": "Pillow", "yaml": "PyYAML",
    "dateutil": "python-dateutil", "pyximport": "Cython", "readline": "pyreadline3",
    "mpl_toolkits": "matplotlib", "_distutils_hack": "setuptools",
    "pkg_resources": "setuptools", "_cffi_backend": "cffi",
}


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def notice(path):
    return bool(re.search(r"license|licence|copying|copyright|notice|authors|patents",
                          path.name, re.I))


def modules():
    """Use module names and origins only. Never execute TOC data."""
    toc = WORK / "PYZ-00.toc"
    if not toc.exists():
        return
    for name, source, kind in ast.literal_eval(toc.read_text("utf-8"))[1]:
        path = Path(source)
        if kind != "PYMODULE" or not any(path.is_relative_to(p) for p in (SITE, DEPS, BUILD)):
            continue
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] == "jaraco" else parts[0]
        yield ALIASES.get(key.lower(), key), BUILD if path.is_relative_to(BUILD) else None


def main():
    if not INTERNAL.is_dir() or not (APP / (APP.name + ".exe")).is_file():
        raise SystemExit(f"未找到现有应用目录或可执行文件：{APP}")
    if not (ROOT / "THIRD_PARTY.md").is_file():
        raise SystemExit("项目根目录缺少 THIRD_PARTY.md")
    warnings = set()
    notes = set()
    files = set()
    rows = set()

    def copy(src, dest):
        if not dest.resolve().is_relative_to(APP.resolve()):
            raise ValueError(f"目标超出应用目录：{dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        files.add(dest.relative_to(APP).as_posix())

    copy(ROOT / "LICENSE", APP / "LICENSE")
    copy(ROOT / "THIRD_PARTY.md", APP / "THIRD_PARTY.md")
    packages = {}
    for folder in (INTERNAL, DEPS, SITE, BUILD):
        for info in folder.glob("*.dist-info"):
            key = normalize(info.name.split("-")[0])
            packages[folder, key] = info

    wanted = {}
    for line in (ROOT / "requirements.txt").read_text("utf-8-sig").splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.strip().split("==", 1)
            wanted[normalize(name)] = (name, version, None)
    for item in INTERNAL.iterdir():
        if item.is_dir() and item.name not in ("docs", "litho"):
            name = item.name.split("-")[0] if item.name.endswith(".dist-info") else item.name
            name = ALIASES.get(name.lower(), name)
            if not name.endswith(".libs"):
                wanted.setdefault(normalize(name), (name, None, None))
    if not (WORK / "PYZ-00.toc").exists():
        warnings.add("缺少 PYZ-00.toc，无法从构建记录识别归档内的纯 Python 模块。")
    for name, folder in modules():
        key = normalize(name)
        if folder or key not in wanted:
            wanted[key] = (name, None, folder)
    wanted["pyinstaller"] = ("PyInstaller", None, BUILD)

    for key, (name, expected, origin) in sorted(wanted.items()):
        sources = (origin,) if origin else (INTERNAL, DEPS, SITE)
        candidates = [packages[p, key] for p in sources if (p, key) in packages]
        if not candidates:
            warnings.add(f"{name} 未找到安装元数据。")
            continue
        info = candidates[0]
        meta = BytesHeaderParser().parsebytes((info / "METADATA").read_bytes())
        version = meta["Version"]
        name = meta["Name"].replace("_", "-")
        if expected and version != expected:
            warnings.add(f"{name} 本地版本 {version} 与 requirements.txt 的 {expected} 不符。")
        dest = OUT / name
        count = 0
        for path in sorted(info.rglob("*")):
            rel = path.relative_to(info)
            if path.is_file() and (notice(path) or rel.parts[0].lower() == "licenses"):
                copy(path, dest / rel)
                count += 1
        if key == "cython" and not count and meta.get("License") == "Apache-2.0":
            apache = next(BUILD.glob("packaging-*.dist-info/licenses/LICENSE.APACHE"), None)
            if apache and b"Version 2.0, January 2004" in apache.read_bytes():
                copy(apache, dest / "Apache-2.0.txt")
                count += 1
                notes.add("Cython 依 METADATA 声明附 packaging 提供的 Apache-2.0 通用条款，原包未附单独文本。")
        if not count:
            warnings.add(f"{name} 未找到独立许可文件，已保留 METADATA 供核查。")
        if not count or key in ("shiboken6", "pyside6-essentials", "cython"):
            copy(info / "METADATA", dest / "METADATA")
        rows.add((name, version, info.parent.name, count))

    # Include resource notices, including font and colour map attributions.
    for path in INTERNAL.rglob("*"):
        rel = path.relative_to(INTERNAL)
        if path.is_file() and ".dist-info" not in str(rel) and notice(path):
            copy(path, OUT / "resources" / rel)

    python_license = PREFIX / "LICENSE_PYTHON.txt"
    if not python_license.is_file():
        # The official CPython Windows distribution uses LICENSE.txt.
        python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        copy(python_license, OUT / "Python" / python_license.name)
        rows.add(("Python", sys.version.split()[0], "Python", 1))
    else:
        warnings.add("未找到当前解释器的许可文本。")

    # Match DLLs by installed file ownership, not by all packages in the base environment.
    dlls = {p.name.lower() for p in INTERNAL.glob("*.dll")}
    unresolved = {n for n in dlls if not n.startswith(("qt6", "pyside", "shiboken", "python"))}
    for record in (PREFIX / "conda-meta").glob("*.json"):
        data = json.loads(record.read_text("utf-8"))
        owned = {Path(f).name.lower() for f in data.get("files", [])
                 if f.lower().endswith(".dll") and (PREFIX / f).parent in (PREFIX, PREFIX / "Library/bin")}
        matched = owned & unresolved
        if not matched:
            continue
        folder = PREFIX / "pkgs" / record.stem / "info/licenses"
        texts = [p for p in folder.rglob("*") if p.is_file()]
        for path in texts:
            copy(path, OUT / "runtime" / data["name"] / path.relative_to(folder))
        if texts:
            unresolved -= matched
        rows.add((data["name"], data["version"], "conda", len(texts)))
    if unresolved:
        warnings.add("以下运行库未匹配到本地许可文本：" + "、".join(sorted(unresolved)))

    # The Qt wheels may supply only a commercial notice. Include standalone GNU
    # texts from local distributions without attributing those packages to the app.
    lgpl = next(BUILD.glob("setuptools/_vendor/autocommand-*.dist-info/LICENSE"), None)
    if lgpl and b"Version 3, 29 June 2007" in lgpl.read_bytes():
        copy(lgpl, OUT / "GNU/LGPL-3.0.txt")
        notes.add("LGPL v3 通用文本来自本地 setuptools/_vendor/autocommand 的 LICENSE。")
    else:
        warnings.add("缺少 LGPL v3 通用文本。")
    numpy_license = OUT / "numpy/licenses/LICENSE.txt"
    if numpy_license.relative_to(APP).as_posix() in files and b"Version 3, 29 June 2007" in numpy_license.read_bytes():
        # Keep the entire original notice, including the GCC exception and GPL.
        copy(numpy_license, OUT / "GNU/NumPy-including-GPL-3.0.txt")
    else:
        warnings.add("请核对 GPL v3 通用文本。")

    lines = ["组件 | 本地版本 | 元数据来源 | 许可文件数"]
    lines += [" | ".join(map(str, row)) for row in sorted(rows, key=lambda r: r[0].lower())]
    lines += ["", "补充来源", *sorted(notes), "", "待核对", "Qt 各模块、插件及内含第三方代码见 THIRD_PARTY.md。",
              *sorted(warnings), "", "本次复制的文件", *sorted(files)]
    OUT.mkdir(exist_ok=True)
    (OUT / "INDEX.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"已收集 {len(files)} 个文件，记录 {len(rows)} 个组件。目录：{OUT}")
    for warning in sorted(warnings):
        print("待核对：", warning)


if __name__ == "__main__":
    main()
