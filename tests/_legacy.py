"""Run pre-package Git benchmarks without adding old module names to sys.path."""
import ast
from contextlib import ExitStack, contextmanager
from importlib import import_module
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

from tests._paths import ROOT


# Only the dependencies of the historical benchmarks use these flat names.
_MODULES = {
    name: f"litho.{package}.{name}"
    for package, names in {
        "core": "config",
        "imaging": "layout sampling source",
        "ui.imaging": "pupil_view",
        "scanning": "scan wafer_inputs scatter_surface wafer_imaging objective_matrix etc_optics",
        "ui.scanning": "scan_ui scan_track3d scan_nce3d objective_matrix_ui",
        "cad": ("gds_patch gds_save gds_lod gds_compat gds_navigation gds_window gds_worker "
                "reticle_worker reticle_cad gds_ui drc_ui"),
    }.items()
    for name in names.split()
}


def legacy_source(name, revision="54fc04a"):
    return subprocess.check_output(
        ["git", "show", f"{revision}:{name}.py"], cwd=ROOT, encoding="utf-8-sig")


def legacy_module(name, revision="54fc04a", *, source=None):
    """Qualify historical imports, including those inside functions, in memory."""
    if source is None:
        source = legacy_source(name, revision)
    filename = f"{revision}/{name}.py"
    tree = ast.parse(source, filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _MODULES:
                    alias.asname = alias.asname or alias.name
                    alias.name = _MODULES[alias.name]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module in _MODULES:
            node.module = _MODULES[node.module]
    module = ModuleType(f"baseline_{name}")
    module.__file__ = filename
    exec(compile(tree, filename, "exec"), vars(module))
    return module


@contextmanager
def legacy_modules(revision, *names):
    """Install dependencies first, before the benchmark imports their consumers."""
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules))
        for name in names:
            fullname = _MODULES[name]
            parent = import_module(fullname.rpartition(".")[0])
            module = legacy_module(name, revision)
            sys.modules[fullname] = module
            # A dotted import can resolve the attribute cached on the package.
            stack.enter_context(patch.object(parent, name, module, create=True))
        yield
