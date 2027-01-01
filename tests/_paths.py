"""Shared project paths for fixtures and temporary test data."""
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp"


def temporary_directory(*, prefix=None):
    TMP.mkdir(exist_ok=True)
    return TemporaryDirectory(dir=TMP, prefix=prefix)
