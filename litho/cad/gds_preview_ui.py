"""Ephemeral overview and bounded, per-document view cache. Never used for extraction."""
from collections import OrderedDict
import math
from pathlib import Path
import struct
import sys

from PySide6 import QtCore as C, QtGui as G


def executable():
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parents[2] / "tmp" / "native"
    return base / "gds_preview.exe"


_HEADER = struct.Struct("<4s4dI")
_SIDE = 1024
_PALETTE = [G.QColor("#0d2133").rgb()] + [
    G.qRgb(25 + i//5, 117 + i//2, 122 + i//3) for i in range(1, 256)]


def decode(data):
    if len(data) < _HEADER.size:
        return
    magic, *bounds, n = _HEADER.unpack_from(data)
    start = _HEADER.size + n
    if (magic != b"GQV1" or not 0 < n <= 512 or len(data) != start + _SIDE**2
            or not all(math.isfinite(v) for v in bounds)
            or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]):
        return
    name = data[_HEADER.size:start].decode("ascii", errors="replace")
    pixels = data[start:]
    if pixels.count(0) == len(pixels):
        return
    image = G.QImage(pixels, _SIDE, _SIDE, _SIDE, G.QImage.Format_Indexed8).copy()
    image.setColorTable(_PALETTE)
    return name, tuple(bounds), image


class QuickView(C.QObject):
    """Runs concurrently with the real reader. A failed preview cannot block loading."""
    ready = C.Signal(str, object, object)
    progress = C.Signal(int)
    min_bytes = 2 << 20

    def __init__(self, parent):
        super().__init__(parent)
        self.worker = None
        self.timeout = C.QTimer(self, singleShot=True, interval=8000)
        self.timeout.timeout.connect(self.cancel)

    def start(self, path):
        self.cancel()
        exe = executable()
        try:
            if not exe.is_file() or path.stat().st_size < self.min_bytes:
                return
        except OSError:
            return
        proc = self.worker = C.QProcess(self)
        self._percent = 0
        proc.setWorkingDirectory(str(exe.parent))
        proc.setReadChannel(C.QProcess.StandardError)
        proc.readyReadStandardError.connect(self._read_progress)
        proc.finished.connect(self._finish)
        proc.errorOccurred.connect(self._failed)
        self.timeout.start()
        proc.start(str(exe), [str(path)], C.QIODevice.ReadOnly)
        if self.worker is proc:
            self.progress.emit(0)

    def _read_progress(self):
        proc = self.sender()
        # A progress handler may start another preview of the very same path.
        while proc is self.worker and proc.canReadLine():
            line = bytes(proc.readLine()).rstrip(b"\r\n")
            if not line.startswith(b"PROGRESS "):
                continue
            value = line[9:]
            if 1 <= len(value) <= 2 and value.isdigit() and int(value) > self._percent:
                self._percent = int(value)
                self.progress.emit(self._percent)

    def cancel(self):
        self.timeout.stop()
        proc, self.worker = self.worker, None
        if proc is not None:
            if proc.state() != C.QProcess.NotRunning:
                proc.kill()
                proc.waitForFinished(100)
            proc.deleteLater()

    def _failed(self, error):
        if self.sender() is self.worker and error == C.QProcess.FailedToStart:
            self.cancel()

    def _finish(self, code, status):
        proc = self.sender()
        if self.worker is not proc:
            return
        self.timeout.stop()
        frame = None
        if code == 0 and status == C.QProcess.NormalExit:
            frame = decode(bytes(proc.readAllStandardOutput()))
            if frame:
                self.progress.emit(100)
                if self.worker is not proc:
                    return
        self.worker = None
        proc.deleteLater()
        if frame:
            self.ready.emit(*frame)


class Frames:
    """Recent fully rendered views. Invalidated on cell switch, edit or history change."""
    def __init__(self, limit=48 << 20):
        self.limit = limit
        self.clear()

    def clear(self):
        self.entries = OrderedDict()
        self.size = 0

    def get(self, key):
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, image, caption, ink, beacons):
        if image.sizeInBytes() > self.limit or len(key[-1]) > 256:
            return
        old = self.entries.pop(key, None)
        if old:
            self.size -= old[0].sizeInBytes()
        self.entries[key] = (image, caption, ink, beacons)
        self.size += image.sizeInBytes()
        while self.size > self.limit or len(self.entries) > 12:
            self.size -= self.entries.popitem(last=False)[1][0].sizeInBytes()
