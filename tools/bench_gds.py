"""Repeatable flat GDS benchmark. Run python -B -m tools.bench_gds DIR [--generate-only].
Use --reuse to benchmark the preserved fixture in a fresh process.
Times exclude verification. PeakWorkingSetSize is cumulative for this process.
The 400 nm GDS window corresponds to wafer sizes 400, 100 and 200 nm at
magnifications 1, 4 and 2. The first move keeps layers and scale fixed.
"""
import argparse
import ctypes
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

COLS = 1600
SPECS = ((1, 0), (2, 0), (2, 1), (3, 0))
STAMP = struct.pack(">12H", *((2026, 1, 1, 0, 0, 0) * 2))
# GDSII v6, one database unit per user unit, 1 nm per database unit.
HEADER = (bytes.fromhex("00060002 0258 001c0102") + STAMP
          + bytes.fromhex("00080206") + b"TEST"
          + bytes.fromhex("00140305 4110000000000000 3944b82fa09b5a54 001c0502")
          + STAMP + bytes.fromhex("00080606") + b"FLAT")
FOOTER = bytes.fromhex("00040700 00040400")


def generate(path, rows=1536):
    # Each closed BOUNDARY occupies 16 big-endian words. LAYER and
    # DATATYPE records each span 6 bytes, so their middle word is shared.
    col = np.arange(COLS, dtype=np.int32)
    left = col * 100
    right = left + 60 + col % 7
    block = np.empty((32, COLS, 16), dtype=">i4")
    block[..., 0] = 0x00040800
    block[..., 1] = 0x00060D02
    for i, (layer, datatype) in enumerate(SPECS):
        block[:, i::4, 2] = layer << 16 | 6
        block[:, i::4, 3] = 0x0E020000 | datatype
    block[..., 4] = 0x002C1003
    block[..., 5] = block[..., 11] = block[..., 13] = left
    block[..., 7] = block[..., 9] = right
    block[..., 15] = 0x00041100
    with path.open("xb") as stream:
        stream.write(HEADER)
        for start in range(0, rows, len(block)):
            row = np.arange(start, start + len(block), dtype=np.int32)[:, None]
            bottom = row * 100
            block[..., 6] = block[..., 8] = block[..., 14] = bottom
            block[..., 10] = block[..., 12] = bottom + 40 + row % 11
            stream.write(block)
        stream.write(FOOTER)


# Hand-tabulated clipped intervals in local GDS nm, independent of the
# writer and of gdstk. A -> B -> C -> D -> A also catches mutated source polygons.
CASES = (
    ((100030, 80020), {(1, 0), (2, 1)}, 1,
     [(-200, -166), (-30, 36), (170, 200)],
     [(-200, -174), (-120, -73), (-20, 28), (80, 129), (180, 200)]),
    ((12430, 140020), {(1, 0), (2, 1)}, 1,
     [(-200, -167), (-30, 35), (170, 200)],
     [(-200, -179), (-120, -78), (-20, 23), (80, 124), (180, 200)]),
    ((12430, 80020), {(2, 0), (3, 0)}, 4,
     [(-130, -66), (70, 136)],
     [(-200, -174), (-120, -73), (-20, 28), (80, 129), (180, 200)]),
    ((150030, 10020), {(2, 1)}, 2,
     [(-200, -170), (170, 200)],
     [(-200, -170), (-120, -80), (-20, 21), (80, 122), (180, 200)]),
)


def verify(cfg, case):
    center, _, mag, xs, ys = case
    if cfg["size"] != 400 / mag or cfg["pattern"] != "custom":
        raise AssertionError(f"wrong layout settings at {center}")
    expected = sorted(sorted((x / mag, y / mag) for x in pair for y in span)
                      for pair in xs for span in ys)
    actual = sorted(sorted((round(x, 6), round(y, 6)) for x, y in shape["points"])
                    for shape in cfg["layout"]["shapes"])
    if actual != expected:
        raise AssertionError(f"{center}: expected {expected}, got {actual}")
    return len(actual)


def peak_mib():
    from ctypes import wintypes as wt

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]

    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wt.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD)
    data = Counters()
    data.cb = ctypes.sizeof(data)
    if not query(handle(), ctypes.byref(data), data.cb):
        raise ctypes.WinError()
    return data.peak / 1024**2


def report(stage, seconds):
    print(f"{stage}: {seconds * 1000:.3f} ms, process peak working set "
          f"{peak_mib():.1f} MiB", flush=True)


def benchmark(path, rounds, rows):
    import litho.cad.gds_ui as gds_ui
    from litho.cad.gds_window import WindowIndex

    start = perf_counter()
    lib = gds_ui.read_library(path)
    report("read_library", perf_counter() - start)
    cell, = lib.top_level()
    if cell.name != "FLAT" or lib.layers_and_datatypes() != set(SPECS):
        raise ValueError("unexpected cell or layers")
    start = perf_counter()
    index = WindowIndex(cell)
    report("WindowIndex", perf_counter() - start)
    if index.bounds is None or not np.allclose(
            index.bounds, ((0, 0), (159963, (rows - 1)*100 + 40 + (rows - 1)%11)), atol=1e-6, rtol=0):
        raise AssertionError(f"unexpected bounds: {index.bounds}")
    times = []
    for i in range(1 + rounds * len(CASES)):
        case = CASES[i % len(CASES)]
        center, specs, mag, _, _ = case
        start = perf_counter()
        cfg = gds_ui.import_config({}, cell, specs, center=center, size=400 / mag,
                                   mag=mag, index=index)
        elapsed = perf_counter() - start
        count = verify(cfg, case)
        if i:
            times.append(elapsed)
        if i <= len(CASES):
            report(f"window {center} layers={sorted(specs)} size={400 / mag:g} mag={mag} "
                   f"verified={count}", elapsed)
    report(f"{len(times)} changes median", np.median(times))
    report("changes p95", np.percentile(times, 95))
    report("changes max", max(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--reuse", action="store_true")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--mib", type=int, choices=(150, 450), default=150)
    args = parser.parse_args()
    rows = 1536 * (args.mib // 150)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    path = args.directory.resolve() / f"flat{args.mib}.gds"
    if not args.reuse:
        path.parent.mkdir(parents=True, exist_ok=True)
        start = perf_counter()
        try:
            generate(path, rows)
        except FileExistsError:
            parser.error(f"{path} already exists, use --reuse or another directory")
        report("generate", perf_counter() - start)
    size = path.stat().st_size
    if size != len(HEADER) + 64 * rows * COLS + len(FOOTER):
        parser.error(f"unexpected size for {path}")
    print(f"{path}  {size} bytes  FLAT  {rows * COLS} rectangles", flush=True)
    if not args.generate_only:
        benchmark(path, args.rounds, rows)


if __name__ == "__main__":
    main()
