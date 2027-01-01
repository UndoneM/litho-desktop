"""Generate tmp/reticle18.gds with python -B -m tools.bench_reticle.

Coordinates are mask nm. At 1x, a 400 nm square centered at (0, 0)
contains only the top-level 1/0 edit target. Repeat at (-51978000,
-65978000) and 4000 nm to its right to compare neighboring instances.
"""
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import gdstk


OUTPUT = Path(__file__).resolve().parents[1] / "tmp" / "reticle18.gds"
HALF_X, HALF_Y = 52_000_000, 66_000_000
FIRST = (-51_978_000, -65_978_000)


def generate(path):
    lib = gdstk.Library(name="BENCH18", unit=1e-9, precision=1e-9)
    pixel = lib.new_cell("PIXEL")
    pixel.add(
        gdstk.rectangle((-40, -80), (40, 80), layer=1),
        gdstk.rectangle((80, -30), (140, 30), layer=2),
        gdstk.rectangle((-1500, 500), (500, 1500), layer=1),
        gdstk.rectangle((600, -1500), (1600, 500), layer=2),
    )

    # Each 4 mm die has 20 x 20 blocks. Leave 20 um on either side
    # of each block's active area, including along the central streets.
    block = lib.new_cell("BLOCK")
    block.add(gdstk.Reference(pixel, (22000, 22000), columns=40, rows=40,
                              spacing=(4000, 4000)))
    die = lib.new_cell("DIE")
    die.add(gdstk.Reference(block, columns=20, rows=20, spacing=(200000, 200000)))
    top = lib.new_cell("RETICLE18")
    top.add(gdstk.rectangle((-60, -40), (60, 40), layer=1))
    top.add(gdstk.Reference(die, (-HALF_X, -HALF_Y), columns=26, rows=33,
                            spacing=(4_000_000, 4_000_000)))

    # Inset corner squares establish the exact physical extents on both layers.
    for x in (-HALF_X, HALF_X - 10000):
        for y in (-HALF_Y, HALF_Y - 10000):
            for layer in (1, 2):
                top.add(gdstk.rectangle((x, y), (x + 10000, y + 10000), layer=layer))

    path.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(path, timestamp=datetime(2026, 1, 1))


def verify(path):
    lib = gdstk.read_gds(path)
    top, = lib.top_level()
    if lib.unit != 1e-9 or lib.precision != 1e-9 or top.name != "RETICLE18":
        raise ValueError("Unexpected GDS units, precision or root")
    if top.bounding_box() != ((-HALF_X, -HALF_Y), (HALF_X, HALF_Y)):
        raise ValueError("Unexpected reticle bounds")

    # Count the serialized hierarchy without expanding any repetitions.
    @lru_cache(None)
    def counts(cell):
        result = Counter((p.layer, p.datatype) for p in cell.polygons)
        for ref in cell.references:
            for spec, n in counts(ref.cell).items():
                result[spec] += n * max(1, ref.repetition.size)
        return result

    total = counts(top)
    if total != {(1, 0): 1_098_240_005, (2, 0): 1_098_240_004}:
        raise ValueError(f"Unexpected polygon counts: {total}")
    return total


if __name__ == "__main__":
    generate(OUTPUT)
    totals = verify(OUTPUT)
    print(f"{OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"RETICLE18: {sum(totals.values()):,} polygons {dict(totals)}")
    print("400 nm window at (0, 0): 1/0 = 120 x 80 nm, 2/0 empty")
    print(f"400 nm window at {FIRST} or {(FIRST[0] + 4000, FIRST[1])}: "
          "1/0 = 80 x 160 nm, 2/0 = 60 x 60 nm at (+110, 0)")
