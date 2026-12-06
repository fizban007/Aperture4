"""Exercise charge deposition and temporal centering through the single-tile CPU path."""
import array
import math
from pathlib import Path
import subprocess
import sys
import tempfile

driver = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for scheme in ("stock", "cached", "verlet", "staggered"):
        subprocess.run([driver, scheme, ".0048", "500", scheme, "32", "32", "cold"],
                       cwd=folder, check=True, stdout=subprocess.DEVNULL)
    def plane(scheme, when, component):
        side = 36
        result = array.array("d")
        with (folder / f"{scheme}.{when}").open("rb") as f:
            f.seek(component * side * side * result.itemsize)
            result.fromfile(f, side * side)
        return [result[j * side + i] for j in range(14, 22) for i in range(14, 22)]

    # The staged endpoint has precisely the same macrostep and arithmetic on CPU.
    assert (folder / "stock.final").read_bytes() == (folder / "cached.final").read_bytes()
    accuracy = {}
    for scheme in ("stock", "verlet", "staggered"):
        initial = plane(scheme, "initial", 2)
        field = plane(scheme, "final", 2)
        integral = plane(scheme, "final", 8)
        assert max(abs((d + j) / d0 - 1) for d, j, d0 in zip(field, integral, initial)) < 2e-4
        accuracy[scheme] = abs(sum(d / d0 for d, d0 in zip(field, initial)) / len(initial)
                               - math.cos(10 * 2.4))
    # The finite KS mesh shifts the phase slightly even as dt -> 0.
    assert max(accuracy["verlet"], accuracy["staggered"]) < 0.3 * accuracy["stock"], accuracy
