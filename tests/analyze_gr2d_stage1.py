"""Compare synchronized single-tile outputs. Usage: analyze_gr2d_stage1.py MATRIX [REFERENCE_MATRIX]."""
import json
import sys
from pathlib import Path

import numpy as np


def read(prefix):
    nr, nt, dt, steps, count, k0, k, sec = np.loadtxt(str(prefix) + ".meta")
    nr, nt = int(nr), int(nt)

    def fields(suffix):
        raw = np.fromfile(str(prefix) + suffix, dtype=np.float64).reshape(9, nt + 4, nr + 4)
        if not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite field in {prefix}{suffix}")
        # D, B and integrated J live on their native Yee staggers. Interpolate
        # each to the cell center before taking its norm in the spatial metric.
        for j, stagger in enumerate((6, 5, 3, 1, 2, 4, 6, 5, 3)):
            if stagger & 1:
                raw[j, :, :-1] = (raw[j, :, :-1] + raw[j, :, 1:]) * 0.5
            if stagger & 2:
                raw[j, :-1, :] = (raw[j, :-1, :] + raw[j, 1:, :]) * 0.5
        return raw[:, 2:-2, 2:-2]

    if not np.isfinite([k0, k, sec]).all():
        raise ValueError(f"Invalid energy or timing in {prefix}")
    meta = dict(dt=dt, steps=int(steps), n=int(count), K0=k0, K=k, ms=1000 * sec / steps)
    return fields(".initial"), fields(".final"), meta


def compare(folder, reference_folder=None):
    # Lanes 0,1,2,3 use 4h,2h,h,h/2. Lane 4 contains the two centered h/4
    # controls. Lanes 5,6,7 repeat 0,1,2 in reverse execution order.
    runs = {}
    for meta in sorted(folder.glob("[0-7]/*.meta")):
        runs[f"{meta.parent.name}/{meta.stem}"] = read(meta.with_suffix(""))
    local_initial = runs["4/verlet"][0]
    ref_ic, reference, ref_meta = (read(reference_folder / "4/verlet")
                                   if reference_folder else runs["4/verlet"])
    nt, nr = reference.shape[1:]
    dx = np.log(22 / 7.5) / nr
    r, th = np.meshgrid(7.5 * np.exp((np.arange(nr) + .5) * dx),
                        (np.arange(nt) + .5) * np.pi / nt)
    spin = .99
    g22 = r*r + (spin * np.cos(th))**2
    z = 2*r / g22
    sin_th = np.sin(th)
    g11 = 1 + z
    g13 = -spin * g11 * sin_th**2
    g33 = (r*r + spin**2 * (1 + z * sin_th**2)) * sin_th**2
    volume = r * g22 * np.sqrt(g11) * sin_th * dx * np.pi / nt
    weight = volume * ((r > 10) & (r < 16) & (np.abs(th - np.pi/2) < .6))

    def squared(vector):
        x, y, phi = vector
        return np.sum(weight * (g11*x*x + g22*y*y + g33*phi*phi + 2*g13*x*phi))

    def differences(final, ref, kinetic, ref_kinetic):
        result = {}
        for offset, label in ((0, "D"), (3, "B"), (6, "I")):
            plane = slice(offset, offset + 3)
            result[label] = float(np.sqrt(squared(final[plane] - ref[plane]) / squared(ref[plane])))
        result["U"] = float(squared(final[:3]) / squared(ref[:3]) - 1)
        result["K"] = float(kinetic / ref_kinetic - 1)
        return result

    table = {}
    for key, (initial, final, meta) in runs.items():
        if not np.array_equal(local_initial, initial):
            raise ValueError(f"IC mismatch for {key}")
        if meta["n"] != ref_meta["n"] or abs(meta["dt"] * meta["steps"]
                                             - ref_meta["dt"] * ref_meta["steps"]) > 1.e-12:
            raise ValueError(f"Unmatched population or time for {key}")
        lane, scheme = key.split("/")
        entry = {
            "run": meta, "ref": differences(final, reference, meta["K"], ref_meta["K"]),
            "initial_rel_D": float(np.sqrt(squared(initial[:3] - ref_ic[:3]) / squared(ref_ic[:3]))),
            "initial_rel_B": float(np.sqrt(squared(initial[3:6] - ref_ic[3:6]) / squared(ref_ic[3:6]))),
            "U0": 0.5 * squared(initial[:3]), "U": 0.5 * squared(final[:3]),
            "B_energy": 0.5 * squared(final[3:6]),
        }
        comparisons = {"stock": f"{lane}/stock", "verlet": f"{lane}/verlet"}
        if lane in ("0", "1", "2", "3"):
            comparisons["halved"] = f"{int(lane) + 1}/{scheme}"
        for label, reference_key in comparisons.items():
            if reference_key in runs:
                _, other, other_meta = runs[reference_key]
                entry[label] = differences(final, other, meta["K"], other_meta["K"])
        table[key] = entry
    return table


if __name__ == "__main__":
    ref_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(compare(Path(sys.argv[1]), ref_dir), indent=2, allow_nan=False))
