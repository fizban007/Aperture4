"""Analyze raw Stage 2/3 rank outputs. Usage: analyze_gr2d_stage23.py DIRECTORY."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def waves(folder):
    result = {}
    for direction in ("wave-out", "wave-in"):
        traces = {}
        for layout in ("single", "uniform", "split"):
            files = sorted(folder.glob(f"{direction}-{layout}.*.wave"))
            raw = np.concatenate([np.loadtxt(f, ndmin=2) for f in files if f.stat().st_size])
            traces[layout] = [raw[raw[:, 1] == r] for r in (10.7, 11.9)]
        up = 0 if direction == "wave-out" else 1
        a, b = traces["uniform"][up], traces["split"][up]
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        incident = np.max(np.abs(a[:, 2]))
        late = a[:, 0] > (1.7 if up == 0 else 1.35)
        far, other = traces["uniform"][1-up], traces["split"][1-up]
        np.testing.assert_array_equal(far[:, 0], other[:, 0])
        result[direction] = dict(incident=float(incident), transmitted=float(max(abs(far[:, 2]))),
                                 late_added=float(max(abs(b[late, 2]-a[late, 2])) / incident),
                                 transmitted_difference=float(max(abs(other[:, 2]-far[:, 2])) / max(abs(far[:, 2]))))
        single = traces["single"][up]
        np.testing.assert_array_equal(single[:, 0], a[:, 0])
        result[direction]["uniform_single_difference"] = float(max(abs(a[:, 2]-single[:, 2]))/incident)
        if result[direction]["late_added"] > .002 or result[direction]["transmitted_difference"] > .005:
            raise ValueError(f"Pulse reflection/transmission regression: {result[direction]}")
        if incident <= .02 or result[direction]["transmitted"] <= .02:
            raise ValueError(f"Pulse failed to reach both probes: {direction}")
    return result


def trace_counts(folder):
    counts = {}
    for path in sorted(folder.glob("trace-*")):
        rank = int(path.name.split("-")[1])
        def records(suffix):
            with next(path.rglob("*_"+suffix+"_trace.csv")).open() as file:
                return list(csv.DictReader(file))
        markers, hip = records("marker_api"), records("hip_api")
        ticks = [m for m in markers if m["Function"] == "ordinary_inner_tick"]
        calls = [c for c in hip if any(int(m["Start_Timestamp"]) <= int(c["Start_Timestamp"])
                                      < int(m["End_Timestamp"]) for m in ticks)]
        launches = sum("LaunchKernel" in c["Function"] for c in calls)
        row = np.loadtxt(folder / f"profile.{rank}.meta")
        coarse = int(row[1]) == 2
        if not ticks or (coarse and (calls or row[15] or row[16])) or (not coarse and not launches):
            raise ValueError(f"Ordinary tick evidence failed on rank {rank}")
        counts[rank] = dict(coarse=coarse, ticks=len(ticks), hip_calls=len(calls), launches=launches,
                            visits=int(row[15]), sends=int(row[16]), macro_sends=int(row[13]-row[16]))
    return counts


def load_arm(folder, label, dtype=np.float32):
    rows = np.stack([np.loadtxt(p) for p in sorted(folder.glob(label+".*.meta"))])
    nr = int(max(rows[:, 3]))
    planes = None
    for row in rows:
        rank, lo, hi = map(int, row[[0, 2, 3]])
        slab = np.fromfile(folder / f"{label}.{rank}.bin", dtype).reshape(9, -1, hi-lo)
        if planes is None:
            planes = np.empty((9, slab.shape[1], nr), np.float64)
        planes[:, :, lo:hi] = slab
    if not np.isfinite(planes).all():
        raise ValueError(f"Nonfinite field in {label}")
    for k, stagger in enumerate((6, 5, 3, 1, 2, 4, 6, 5, 3)):
        if stagger & 1:
            planes[k, :, :-1] = (planes[k, :, :-1]+planes[k, :, 1:])*.5
        if stagger & 2:
            planes[k, :-1, :] = (planes[k, :-1, :]+planes[k, 1:, :])*.5
    return rows, planes


def differences(p, ref, r_min=6.2, r_max=40.):
    nt, nr = p.shape[1:]
    r, th = np.meshgrid(np.exp((np.arange(nr)+.5)*4.5/nr), (np.arange(nt)+.5)*np.pi/nt)
    # The last radial/axis rows lack a neighbor for recentering and lie outside this disk mask.
    a = .99
    g22 = r*r+(a*np.cos(th))**2
    z = 2*r/g22
    g11 = 1+z
    sn = np.sin(th)
    g13 = -a*g11*sn**2
    g33 = (r*r+a*a*(1+z*sn**2))*sn**2
    volume = r*g22*np.sqrt(g11)*sn*((r>r_min)&(r<r_max)&(abs(th-np.pi/2)<.6))

    def norm(v):
        x, y, ph = v
        return np.sum(volume*(g11*x*x+g22*y*y+g33*ph*ph+2*g13*x*ph))
    result = {key: float(np.sqrt(norm(p[k:k+3]-ref[k:k+3])/norm(ref[k:k+3])))
              for k, key in ((0, "D"), (3, "B"), (6, "I"))}
    result["U_D"] = float(norm(p[:3])/norm(ref[:3])-1)
    return result


def benchmark(folder, dtype=np.float32):
    labels = sorted({p.name.rsplit(".", 2)[0] for p in folder.glob("*.meta")})
    result = {}
    w0, ref = load_arm(folder, "weighted-0", dtype)
    for label in labels:
        rows, planes = load_arm(folder, label, dtype)
        if rows[:, 4].sum() != w0[:, 4].sum() or rows[:, 5].sum() != w0[:, 4].sum():
            raise ValueError(f"Population mismatch on {label}: {rows[:, 4:6].sum(axis=0)}")
        fine_ticks = max(rows[:, 10]*rows[:, 1])
        elapsed = fine_ticks*.0012
        slow = rows[np.argmax(rows[:, 6])]
        by_group = {}
        for ratio in set(rows[:, 1].astype(int)):
            group = rows[rows[:, 1]==ratio]
            by_group[str(ratio)] = dict(ranks=len(group), max_bulk=float(max(group[:, 7])/elapsed),
                                        max_wait=float(max(group[:, 9])/elapsed),
                                        max_seam=float(max(group[:, 8])/elapsed))
        result[label] = dict(wall_per_M=float(slow[6]/elapsed), time_M=elapsed,
                             live=int(rows[:, 5].sum()), slow_rank=int(slow[0]),
                             slow_bulk_seam_wait=(slow[7:10]/elapsed).tolist(),
                             by_group=by_group, cuts=rows[:, 2].astype(int).tolist()+[int(max(rows[:, 3]))],
                             vs_weighted=differences(planes, ref))
        if (rows[rows[:, 1]==2, 15:17] != 0).any():
            raise ValueError("Coarse ordinary-tick work")
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    output = (dict(waves=waves(folder), ordinary_ticks=trace_counts(folder))
              if list(folder.glob("*.wave")) else benchmark(folder, np.float64 if "--fp64" in sys.argv[2:] else np.float32))
    print(json.dumps(output, indent=2, allow_nan=False))
