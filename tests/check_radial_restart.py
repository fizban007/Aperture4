"""Eight-rank restart fixture with an independent exhaustive minimax oracle."""
import itertools
import pathlib
import subprocess
import sys


def oracle(dims, cell_weight=1.0, marker_weight=0.25):
    nr, nt = dims
    ht = 32 // nt
    prefix = []
    for t in range(nt):
        counts = []
        for x in range(128):
            keys = [128 * y + x for y in range(t * ht, (t + 1) * ht)]
            counts.append(sum((k + 1) % 3 == 0 for k in keys)
                          + sum((k + 2) % 3 == 0 and x >= 100 and k // 128 < 16 for k in keys))
        prefix.append([0, *itertools.accumulate(counts)])
    scores = []
    for mid in itertools.combinations(range(4, 128, 4), nr - 1):
        cuts = (0, *mid, 128)
        if cuts[1] < 20 or 128 - cuts[-2] < 20:
            continue
        peak = max(cell_weight * ht * (r - l) + marker_weight * (p[r] - p[l])
                   for l, r in zip(cuts, cuts[1:]) for p in prefix)
        # Ties use the latest reachable predecessor, from the last slab back.
        scores.append((peak, tuple(-x for x in reversed(mid)), cuts))
    return list(min(scores)[2])


exe, launcher, flag, *extra = sys.argv[1:]
normal = [4, 2]
reshaped = [2, 4]
manual = [0, 20, 56, 84, 128]
enable = "auto_rebalance_radial_cuts = true"
disable = "auto_rebalance_radial_cuts = false"
static = f"radial_cuts = {manual}"
writer = "restart_ranks = [4,2]"
# A same-layout restore preserves holes. Repartition deliberately drops them.
default_cuts = oracle(normal)
holes = "expect_holes = true" if default_cuts == [0, 32, 64, 96, 128] else ""
cases = [
    ("legacy", "", "legacy.h5", normal, [], []),
    ("weighted", "legacy.h5", "weighted.h5", normal, [static], manual),
    ("restored", "weighted.h5", "", normal, [], []),
    ("reshaped", "legacy.h5", "", reshaped,
     ["radial_cuts = [0,48,128]", writer], [0, 48, 128]),
    ("fresh_auto", "", "", normal, [enable], []),
    ("fresh_manual", "", "", normal, [enable, static], manual),
    ("off", "legacy.h5", "", normal, [disable, "expect_holes = true"], []),
    ("off_manual", "legacy.h5", "", normal, [disable, static], manual),
    ("auto_default", "legacy.h5", "", normal, [enable, holes], default_cuts),
    ("auto", "legacy.h5", "auto.h5", normal,
     [enable, "rebalance_ptc_weight = 8.0"], oracle(normal, 1, 8)),
    ("re_auto", "auto.h5", "", normal, [enable, static], default_cuts),
    ("reshaped_auto", "legacy.h5", "", reshaped,
     [enable, writer, "rebalance_cell_weight = 0.0"], oracle(reshaped, 0)),
]
for name, src, dst, ranks, settings, expected in cases:
    config = pathlib.Path(name + ".toml")
    options = "\n".join(settings)
    config.write_text(f'''N = [128,32]
ranks = {ranks}
guard = [2,2]
size = [4.0,3.0]
lower = [0.0,0.0]
periodic_boundary = [true,true]
downsample = 4
log_level = 1
ptc_buffer_size = 128
ph_buffer_size = 128
ptc_segment_size = 128
dt = 0.001
output_dir = "Data_{name}"
input_fixture = "{src}"
output_fixture = "{dst}"
{options}
''' + (f"expected_fixture_cuts = {expected}\n" if expected else ""))
    print(name, ranks, expected, flush=True)
    args = [launcher, flag, "8", *extra, exe, "-c", str(config)]
    if src:
        args.extend(["-r", src])
    subprocess.run(args, check=True)
