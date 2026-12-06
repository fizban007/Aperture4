"""Print a TOML radial_cuts array from a read-only checkpoint census.

Cuts are zero-based global physical radial columns, including both endpoints.
Both polar halves use the same array. The objective is the largest rank cost
(cell count + particle-cost * live markers). Omit radial_cuts for the legacy
uniform partition. For legacy snapshots --ranks must describe the writer.

Alternatively, set auto_rebalance_radial_cuts = true to compute cuts from
both charged particles and photons at restart. The default work model uses
rebalance_cell_weight = 1.0 and rebalance_ptc_weight = 0.25. Each destination
polar rank has its own census and shares the same radial cuts. Automatic cuts
override radial_cuts only on restart, with the existing MPI rank count.
"""
import argparse
import json
import numpy as np
import h5py


def balanced_cuts(weight, ranks, alignment, guard, inner, outer):
    """Minimize the worst hemisphere work among contiguous aligned slabs."""
    nt, nr = weight.shape
    if min(ranks, alignment) < 1 or nr % alignment:
        raise ValueError("N must be divisible by downsample")
    prefix = np.pad(weight.reshape(nt, nr // alignment, alignment).sum(axis=2).cumsum(axis=1),
                    ((0, 0), (1, 0)))
    widths = np.full(ranks, max(1, guard))
    widths[0] = max(widths[0], inner)
    widths[-1] = max(widths[-1], outer)
    widths = (widths + alignment - 1) // alignment
    m = nr // alignment
    if widths.sum() > m:
        raise ValueError("too few radial cells for these boundaries")
    # Reachable end positions form an interval. Keep all feasible cuts: a
    # greedily saturated early slab can otherwise starve the terminal sponge.
    def solve(limit, recover=False):
        reach = np.zeros(m + 1, bool)
        reach[0] = True
        history = []
        for width in widths:
            ends = np.arange(m + 1)
            earliest = np.maximum.reduce([np.searchsorted(x, x-limit, side="left") for x in prefix])
            last = np.maximum.accumulate(np.where(reach, ends, -1))[np.maximum(0, ends-width)]
            reach = (ends >= width) & (last >= earliest)
            if recover:
                history.append(last)
        if not recover:
            return reach[-1]
        end = m
        cuts = [end]
        for prev in reversed(history):
            end = int(prev[end])
            cuts.append(end)
        return (np.array(cuts[::-1])*alignment).tolist()
    low, high = 0., float(prefix[:, -1].max())
    for _ in range(45):
        mid = (low + high) / 2
        if solve(mid):
            high = mid
        else:
            low = mid
    return solve(high, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot")
    p.add_argument("--mesh", nargs=2, type=int, required=True, metavar=("NR", "NTH"))
    p.add_argument("--ranks", nargs=2, type=int, required=True)
    p.add_argument("--guard", nargs=2, type=int, required=True)
    p.add_argument("--downsample", type=int, default=1)
    p.add_argument("--sponge", type=int, nargs=2, default=(20, 20))
    p.add_argument("--particle-cost", type=float, default=.25,
                   help="cost of a marker in units of one cell update")
    p.add_argument("--json")
    a = p.parse_args()
    if min(*a.mesh, *a.ranks, a.downsample) < 1 or min(*a.guard, *a.sponge) < 0:
        p.error("mesh, rank counts and alignment must be positive; guards and sponges nonnegative")
    if not np.isfinite(a.particle_cost) or a.particle_cost < 0:
        p.error("--particle-cost must be finite and nonnegative")
    nr, nth = a.mesh
    pr, pt = a.ranks
    gr, gt = a.guard
    hist = np.zeros((pt, nr), np.int64)
    with h5py.File(a.snapshot, "r") as f:
        if "radial_cuts" in f:
            cuts = list(map(int, f["radial_cuts"][:]))
            if list(f["radial_layout"][:]) != [nr, nth, gr, gt, pr, pt]:
                raise ValueError("source layout disagrees with arguments")
        else:
            if nr % pr:
                raise ValueError("legacy radial mesh must divide evenly")
            cuts = list(range(0, nr+1, nr//pr))
        if nth % pt or (nth // pt) % a.downsample or len(f["ptc_num"]) != pr*pt:
            raise ValueError("invalid rank layout or particle cost")
        start = 0
        old_live = []
        for rank, count in enumerate(f["ptc_num"][:]):
            ir, it = divmod(rank, pt)
            width = cuts[ir+1]-cuts[ir]
            stop = start+int(count)
            live = 0
            for pos in range(start, stop, 1<<20):
                c = f["particles_cell"][pos:min(stop, pos+(1<<20))]
                c = c[c != np.iinfo(np.uint32).max].astype(np.int64)
                x = c % (width+2*gr)-gr
                y = c // (width+2*gr)-gt
                if np.any((x<0)|(x>=width)|(y<0)|(y>=nth//pt)):
                    raise ValueError(f"non-owned particle in snapshot rank {rank}")
                hist[it, cuts[ir]:cuts[ir+1]] += np.bincount(x, minlength=width)
                live += len(c)
            old_live.append(live)
            start = stop
    cuts = balanced_cuts(nth//pt+a.particle_cost*hist, pr, a.downsample, gr, *a.sponge)
    live = [int(hist[it,l:r].sum()) for l,r in zip(cuts,cuts[1:]) for it in range(pt)]
    print("radial_cuts = "+str(cuts))
    if a.json:
        with open(a.json,"w") as f:
            json.dump(dict(cuts=cuts, old_live=old_live, new_live=live, count=sum(live)),f,indent=2)


if __name__ == "__main__":
    main()
