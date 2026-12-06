"""Check two consecutive short, neutral SANE floor-test legs with no wall losses.

Usage: python3 tests/check_ks_octave_chain.py leg1/Data leg2/Data
"""
import sys
from pathlib import Path

import h5py
import numpy as np


def check_snapshot(directory):
    latest = directory / "snapshot_latest.h5"
    assert latest.is_symlink()
    with h5py.File(latest) as f:
        cuts = f["radial_cuts"][:]
        nr, nt, gr, gt, rr, rt = f["radial_layout"][:]
        assert cuts[0] == 0 and cuts[-1] == nr and rt == 1
        assert len(cuts) == rr + 1
        cells = f["particles_cell"][:]
        offset = 0
        for width, count in zip(np.diff(cuts), f["ptc_num"][:]):
            end = offset + int(count)
            local = cells[offset:end]
            local = local[local != 0xffffffff]
            j, i = np.divmod(local, width + 2 * gr)
            assert np.all((gr <= i) & (i < gr + width))
            assert np.all((gt <= j) & (j < gt + nt))
            offset = end
        assert offset == len(cells)
        live = cells != 0xffffffff
        ids = f["particles_id"][:][live]
        assert len(np.unique(ids)) == len(ids)
        for key in ("E", "p1", "p2", "p3"):
            assert np.isfinite(f["particles_" + key][:][live]).all()
        species = f["particles_flag"][:][live] >> 28
        ne, npair, ni = np.bincount(species, minlength=3)
        assert ne == npair + ni and npair > 0
        weight = f["particles_weight"][:][live].astype(np.float64)
        net = weight[species != 0].sum() - weight[species == 0].sum()
        assert abs(net) < 1.e-10 * weight.sum()
        return int(f["step"][()]), (nt, nr), npair, ni


def check_fields(directory, mesh, after):
    with h5py.File(directory / "grid.h5") as grid:
        shape = grid["x1"].shape
        assert shape == grid["x2"].shape and mesh[0] * shape[1] == mesh[1] * shape[0]
        assert np.all(np.diff(np.hypot(grid["x1"][:], grid["x2"][:]), axis=1) > 0)
    files = sorted(directory.glob("fld.*.h5"))
    assert files
    for path in files:
        with h5py.File(path) as f:
            step = int(f["step"][()])
            assert step > after
            after = step
            for dataset in f.values():
                assert np.isfinite(dataset[()]).all(), (path, dataset.name)
            for key in ("B1", "auxH3", "num_e", "stress_i00", "pair_injected"):
                assert f[key].shape == shape
            g = f["divE"][:] - f["Rho_total"][:]
            db = f["divB"][:]
            print(path, step, "max |divB|", abs(db).max(), "max |G|", abs(g).max())
            # Absolute tolerances for the fp32 short quiet-torus fixture.
            assert abs(db).max() < 1.e-5 and abs(g).max() < 5.e-5
            if step:
                assert np.any(f["pair_injected"][:] > 0)
    return after


if __name__ == "__main__":
    first, second = map(Path, sys.argv[1:])
    step, mesh, pairs, ions = check_snapshot(first)
    final, new_mesh, new_pairs, new_ions = check_snapshot(second)
    assert final > step and mesh == new_mesh and new_pairs > pairs and new_ions == ions
    assert check_fields(first, mesh, -1) <= step
    assert check_fields(second, mesh, step) <= final
