"""Run both normalizations through the production torus loader, pusher and solver."""
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def evolve(work, ion_units, active_floor=False):
    work.mkdir()
    scale = 1 if ion_units else 8
    config = work / "input.toml"
    config.write_text("""
N = [32, 32]
guard = [2, 2]
ranks = [1, 1]
lower = [0.0, 0.0]
size = [3.8, 3.141592653589793]
dt = 0.0005
max_steps = 4
bh_spin = 0.99
damping_length = 3
damping_length_horizon = 3
max_ptc_num = 8192
max_ph_num = 1
ptc_buffer_size = 64
ph_buffer_size = 1
max_tracked_num = 64
tracked_fraction = 0.0
sort_interval = 0
ppc = 8
torus_r_lower = 6.2
torus_r_max = 12.0
torus_temp = 0.02
q_e = 0.75
ion_mass = 8.0
num_species = 3
use_radiation = false
use_bh_injector = true
inj_start_time = {}
inj_density_floor = 0.1
output_dir = "Data"
fld_output_interval = 4
rho_interval = 1
snapshot_interval = 4
ptc_output_interval = 0
output_on_initial_step = false
downsample = 1
current_smoothing = 1
log_level = 0
normalize_to_ion_mass = {}
Bp = {}
torus_max_density = {}
""".format(0.001 if active_floor else 250.0, str(ion_units).lower(), scale * 0.5, scale * 2.0))
    subprocess.run([sys.argv[1], "-c", "input.toml"], cwd=str(work), check=True)
    return work / "Data"


def datasets(path, names):
    # h5dump ships with the HDF5 tools already used by the acceptance tests.
    cmd = ["h5dump", "-y", "-w", "0", "-m", "%.17g"]
    for name in names:
        cmd.extend(["-d", name])
    output = subprocess.check_output(cmd + [str(path)], universal_newlines=True)
    groups = re.findall(r'DATASET "([^"]+)"\s*\{.*?DATA\s*\{([^}]*)\}', output, re.S)
    data = {k.lstrip("/"): [float(x) for x in values.split(",")]
            for k, values in groups}
    assert set(data) == set(names), (path, list(data))
    return data


def compare(file_a, file_b, factors):
    a, b = datasets(file_a, factors), datasets(file_b, factors)
    for key, factor in factors.items():
        assert len(a[key]) == len(b[key]) > 0, key
        assert all(math.isfinite(y) and x / factor == y
                   for x, y in zip(a[key], b[key])), key
    return b


with tempfile.TemporaryDirectory(prefix="ks_ion_torus_") as tmp:
    root = Path(tmp)
    old = evolve(root / "electron", False)
    new = evolve(root / "ion", True)
    fields = {f + str(i): 8 for f in ("E", "B", "J") for i in (1, 2, 3)}
    fields.update({k: 8 for k in ("Rho_i", "Rho_e", "Rho_p")})
    f = compare(next(old.glob("fld.*.h5")), next(new.glob("fld.*.h5")), fields)
    assert all(any(f[k]) for k in ("B1", "E1", "J1", "Rho_i", "Rho_e"))
    parts = {"particles_" + k: 1 for k in
             ("x1", "x2", "x3", "p1", "p2", "p3", "E", "cell", "flag")}
    parts["particles_weight"] = 8
    p = compare(next(old.glob("snapshot[0-9]*.h5")),
                next(new.glob("snapshot[0-9]*.h5")), parts)
    assert any(p["particles_weight"]) and any(p["particles_p1"])
    print("Exact 8:1 field, current, charge and weight scaling; identical positions and"
          " four-velocities for {} slots after steps 0 through 4.".format(len(p["particles_cell"])))


    # Exercise actual registration order, including the initial e-i population's
    # ID counter, in a radiation-free torus with a live funnel source.
    active = evolve(root / "floor", True, active_floor=True)
    f = datasets(next(active.glob("fld.*.h5")), ["Rho_p", "pair_injected"])
    assert any(x > 0 for x in f["Rho_p"]) and any(x > 0 for x in f["pair_injected"])
    snap = datasets(next(active.glob("snapshot[0-9]*.h5")), ["particles_id"])
    ids = snap["particles_id"]
    assert len(ids) > len(p["particles_cell"]) and len(set(ids)) == len(ids)
