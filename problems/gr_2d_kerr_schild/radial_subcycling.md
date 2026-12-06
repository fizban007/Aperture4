# Experimental 2D Kerr–Schild radial subcycling

The environment clock, MPI exchange and output cadence use the fine timestep
`dt = h`. Activate the single radial split with these TOML settings.

```toml
ks_subcycle = true          # default false
r_split = 8.0               # nearest interior Yee radial face, in M
ks_subcycle_ratio = 2       # 1, 2 or 4
ks_subcycle_orbits = false  # default false
```

With the feature off the simulation uses the existing predictor and pusher.
With it on, ratio 1 is a uniform-time control using the same spatial choice
of integrators as the split. The mode supports fresh starts. Resuming its
multistep history and in-flight orbits from a snapshot is not implemented.

## Fields and interface fluxes

The inner edges use the usual finite number of Picard iterations for the
theta-method. At the outer edges the scheme samples the metric constitutive
law at the start of each interval of length `H = ratio * h`. The explicit
Adams–Bashforth average of the last three line EMFs has coefficients
`(23, -16, 5)/12`. Startup uses Euler and then AB2. The same rule applies
to the magnetic line integral H in Ampère's law. The outer field update has
an explicit wave stability limit. The user must resolve waves and plasma
response at the local coarse timestep, including when `use_implicit = true`.

Each shared Yee edge has a single time integral. Each adjacent curl, including
the fine curl at the split, consumes the same contribution. Distributing one
coarse integral over the fine ticks gives synchronized intermediate fields
for particle gathering. After one macrostep the circulation equals the sum
of all fine circulations. Interior incidence identities still give
`div(curl) = 0` on both staggerings up to roundoff. Physical sponges and
initial constraint error have their usual independent effects.

The normal current flux through every dual face is the sum of the individual
fine Esirkepov transfers. Ampère applies each transfer once on that tick.
Thus the macro current integral telescopes against the difference of the
endpoint charge shapes. This implementation preserves the existing current
filter, axis handling, excision and guard exchange. It continues to form both
curls and exchange predictor guards on the fine clock.

## Optional coarse charged orbits

With `ks_subcycle_orbits = true`, a resident particle in the coarse interior
takes one ordinary Boris/geodesic push of length `H` in the fields at the
start of the interval. A cached endpoint supplies a linear trajectory in
cell coordinates and covariant momentum on intermediate ticks. Each actual
segment deposits normally and the last tick lands on the stored endpoint.
The intermediate energy is reconstructed from the KS mass shell. Both sides
of the temporal interface, MPI edges and physical boundaries retain a
three-cell fine collar. Appended particles use fine steps until the next
interval. An interval with a sort before its last tick uses fine orbits.
These rules keep cached endpoints local to the owning rank and slot.

The orbital option supports the empty particle physics policy with radiation
off. Its preflight bound is `r_split >= 2` and
`2 H < r_split * min(delta_log_r, delta_theta)`, using the snapped radius.
This bounds particle travel for the one-cell stencil. It does not bound the
gyrofrequency or guarantee accuracy in an evolving electric field. Compare a
new configuration with ratio 1 at the same output times.

The regression executable `test_gr2d_subcycle` covers co-located neutral
pairs that separate and cross both ways, the dense-orbit endpoint, inner
predictor parity, and the reflected and transmitted pulse. The MPI CTest
`gr2d_subcycle_mpi2` places the split on the rank boundary.

## Independent radial rank groups

For the quiet SANE experiment, `torus_ei_vertB -c config.toml` selects independent patch clocks with `ks_multioctave = true`. The default is false. Each MPI rank owns a contiguous radial slab and the full polar domain. Use one rank per accelerator and `ranks = [world_size, 1]`. One to four strictly increasing internal interfaces give clock strides from 1 through 16. A radius snaps to the nearest downsample-aligned radial face. Cell numbers are zero-based global face indices.

```toml
ks_multioctave = true
ks_octave_radii = [2.0, 4.0, 8.0, 16.0]  # alternatively ks_octave_cells
ks_level_sort_intervals = [20, 20, 20, 20, 20]
ks_profile_every_macro = 1000
use_radiation = false
use_bh_injector = false
snapshot_interval = 0
```

The finest step is `dt`. Set `max_steps` to end at a common clock endpoint. The five-level example takes 16 fine steps per macrostep. Sort intervals count updates of each level. Zero disables its periodic sort. The driver samples charge on common endpoints at the least common multiple of the requested fine-tick `rho_interval` and the largest stride. Profile output, including the last profile, must coincide with one of those samples. `ks_timing_only = true` suppresses the final field dump. `ks_trace_bulk = true` writes per-rank intervals suitable for comparing concurrent execution.

The quiet loader uses 16 markers in each fully populated cell, spin 0.99, ion-normalized mass ratio 8, torus temperature 0.04 and radii 6.2 and 12. The comparison evolves the two-correction KS field integrator (implicit weight 0.53), a determinant-one Boris kick with half-step momenta, and a covariant geodesic drift. The standalone comparison disables both radial sponges. In `torus_ei_vertB`, `damping_length` selects the outer sponge on the outermost slab. For accreting runs set `ks_inner_excision = true`. Only the physical inner rank drains the last particle endpoint, filters the wall current and evolves the normal D face. The standalone comparison produces additive proper-volume profile tiles. Recover the magnetic energies, stress, species temperatures, horizon observables and constraint profiles with `tests/analyze_ks_octaves.py`. For an imported snapshot, add its saved time to the elapsed time axis.

For a fresh start, the cut planner minimizes the maximum of (cell work + marker work) / clock stride using the quiet-loader census. Explicit `radial_cuts` are also accepted when they contain every temporal interface. For `-r path/to/synchronous_snapshot.h5`, set `auto_rebalance_radial_cuts = true`. The importer reads the global census, remaps particle cells and momenta, and reads the total D and B from the stock snapshot. Supply `restart_ranks` for a legacy uniform snapshot with a different radial/polar rank arrangement. Both layouts must have the same total rank count. Input snapshots must use this metric, normalization and geometry and contain no live photons. With `ks_multioctave = true`, `torus_ei_vertB` writes standard fields and snapshots at shared clock endpoints. Output intervals count fine ticks. Choose multiples of the largest stride for exact output steps. Use `snapshot_interval` for rotating snapshots and `special_snapshot_interval` for permanent ones. On SIGUSR1 the driver finishes the macrostep, saves the synchronized particles and fields, and exits. Restart with `-r Data/snapshot_latest.h5` and an absolute `max_steps`. Set `use_bh_injector = true` to apply the pair floor on each patch's local clock. Keep radiation disabled. `ks_min_ptc_capacity` reserves at least this many marker slots on each rank, including initially empty slabs.

The standalone target uses the same implementation. For example, after building `torus_multioctave`, invoke `torus_multioctave octaves torus 2048 1536 20000 5 disk study.toml` on all ranks. The positional step count is in macrosteps. Set `patch_dt = 0.000625` for the 200 M experiment. Change only `octaves` to `weighted` to run the matched uniform-time Fix 2 control. The test entry point `gr2d_stage23` also resolves to this implementation.
