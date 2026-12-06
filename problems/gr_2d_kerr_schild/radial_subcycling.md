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
