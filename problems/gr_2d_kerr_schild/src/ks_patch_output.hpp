// Production I/O runs only at a shared time. Give the stock exporter a
// disposable, integer-time particle pool with ordinary (unpadded) cell IDs.
// The simulation's half-step pool, including its slot order, stays untouched.
using Exporter = data_exporter<Conf, exec_policy_dynamic>;
using Moments = compute_moments_gr_ks<Conf, exec_policy_dynamic>;
using Tracker = gather_tracked_ptc<Conf, exec_policy_dynamic>;

struct OutputCadence {
  int fld, tracked, snap, permanent, perf;
  bool initial;
  explicit OutputCadence(int macro) {
    auto& p = sim_env().params();
    auto interval = [&](const char* key, int fallback, bool required = false) {
      auto v = p.get_as<int64_t>(key, fallback);
      if (v < (required ? 1 : 0) || v > INT_MAX)
        throw std::invalid_argument(std::string(key) +
                                    " is outside its supported interval range");
      return int(v);
    };
    fld = interval("fld_output_interval", 100 * macro, true);
    tracked = interval("ptc_output_interval", fld);
    snap = interval("snapshot_interval", 0);
    permanent = interval("special_snapshot_interval", 0);
    if (p.get_as<int64_t>("num_snapshots", 2) < 2)
      throw std::invalid_argument(
          "Chained runs require at least two rotating snapshot slots");
    perf = std::max<int64_t>(1, p.get_as<int64_t>("perf_interval", 100));
    initial = p.get_as<bool>("output_on_initial_step", true);
  }
};

// The stock resampler reads through the upper Yee vertex of the last
// owned cell. Reflux has corrected the owner, not the neighbor's predictor.
void
copy_source_guards(Coupling& c) {
  const auto& g = c.g;
  const int rows = c.ny;
  auto ext = c.grid.extent();
  int sizes[2]{};
  for (bool receive : {false, true}) {
    for (int s = 0; s < 2; ++s) {
      if (!g.neighbor_ratio(s)) continue;
      sizes[s] = 4 * rows;
      const int i =
          receive ? (s ? g.right : g.left - 1) : (s ? g.right - 1 : g.left);
      auto buf = (receive ? c.flux[s].rx : c.flux[s].tx).data();
      Exec::launch(
          [=] LAMBDA(auto q, auto j) {
            Exec::loop(0, rows, [&] LAMBDA(int y) {
              auto idx = Conf::idx(index_t<2>(i, y), ext);
              if (receive) {
                q[idx] = buf[4 * y];
                for (int k = 0; k < 3; ++k) j[k][idx] = buf[4 * y + k + 1];
              } else {
                buf[4 * y] = q[idx];
                for (int k = 0; k < 3; ++k) buf[4 * y + k + 1] = j[k][idx];
              }
            });
          },
          c.rho[0], c.J);
    }
    if (!receive) exchange(g, c.flux, sizes, sizes, 0, 610, c.stats);
  }
}

void
output_endpoint(Coupling& c, Exporter& io, Moments& moments, Tracker& tracker,
                const OutputCadence& cadence, int step, bool stop) {
  const auto& g = c.g;
  const auto dt = g.h * g.ratio;
  auto due = [&](int interval) {
    return interval && (step == 0 || step % interval < g.macro);
  };
  const bool science = due(cadence.fld) && (step || cadence.initial);
  const bool tracked = due(cadence.tracked) && (step || cadence.initial);
  const bool scheduled = step && due(cadence.snap);
  const bool permanent = step && due(cadence.permanent);
  if (!science && !tracked && !scheduled && !permanent && !stop) return;
  // On one shared time surface J is the macro-mean of the Esirkepov
  // deposits, including the currents integrated by the other clock.
  if (step) {
    auto extent = c.grid.extent();
    T inv_dt = 1.0 / (g.h * g.macro);
    Exec::launch(
        [=] LAMBDA(auto j, auto integrated) {
          Exec::loop(size_t(0), extent.size(), [&] LAMBDA(size_t n) {
            for (int k = 0; k < 3; ++k)
              j[k][n] = integrated[3 * n + k] * inv_dt;
          });
        },
        c.J, c.integral);
  }

  // Only the fine-side right collar can reside on a different field owner.
  buffer<int> count(1, Exec::tmp_mem_type());
  count.assign(Exec::exec_tag{}, 0);
  auto ext = c.grid.extent();
  auto n = c.pt.number();
  const int right = g.right;
  if (g.pright > right) {
    Exec::launch(
        [=] LAMBDA(auto p, auto out) {
          Exec::loop(size_t(0), n, [&] LAMBDA(size_t k) {
            if (p.cell[k] != empty_cell &&
                get_pos(Conf::idx(p.cell[k], ext), ext)[0] >= right)
              atomic_add(out, 1);
          });
        },
        c.pt, count);
  }
  int send = 0, recv = 0;
  count.copy_prefix_to_host(&send, 1);
  MPI_Sendrecv(&send, 1, MPI_INT,
               g.rank + 1 < g.ranks ? g.rank + 1 : MPI_PROC_NULL, 600, &recv, 1,
               MPI_INT, g.rank ? g.rank - 1 : MPI_PROC_NULL, 600,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  particles_t scratch(std::max<size_t>(1, n + recv), c.pt.mem_type());
  scratch.copy_from(c.pt);
  scratch.ptc_id().copy_from(c.pt.ptc_id());
  auto& active = static_cast<particles_t&>(c.pt);
  std::swap(active, scratch);
  c.mover.kick_only(T(.5 * dt));
  c.migrate(0, true);
  if (science) {
    copy_source_guards(c);
    moments.update(dt, 0);
    auto& B = data<vector_field<Conf>>("B");
    auto& D = data<vector_field<Conf>>("E");
    c.solver.compute_aux_E(B, D);
    c.solver.compute_aux_H(B, D);
    c.solver.compute_flux();
    c.solver.compute_divs_e_b();
    c.solver.compute_DdotB_J_B(true);
    auto& counts = data<multi_array_data<uint32_t, 2>>("ptc_number");
    uint32_t local = c.pt.number();
    MPI_Allgather(&local, 1, MPI_UINT32_T, counts.host_ptr(), 1, MPI_UINT32_T,
                  MPI_COMM_WORLD);
  }
  if (tracked) tracker.update(dt, 0);
  if (scheduled || permanent || stop) {
    const auto file_ext = extent_t<2>(g.high - g.low + 4, g.nt + 4);
    const int shift = g.low - g.start;
    auto occupied = c.pt.number();
    Exec::launch(
        [=] LAMBDA(auto p) {
          Exec::loop(size_t(0), occupied, [&] LAMBDA(size_t k) {
            if (p.cell[k] == empty_cell) return;
            auto pos = get_pos(Conf::idx(p.cell[k], ext), ext);
            pos[0] -= shift;
            p.cell[k] = Conf::idx(pos, file_ext).linear;
          });
        },
        c.pt);
  }
  Exec::sync_stream();
  io.update(dt, step);
  if (stop && !scheduled && !io.force_snapshot(step, sim_env().get_time()))
    throw std::runtime_error("SIGUSR1 checkpoint failed");
  Exec::sync_stream();
  std::swap(active, scratch);
}
