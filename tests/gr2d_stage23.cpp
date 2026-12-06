// Single radial temporal interface on a common KS Yee mesh. Each MPI rank owns
// a disjoint bulk slab and a bounded predictor halo. No coarse task is called
// from an ordinary fine tick. MPI is confined to active neighbors.
#include "gr2d_tile_fixture.hpp"
#include "core/mpi_staging_buffer.hpp"
#include <algorithm>
#include <limits>
#include <mpi.h>
#ifdef KS_STAGE23_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#endif

using namespace ks_tile;
namespace {
constexpr int pad = 14, collar = 3;
struct Range {
  explicit Range(const char* name) {
#ifdef KS_STAGE23_ROCTX
    roctxRangePushA(name);
#endif
  }
  ~Range() {
#ifdef KS_STAGE23_ROCTX
    roctxRangePop();
#endif
  }
};
struct Stats {
  double bulk = 0, seam = 0, wait = 0, wall = 0;
  long kicks = 0, visits = 0, sorts = 0, messages = 0, bytes = 0,
       ordinary_messages = 0, ordinary_visits = 0;
  long phase_in = 0, phase_out = 0;
};
struct Layout {
  int rank, ranks, nr, nt, split, ratio, low, high, start, stop, left, right,
      pleft, pright, sm;
  double lower, dx, h;
  bool active(int side, bool ordinary) const {
    if (side == 0 && rank == 0 || side == 1 && rank + 1 == ranks) return false;
    return !(ordinary && neighbor_ratio(side) != ratio);
  }
  int neighbor_ratio(int side) const {
    return (side == 0 ? low : high) == split && mixed ? 3 - ratio : ratio;
  }
  bool mixed;
};

Layout
partition(std::string layout, std::string problem, int nr, int nt, int sm,
          int rank, int ranks) {
  if (layout != "uniform" && layout != "weighted" && layout != "split" &&
      layout != "split_fixed" && layout != "split_control")
    throw std::invalid_argument("unknown spatial/clock layout");
  if (nr < 2 * pad || nt < 16 || sm < 0 || collar + sm + 3 > pad)
    throw std::invalid_argument(
        "mesh or filter stencil exceeds supported predictor strip");
  bool tor = problem == "torus",
       mixed = layout == "split" || layout == "split_fixed";
  const bool align = mixed || layout == "split_control";
  if (nr % 2 || (mixed && ranks < 2))
    throw std::runtime_error("invalid time split");
  // Binary-exact global log increments for the production-shaped runs avoid
  // a different physical grid when a radial cut changes.
  double lower = tor ? 0. : std::log(8.), dx = (tor ? 4.5 : std::log(2.)) / nr;
  double h = tor ? .0012 : .0016;
  int split = nr / 2;
  std::vector<double> sum(nr + 1);
  auto t = torus();
  for (int i = 0; i < nr; ++i) {
    int slots = 0;
    if (tor && layout != "uniform")
      for (int j = 0; j < nt; ++j)
        for (double f : {.25, .75}) {
          double r = std::exp(lower + (i + f) * dx),
                 th = M_PI * (j + 1 - f) / nt;
          if (r >= t.r_in && BL(r, th, t.lz).emin < t.emax) slots += 8;
        }
    // One marker costs 0.248 cell updates in the eight-GCD uniform-h
    // calibration. Both weighted arms use the same rounded coefficient.
    double w = nt + .25 * slots;
    if ((layout == "split" || layout == "split_control") && i >= split) w *= .5;
    sum[i + 1] = sum[i] + w;
  }
  std::vector<int> cuts(ranks + 1);
  int inner = ranks == 1
                  ? 1
                  : std::clamp(int(std::lround(ranks * sum[split] / sum[nr])),
                               1, ranks - 1);
  auto divide = [&](int a, int b, int ra, int rb) {
    if (b - a < (rb - ra) * (pad + 2))
      throw std::runtime_error("slabs too narrow for predictor halo");
    cuts[ra] = a;
    for (int k = ra + 1; k < rb; ++k) {
      double wanted = sum[a] + (sum[b] - sum[a]) * double(k - ra) / (rb - ra);
      int x = std::lower_bound(sum.begin() + a, sum.begin() + b, wanted) -
              sum.begin();
      cuts[k] = std::clamp(x, cuts[k - 1] + pad + 2, b - (rb - k) * (pad + 2));
    }
    cuts[rb] = b;
  };
  if (ranks == 1 || !align)
    divide(0, nr, 0, ranks);
  else {
    divide(0, split, 0, inner);
    divide(split, nr, inner, ranks);
  }
  int lo = cuts[rank], hi = cuts[rank + 1], base = lo - (rank ? pad : 0),
      end = hi + (rank + 1 < ranks ? pad : 0);
  int l = 2 + lo - base, r = 2 + hi - base;
  return {rank,
          ranks,
          nr,
          nt,
          split,
          mixed && lo >= split ? 2 : 1,
          lo,
          hi,
          base,
          end,
          l,
          r,
          l + (align && lo == split ? collar : 0),
          r + (align && hi == split ? collar : 0),
          sm,
          lower,
          dx,
          h,
          mixed};
}

// Share the owned quadrature measures once. Local fp32 log-coordinate
// origins can round the same vertex differently. Coulombs and magnetic
// flux must use exactly one area/dual volume on either side of a handoff.
void
share_measures(grid_ks_t<Conf>& grid, const Layout& g) {
  auto ext = grid.extent();
  const int rows = grid.dims[1], size = 6 * pad * rows;
  std::vector<T> send(size), recv(size);
  for (int dir = 0; dir < 2; ++dir) {
    int dst = g.rank + (dir ? 1 : -1), src = g.rank + (dir ? -1 : 1);
    if (dst < 0 || dst >= g.ranks) dst = MPI_PROC_NULL;
    if (src < 0 || src >= g.ranks) src = MPI_PROC_NULL;
    for (int n = 0; n < pad * rows; ++n) {
      auto idx = Conf::idx(
          index_t<2>((dir ? g.right - pad : g.left) + n % pad, n / pad), ext);
      for (int c = 0; c < 3; ++c) {
        send[6 * n + c] = grid.m_Ad[c][idx];
        send[6 * n + 3 + c] = grid.m_Ab[c][idx];
      }
    }
    MPI_Sendrecv(send.data(), size * sizeof(T), MPI_BYTE, dst, 30 + dir,
                 recv.data(), size * sizeof(T), MPI_BYTE, src, 30 + dir,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (src != MPI_PROC_NULL)
      for (int n = 0; n < pad * rows; ++n) {
        auto idx = Conf::idx(
            index_t<2>((dir ? g.left - pad : g.right) + n % pad, n / pad), ext);
        for (int c = 0; c < 3; ++c) {
          grid.m_Ad[c][idx] = recv[6 * n + c];
          grid.m_Ab[c][idx] = recv[6 * n + 3 + c];
        }
      }
  }
  for (int c = 0; c < 3; ++c) {
    grid.m_Ad[c].copy_to_device();
    grid.m_Ab[c].copy_to_device();
  }
}

// Reusable pinned packets. Only copy occupied prefixes, including for migrants.
template <class V>
struct Port {
  buffer<V> tx{Exec::tmp_mem_type()}, rx{Exec::tmp_mem_type()};
  mpi_staging_buffer<V> host_tx, host_rx;
  void reserve(size_t n) {
    if (n > tx.size()) {
      tx.resize(n);
      rx.resize(n);
      host_tx.reserve(n);
      host_rx.reserve(n);
    }
  }
};
template <class V>
void
exchange(const Layout& g, Port<V> (&p)[2], const int (&out)[2],
         const int (&in)[2], bool ordinary, int tag, Stats& stats) {
  MPI_Request req[4];
  int n = 0;
  for (int s = 0; s < 2; ++s)
    if (g.active(s, ordinary) && in[s])
      MPI_Irecv(p[s].host_rx.data(), in[s] * sizeof(V), MPI_BYTE,
                g.rank + 2 * s - 1, tag + 1 - s, MPI_COMM_WORLD, req + n++);
  for (int s = 0; s < 2; ++s)
    if (g.active(s, ordinary) && out[s]) {
      p[s].tx.copy_prefix_to_host(p[s].host_tx.data(), out[s]);
      MPI_Isend(p[s].host_tx.data(), out[s] * sizeof(V), MPI_BYTE,
                g.rank + 2 * s - 1, tag + s, MPI_COMM_WORLD, req + n++);
      ++stats.messages;
      stats.bytes += out[s] * sizeof(V);
      if (ordinary) ++stats.ordinary_messages;
    }
  auto before = MPI_Wtime();
  MPI_Waitall(n, req, MPI_STATUSES_IGNORE);
  stats.wait += MPI_Wtime() - before;
  for (int s = 0; s < 2; ++s)
    if (g.active(s, ordinary) && in[s])
      p[s].rx.copy_prefix_from_host(p[s].host_rx.data(), in[s]);
}
struct Migrant {
  single_ptc_t pt;
  int global_i, j;
};

class Coupling {
 public:
  Layout g;
  Stats stats;
  vector_field<Conf>& D = data<vector_field<Conf>>("Edelta");
  vector_field<Conf>& B = data<vector_field<Conf>>("Bdelta");
  vector_field<Conf>& J = data<vector_field<Conf>>("J");
  scalar_field<Conf>& rho = data<scalar_field<Conf>>("Rho_total");
  particle_data_t& pt = data<particle_data_t>("particles");
  const grid_ks_t<Conf>& grid;
  Mover& mover;
  Solver& solver;
  buffer<double> integral;
  // Overflow contributions from locally owned trajectories, after the same
  // linear KS area-weighted filter used for the fields on the owned mesh.
  buffer<T> charges, edges;
  Port<T> flux[2], fields[2];
  Port<int> counts[2];
  Port<Migrant> migrations[2];
  int ny, width, period;
  explicit Coupling(Layout geometry, const grid_ks_t<Conf>& mesh, Mover& p,
                    Solver& f, int rho_period, int initial_packet_slots)
      : g(geometry),
        grid(mesh),
        mover(p),
        solver(f),
        integral(3 * mesh.extent().size(), Exec::tmp_mem_type()),
        charges(2 * 3 * (collar + g.sm + 3) * mesh.dims[1],
                Exec::tmp_mem_type()),
        edges(2 * 4 * mesh.dims[1], Exec::tmp_mem_type()),
        ny(mesh.dims[1]),
        width(collar + g.sm + 3),
        period(rho_period) {
    integral.assign(Exec::exec_tag{}, 0.);
    charges.assign(Exec::exec_tag{}, T(0));
    edges.assign(Exec::exec_tag{}, T(0));
    for (int s = 0; s < 2; ++s)
      if (g.active(s, false)) {
        flux[s].reserve(8 * width * ny);
        fields[s].reserve((6 * pad + 4) * ny);
        counts[s].reserve(1);
        migrations[s].reserve(initial_packet_slots);
      }
  }

  // On equal clocks the two predictor halos need the same filtered source
  // before either Picard evaluation. Otherwise their induced curls differ.
  void share_sources(bool ordinary) {
    const int w = 2 * width, rows = ny;
    auto ext = grid.extent();
    int size[2] = {};
    for (int s = 0; s < 2; ++s)
      if (g.active(s, true)) {
        size[s] = w * rows * 4;
        int first = (s ? g.right : g.left) - width;
        auto buf = flux[s].tx.data();
        Exec::launch(
            [=] LAMBDA(auto j, auto q) {
              Exec::loop(0, w * rows, [&] LAMBDA(int n) {
                auto idx = Conf::idx(index_t<2>(first + n % w, n / w), ext);
                for (int k = 0; k < 3; ++k) buf[4 * n + k] = j[k][idx];
                buf[4 * n + 3] = q[idx];
              });
            },
            J, rho);
      }
    if (!size[0] && !size[1]) return;
    exchange(g, flux, size, size, ordinary, 80, stats);
    for (int s = 0; s < 2; ++s)
      if (size[s]) {
        int first = (s ? g.right : g.left) - width;
        auto buf = flux[s].rx.data();
        Exec::launch(
            [=] LAMBDA(auto j, auto q) {
              Exec::loop(0, w * rows, [&] LAMBDA(int n) {
                auto idx = Conf::idx(index_t<2>(first + n % w, n / w), ext);
                for (int k = 0; k < 3; ++k) j[k][idx] += buf[4 * n + k];
                q[idx] += buf[4 * n + 3];
              });
            },
            J, rho);
      }
  }

  void field_halos(bool ordinary, bool evolved = true) {
    const auto ext = grid.extent();
    const int rows = ny;
    int sizes[2] = {};
    auto line = edges.data();
    for (int s = 0; s < 2; ++s)
      if (g.active(s, ordinary)) {
        int first = s ? g.right - pad : g.left;
        bool same = evolved && g.neighbor_ratio(s) == g.ratio;
        sizes[s] = (6 * pad + (same ? 4 : 0)) * rows;
        auto buf = fields[s].tx.data();
        Exec::launch(
            [=] LAMBDA(auto d, auto b) {
              Exec::loop(0, pad * rows, [&] LAMBDA(int n) {
                auto idx = Conf::idx(index_t<2>(first + n % pad, n / pad), ext);
                for (int c = 0; c < 3; ++c) {
                  buf[6 * n + c] = d[c][idx];
                  buf[6 * n + 3 + c] = b[c][idx];
                }
                if (same && n % pad == 0)
                  for (int c = 0; c < 4; ++c)
                    buf[6 * rows * pad + 4 * (n / pad) + c] =
                        line[4 * (s * rows + n / pad) + c];
              });
            },
            D, B);
      }
    exchange(g, fields, sizes, sizes, ordinary, 100, stats);
    for (int s = 0; s < 2; ++s)
      if (sizes[s]) {
        int first = s ? g.right : g.left - pad;
        bool same = evolved && g.neighbor_ratio(s) == g.ratio;
        auto buf = fields[s].rx.data();
        Exec::launch(
            [=] LAMBDA(auto d, auto b, auto metric) {
              Exec::loop(0, pad * rows, [&] LAMBDA(int n) {
                int j = n / pad;
                auto idx = Conf::idx(index_t<2>(first + n % pad, j), ext);
                for (int c = 0; c < 3; ++c) {
                  d[c][idx] = buf[6 * n + c];
                  b[c][idx] = buf[6 * n + 3 + c];
                }
                if (!same || n % pad != (s ? 0 : pad - 1)) return;
                // Reflux the owned face and its replica with the same signed
                // difference, after the replica is filled by this thread.
                auto l = s ? idx.dec_x() : idx, r = s ? idx : idx.inc_x();
                T de[4];
                for (int c = 0; c < 4; ++c) {
                  T& own = line[4 * (s * rows + j) + c];
                  T remote = buf[6 * rows * pad + 4 * j + c];
                  de[c] = s ? remote - own : own - remote;
                  own = 0;
                }
                if (j < 2 || j >= rows - 2) return;
                if (j > 2) b[1][l] += de[1] / metric.Ab[1][l];
                b[2][l] -= de[0] / metric.Ab[2][l];
                d[1][r] -= de[3] / metric.Ad[1][r];
                if (j > 2) d[2][r] += de[2] / metric.Ad[2][r];
              });
            },
            D, B, grid.get_grid_ptrs());
      }
    solver.assemble_total_fields();
  }

  void record_edges(T coefficient) {
    T* e = edges.data();
    int rows = ny;
    const int lo = g.left, hi = g.right;
    auto ext = grid.extent();
    // E_theta,E_phi at the primal cut and H_theta,H_phi one index left.
    // Both predictor quadrature samples enter with their accepted dt weights.
    bool left = g.rank > 0, right = g.rank + 1 < g.ranks;
    Exec::launch(
        [=] LAMBDA(auto a, auto b) {
          Exec::loop(0, 2 * rows, [&] LAMBDA(int n) {
            int side = n / rows;
            if ((side && !right) || (!side && !left)) return;
            auto idx = Conf::idx(index_t<2>(side ? hi : lo, n % rows), ext);
            e[4 * n] += coefficient * a[1][idx];
            e[4 * n + 1] += coefficient * a[2][idx];
            e[4 * n + 2] += coefficient * b[1][idx.dec_x()];
            e[4 * n + 3] += coefficient * b[2][idx.dec_x()];
          });
        },
        data<vector_field<Conf>>("auxE"), data<vector_field<Conf>>("auxH"));
  }

  void advance(T dt, int step, bool ordinary) {
    double start = MPI_Wtime();
    Range mark(g.ratio == 2 ? "coarse_bulk" : "fine_bulk");
    ++stats.kicks;
    stats.visits += pt.number();
    if (ordinary) stats.ordinary_visits += pt.number();
    mover.advance<Scheme::staggered>(dt, step + 1, (step + 1) % period == 0);
    Exec::sync_stream();
    double source_start = MPI_Wtime(), before_wait = stats.wait;
    share_sources(ordinary);
    Exec::sync_stream();
    double source_seconds = MPI_Wtime() - source_start;
    stats.seam += source_seconds - (stats.wait - before_wait);
    auto all = integral.data();
    auto reg = charges.data();
    auto ext = grid.extent();
    int rows = ny, w = width;
    const int lo = g.left, hi = g.right;
    bool left = g.active(0, false) && g.neighbor_ratio(0) != g.ratio;
    bool right = g.active(1, false) && g.neighbor_ratio(1) != g.ratio;
    Exec::launch(
        [=] LAMBDA(auto j) {
          Exec::loop(size_t(0), ext.size(), [&] LAMBDA(auto n) {
            auto idx = Conf::idx(n, ext);
            auto pos = get_pos(idx, ext);
            for (int c = 0; c < 3; ++c) {
              T v = dt * j[c][idx];
              all[3 * n + c] += v;
              int i = pos[0], k;
              if (left && (k = i - (lo - w)) >= 0 && k < w)
                reg[3 * (pos[1] * w + k) + c] += v;
              if (right && (k = i - hi) >= 0 && k < w)
                reg[3 * ((rows + pos[1]) * w + k) + c] += v;
            }
          });
        },
        J);
    solver.iterate_predictor(dt, [&](T wt) { record_edges(wt); });
    solver.assemble_total_fields();
    if ((step + 1) % 20 == 0) {
      mover.sort_particles();
      ++stats.sorts;
    }
    Exec::sync_stream();
    stats.bulk += MPI_Wtime() - start - source_seconds;
  }

  void reflux(bool ordinary) {
    int w = width, rows = ny;
    int size[2] = {};
    for (int s = 0; s < 2; ++s)
      if (g.active(s, ordinary) && g.neighbor_ratio(s) != g.ratio)
        size[s] = rows * (4 * w + 4);
    if (!size[0] && !size[1]) return;
    auto ext = grid.extent();
    auto reg = charges.data();
    auto line = edges.data();
    auto integ = integral.data();
    for (int s = 0; s < 2; ++s)
      if (size[s]) {
        auto buf = flux[s].tx.data();
        int first = s ? g.right : g.left - w;
        Exec::launch(
            [=] LAMBDA(auto q) {
              Exec::loop(0, rows * w, [&] LAMBDA(int n) {
                auto idx = Conf::idx(index_t<2>(first + n % w, n / w), ext);
                for (int c = 0; c < 3; ++c)
                  buf[4 * n + c] = reg[3 * (s * rows * w + n) + c];
                buf[4 * n + 3] = q[idx];
                if (n % w == 0)
                  for (int c = 0; c < 4; ++c)
                    buf[4 * rows * w + 4 * (n / w) + c] =
                        line[4 * (s * rows + n / w) + c];
              });
            },
            rho);
      }
    exchange(g, flux, size, size, ordinary, 200, stats);
    for (int s = 0; s < 2; ++s)
      if (size[s]) {
        int first = s ? g.right - w : g.left;
        auto buf = flux[s].rx.data();
        Exec::launch(
            [=] LAMBDA(auto d, auto b, auto q, auto metric) {
              Exec::loop(0, rows * w, [&] LAMBDA(int n) {
                int j = n / w, k = n % w;
                auto idx = Conf::idx(index_t<2>(first + k, j), ext);
                for (int c = 0; c < 3; ++c) {
                  T missing = buf[4 * n + c];
                  d[c][idx] -= missing;
                  integ[3 * idx.linear + c] += missing;
                  reg[3 * (s * rows * w + n) + c] = 0;
                }
                q[idx] += buf[4 * n + 3];
                if (k != (s ? w - 1 : 0)) return;
                T delta[4];
                for (int c = 0; c < 4; ++c) {
                  auto& local = line[4 * (s * rows + j) + c];
                  delta[c] = buf[4 * rows * w + 4 * j + c] - local;
                  local = 0;
                }
                if (j < 2 || j >= rows - 2) return;
                if (s) {
                  // Replace the left cell's provisional right E edge by the
                  // integral used in the right owner's radial Faraday update.
                  if (j > 2) b[1][idx] += delta[1] / metric.Ab[1][idx];
                  b[2][idx] -= delta[0] / metric.Ab[2][idx];
                } else {
                  d[1][idx] += delta[3] / metric.Ad[1][idx];
                  if (j > 2) d[2][idx] -= delta[2] / metric.Ad[2][idx];
                }
              });
            },
            D, B, rho, grid.get_grid_ptrs());
      }
  }

  void pack_migrants(bool left, bool right) {
    int *c0 = counts[0].tx.data(), *c1 = counts[1].tx.data();
    Migrant *m0 = migrations[0].tx.data(), *m1 = migrations[1].tx.data();
    int cap0 = migrations[0].tx.size(), cap1 = migrations[1].tx.size();
    auto ext = grid.extent();
    const int a = g.pleft, b = g.pright, base = g.start;
    auto occupied = pt.number();
    Exec::launch(
        [=] LAMBDA(auto p) {
          Exec::loop(size_t(0), occupied, [&] LAMBDA(auto n) {
            if (p.cell[n] == empty_cell) return;
            auto pos = get_pos(Conf::idx(p.cell[n], ext), ext);
            int side =
                (left && pos[0] < a) ? 0 : ((right && pos[0] >= b) ? 1 : -1);
            if (side < 0) return;
            int k = atomic_add(side ? c1 : c0, 1);
            if (k >= (side ? cap1 : cap0)) return;
            auto& m = (side ? m1 : m0)[k];
            assign_ptc(m.pt, p, n);
            m.global_i = base + pos[0] - 2;
            m.j = pos[1];
            p.cell[n] = empty_cell;
          });
        },
        pt);
  }

  void migrate(bool ordinary) {
    const bool left = g.active(0, ordinary), right = g.active(1, ordinary);
    for (int s = 0; s < 2; ++s)
      if (g.active(s, ordinary)) counts[s].tx.assign(Exec::exec_tag{}, 0);
    pack_migrants(left, right);
    auto ext = grid.extent();
    const int base = g.start;
    bool retry[2] = {};
    int one[2] = {1, 1}, out[2] = {}, in[2] = {};
    exchange(g, counts, one, one, ordinary, 300, stats);
    for (int s = 0; s < 2; ++s)
      if (g.active(s, ordinary)) {
        out[s] = *counts[s].host_tx.data();
        in[s] = *counts[s].host_rx.data();
        int capacity = migrations[s].tx.size();
        if (out[s] > capacity) {
          // The first pass left every excess slot live. Preserve its packed
          // prefix and collect just those remaining particles on the retry.
          size_t grown = std::max(size_t(out[s]), 2 * size_t(capacity));
          migrations[s].host_tx.reserve(grown);
          auto prefix = migrations[s].host_tx.data();
          if (capacity) migrations[s].tx.copy_prefix_to_host(prefix, capacity);
          migrations[s].tx.resize(grown);
          if (capacity)
            migrations[s].tx.copy_prefix_from_host(prefix, capacity);
          counts[s].tx.assign(Exec::exec_tag{}, capacity);
          retry[s] = true;
        }
        if (size_t(in[s]) > migrations[s].rx.size()) {
          migrations[s].rx.resize(in[s]);
          migrations[s].host_rx.reserve(in[s]);
        }
      }
    if (retry[0] || retry[1]) pack_migrants(retry[0], retry[1]);
    exchange(g, migrations, out, in, ordinary, 400, stats);
    if (pt.number() + in[0] + in[1] > pt.size()) mover.sort_particles();
    if (pt.number() + in[0] + in[1] > pt.size())
      throw std::runtime_error("particle capacity exceeded");
    for (int s = 0; s < 2; ++s)
      if (in[s]) {
        auto first = pt.number();
        const int n_recv = in[s];
        auto packet = migrations[s].rx.data();
        Exec::launch(
            [=] LAMBDA(auto p) {
              Exec::loop(0, n_recv, [&] LAMBDA(int k) {
                auto m = packet[k];
                m.pt.cell =
                    Conf::idx(index_t<2>(m.global_i - base + 2, m.j), ext)
                        .linear;
                assign_ptc(p, first + k, m.pt);
              });
            },
            pt);
        pt.set_num(first + n_recv);
        if (g.neighbor_ratio(s) != g.ratio) {
          mover.kick_only(T(.5 * g.h * g.neighbor_ratio(s)), first,
                          first + n_recv);
          mover.kick_only(T(-.5 * g.h * g.ratio), first, first + n_recv);
          if (s)
            stats.phase_in += n_recv;
          else
            stats.phase_out += n_recv;
        }
      }
  }

  void sync(bool ordinary) {
    if (!g.active(0, ordinary) && !g.active(1, ordinary)) return;
    Range mark("active_neighbor_sync");
    auto t = MPI_Wtime(), old = stats.wait;
    reflux(ordinary);
    field_halos(ordinary);
    migrate(ordinary);
    Exec::sync_stream();
    stats.seam += MPI_Wtime() - t - (stats.wait - old);
  }
};

void
start_crossing(Coupling& c) {
  auto& g = c.g;
  auto ext = c.grid.extent();
  for (int lane = 0; lane < 2; ++lane)
    for (int side : {-1, 1}) {
      int i = g.split + lane * collar + (side < 0 ? -1 : 0) - g.start + 2;
      if (i < g.pleft || i >= g.pright) continue;
      int j = g.nt / 2 + lane * 6 + side;
      auto idx = Conf::idx(index_t<2>(i, j), ext);
      for (int sign : {-1, 1})
        ptc_append(exec_tags::dynamic{}, c.pt, {side < 0 ? .995 : .005, .4, 0},
                   {3. * sign, .2, 1.}, idx.linear, 1.,
                   gen_ptc_type_flag(sign < 0 ? PtcType::electron
                                              : PtcType::positron));
    }
}

void
constraints(Coupling& c, double (&peak)[3]) {
  c.solver.compute_divs_e_b();
  auto& dd = data<scalar_field<Conf>>("divE");
  auto& db = data<scalar_field<Conf>>("divB");
  for (auto f : {&dd, &db, &c.rho}) f->copy_to_host();
  for (int j = 2; j <= c.g.nt + 2; ++j)
    for (int i = c.g.left; i < c.g.right; ++i) {
      if (std::abs(i + c.g.start - 2 - c.g.split) > 12) continue;
      auto idx = Conf::idx(index_t<2>(i, j), c.grid.extent());
      double q = c.rho[0][idx], v = dd[0][idx] - q, b = db[0][idx];
      if (!std::isfinite(q + v + b))
        throw std::runtime_error("nonfinite seam diagnostic");
      peak[0] = std::max(peak[0], std::abs(q));
      peak[1] = std::max(peak[1], std::abs(v));
      peak[2] = std::max(peak[2], std::abs(b));
    }
}

void
write_disk(Coupling& c, const std::string& prefix) {
  auto& g = c.g;
  auto ext = c.grid.extent();
  std::vector<T> plane((g.high - g.low) * g.nt);
  auto integrated = host_values(c.integral, 3 * ext.size());
  std::ofstream f(prefix + ".bin", std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  c.D.copy_to_host();
  c.B.copy_to_host();
  for (int k = 0; k < 9; ++k) {
    for (int j = 0; j < g.nt; ++j)
      for (int i = g.left; i < g.right; ++i) {
        auto idx = Conf::idx(index_t<2>(i, j + 2), ext);
        plane[j * (g.high - g.low) + i - g.left] =
            k < 3 ? c.D[k][idx]
                  : (k < 6 ? c.B[k - 3][idx]
                           : T(integrated[3 * idx.linear + k - 6]));
      }
    f.write(reinterpret_cast<char*>(plane.data()), plane.size() * sizeof(T));
  }
}

void
run(const std::string& layout, const std::string& problem, int nr, int nt,
    int steps, int sm, const std::string& prefix) {
  if (steps < 1)
    throw std::invalid_argument("positive macrostep count required");
  auto& env = sim_env(nullptr, nullptr, true);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const auto g = partition(layout, problem, nr, nt, sm, rank, ranks);
  const bool tor = problem == "torus", cross = problem == "crossing",
             out = problem == "wave-out";
  if (!tor && !cross && !out && problem != "wave-in")
    throw std::invalid_argument("unknown problem");
  int period = tor ? 20 / g.ratio : 1;
  configure(g.h * g.ratio, g.stop - g.start, nt, false);
  auto& params = env.params();
  params.add("lower", std::vector<double>{g.lower + g.start * g.dx, 0.});
  params.add("size", std::vector<double>{g.dx * (g.stop - g.start), M_PI});
  params.add("rho_interval", int64_t(period));
  params.add("current_smoothing", int64_t(sm));
  params.add("max_ptc_num",
             int64_t(tor ? (g.stop - g.start + 20) * nt * 16 : 1024));
  grid_ks_t<Conf> grid;
  grid.offset[0] = g.start;
  share_measures(grid, g);
  params.add("lower", std::vector<double>{g.lower, 0.});
  auto mover = env.register_system<Mover>(grid);
  auto solver = env.register_system<Solver>(grid);
  env.init();
  // Start the crossing regression with empty packets to exercise the growth
  // path.
  Coupling c(g, grid, *mover, *solver, period, cross ? 0 : 16 * nt);
  if (tor) {
    if (!init_sane_torus_field(c.B, grid, torus(), .0587437841858445))
      throw std::runtime_error("missing SANE field");
    initialize_particles(grid, torus(), false, g.pleft, g.pright, true);
    c.D.set_values(2, [](auto x, auto th, auto) {
      return .007 *
             std::exp(-square((std::exp(x) - 12.) / 1.4) -
                      square((th - M_PI / 2) / .25)) /
             std::exp(x);
    });
  } else if (cross)
    start_crossing(c);
  else {
    auto pulse = [out](double x) {
      double r = std::exp(x);
      return std::exp(-.5 * square((r - (out ? 10.4 : 12.3)) / .16)) / r;
    };
    c.D.set_values(2, [&](auto x, auto, auto) { return pulse(x); });
    c.B.set_values(1, [&](auto x, auto th, auto) {
      return (out ? -1. : 1.) * pulse(x) * std::sin(th);
    });
  }
  c.field_halos(false, false);
  mover->kick_only(T(-.5 * g.h * g.ratio));
  Exec::sync_stream();
  c.stats = Stats{};
  size_t n0 = c.pt.number();
  std::string file = prefix + "." + std::to_string(rank);
  std::ofstream probe;
  if (!tor && !cross) {
    probe.open(file + ".wave");
    probe.exceptions(std::ios::badbit | std::ios::failbit);
  }
  double peak[3] = {};
  MPI_Barrier(MPI_COMM_WORLD);
  auto t = MPI_Wtime();
  for (int k = 0; k < steps; ++k) {
    c.advance(T(g.h * g.ratio), g.ratio == 2 ? k : 2 * k, false);
    {
      Range tick("ordinary_inner_tick");
      if (g.ratio == 1) {
        c.sync(true);
        c.advance(T(g.h), 2 * k + 1, true);
      }
    }
    c.sync(false);
    if (cross) constraints(c, peak);
    if (!tor && !cross && k % 2 == 1) {
      for (double r : {10.7, 11.9}) {
        int gi = std::lround((std::log(r) - g.lower) / g.dx);
        if (gi < g.low || gi >= g.high) continue;
        auto idx =
            Conf::idx(index_t<2>(gi - g.start + 2, 2 + nt / 2), grid.extent());
        c.D[2].copy_to_host(idx.linear, 1);
        probe << std::setprecision(10) << 2 * (k + 1) * g.h << " " << r << " "
              << c.D[2][idx] << "\n";
      }
    }
  }
  Exec::sync_stream();
  c.stats.wall = MPI_Wtime() - t;
  auto cells = host_values(c.pt.cell, c.pt.number());
  int live = 0, travel[4] = {};
  for (auto cell : cells)
    if (cell != empty_cell) {
      ++live;
      if (!cross) continue;
      auto pos = get_pos(Conf::idx(cell, grid.extent()), grid.extent());
      int i = pos[0] + g.start - 2;
      for (int lane = 0; lane < 2; ++lane) {
        int j = nt / 2 + lane * 6, face = g.split + lane * collar;
        if (pos[1] == j - 1 && i >= face) ++travel[2 * lane];
        if (pos[1] == j + 1 && i < face) ++travel[2 * lane + 1];
      }
    }
  if (cross) {
    MPI_Allreduce(MPI_IN_PLACE, peak, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, travel, 4, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int total = live;
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    long converted[2] = {c.stats.phase_in, c.stats.phase_out};
    MPI_Allreduce(MPI_IN_PLACE, converted, 2, MPI_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    if (g.mixed && (converted[0] < 1 || converted[1] < 1))
      throw std::runtime_error("missing directional stagger conversion");
    if (!rank)
      std::cout << "CROSS " << std::setprecision(12) << peak[0] << " "
                << peak[1] << " " << peak[2] << " " << total << " " << travel[0]
                << " " << travel[1] << " " << travel[2] << " " << travel[3]
                << std::endl;
    if (total != 8 || *std::min_element(travel, travel + 4) != 1 ||
        !(peak[0] > 0) || peak[1] / peak[0] > 3e-6 || peak[2] / peak[0] > 2e-8)
      throw std::runtime_error("seam constraint/crossing regression");
  }
  if (g.ratio == 2 && (c.stats.kicks != steps || c.stats.ordinary_visits ||
                       c.stats.ordinary_messages))
    throw std::runtime_error("coarse tick schedule regression");
  if (tor) write_disk(c, file);
  auto& s = c.stats;
  std::ofstream meta(file + ".meta");
  meta.exceptions(std::ios::badbit | std::ios::failbit);
  meta << std::setprecision(12) << rank << " " << g.ratio << " " << g.low << " "
       << g.high << " " << n0 << " " << live << " " << s.wall << " " << s.bulk
       << " " << s.seam << " " << s.wait << " " << s.kicks << " " << s.visits
       << " " << s.sorts << " " << s.messages << " " << s.bytes << " "
       << s.ordinary_visits << " " << s.ordinary_messages << " " << s.phase_in
       << " " << s.phase_out << "\n";
}
}  // namespace
int
main(int argc, char** argv) {
  try {
    if (argc != 8)
      throw std::invalid_argument(
          "layout problem Nr Ntheta macrosteps smoothing output_prefix");
    run(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
        std::stoi(argv[5]), std::stoi(argv[6]), argv[7]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    int mpi = 0;
    MPI_Initialized(&mpi);
    if (mpi) MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}
