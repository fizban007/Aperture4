// Nested radial temporal interfaces on a common KS Yee mesh. Each MPI rank owns
// a disjoint bulk slab and a bounded predictor halo. No coarse task is called
// from an ordinary fine tick. MPI is confined to active neighbors.
#include "injector.h"
#include "ks_tile_integrators.hpp"
#include "systems/compute_moments_gr_ks.h"
#include "systems/data_exporter.h"
#include "systems/gather_tracked_ptc.h"
#include "core/mpi_staging_buffer.hpp"
#include "systems/radial_restart.hpp"
#include <algorithm>
#include <filesystem>
#include <fmt/ranges.h>
#include <limits>
#include <mpi.h>
#include <numeric>
#ifdef KS_STAGE23_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#endif

using namespace ks_tile;
namespace {
#include "ks_octave_layout.hpp"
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
  std::vector<std::pair<double, double>> intervals;
  bool trace = false;
  double bulk = 0, seam = 0, wait = 0, wall = 0;
  uint64_t kicks = 0, visits = 0, sorts = 0, messages = 0, bytes = 0,
           ordinary_messages = 0, ordinary_visits = 0;
  uint64_t phase_in = 0, phase_out = 0;
};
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
         const int (&in)[2], int tick, int tag, Stats& stats) {
  // MPI byte counts are signed int on Frontier. Ordered chunks with the
  // same tag preserve packet order even for a single large migration.
  std::array<MPI_Request, 4 * sizeof(V)> requests;
  int nrequests = 0;
  auto post = [&](V* ptr, int elems, int peer, int label, bool send) {
    const size_t size = size_t(elems) * sizeof(V);
    auto bytes = reinterpret_cast<unsigned char*>(ptr);
    for (size_t offset = 0; offset < size;) {
      int n = int(std::min<size_t>(size - offset, INT_MAX));
      if (send)
        MPI_Isend(bytes + offset, n, MPI_BYTE, peer, label, MPI_COMM_WORLD,
                  &requests[nrequests++]);
      else
        MPI_Irecv(bytes + offset, n, MPI_BYTE, peer, label, MPI_COMM_WORLD,
                  &requests[nrequests++]);
      offset += n;
      if (send) {
        ++stats.messages;
        stats.bytes += n;
        if (tick % g.macro) ++stats.ordinary_messages;
      }
    }
  };
  for (int s = 0; s < 2; ++s)
    if (g.active(s, tick) && in[s])
      post(p[s].host_rx.data(), in[s], g.rank + 2 * s - 1, tag + 1 - s, false);
  for (int s = 0; s < 2; ++s)
    if (g.active(s, tick) && out[s]) {
      p[s].tx.copy_prefix_to_host(p[s].host_tx.data(), out[s]);
      post(p[s].host_tx.data(), out[s], g.rank + 2 * s - 1, tag + s, true);
    }
  auto before = MPI_Wtime();
  MPI_Waitall(nrequests, requests.data(), MPI_STATUSES_IGNORE);
  stats.wait += MPI_Wtime() - before;
  for (int s = 0; s < 2; ++s)
    if (g.active(s, tick) && in[s])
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
  bool production = false;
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
  void share_sources(int tick) {
    const int w = 2 * width, rows = ny;
    auto ext = grid.extent();
    int size[2] = {};
    for (int s = 0; s < 2; ++s)
      if (g.neighbor_ratio(s) == g.ratio) {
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
    exchange(g, flux, size, size, tick, 80, stats);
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

  // Each species was deposited and filtered on its particle owner's padded
  // grid. Both sides need the same density at a vertex in the crossing collar.
  void share_species(int tick) {
    const int w = 2 * width, rows = ny;
    auto ext = grid.extent();
    auto& e = data<scalar_field<Conf>>("Rho_e");
    auto& p = data<scalar_field<Conf>>("Rho_p");
    auto& i = data<scalar_field<Conf>>("Rho_i");
    int sizes[2]{};
    for (bool add : {false, true}) {
      for (int s = 0; s < 2; ++s) {
        if (!g.active(s, tick) ||
            (tick % g.macro &&
             tick % (period * std::max(g.ratio, g.neighbor_ratio(s)))))
          continue;
        sizes[s] = 3 * w * rows;
        const int first = (s ? g.right : g.left) - width;
        auto buf = (add ? flux[s].rx : flux[s].tx).data();
        Exec::launch(
            [=] LAMBDA(auto e, auto p, auto ion) {
              Exec::loop(0, w * rows, [&] LAMBDA(int n) {
                auto idx = Conf::idx(index_t<2>(first + n % w, n / w), ext);
                if (add) {
                  e[idx] += buf[3 * n];
                  p[idx] += buf[3 * n + 1];
                  ion[idx] += buf[3 * n + 2];
                } else {
                  buf[3 * n] = e[idx];
                  buf[3 * n + 1] = p[idx];
                  buf[3 * n + 2] = ion[idx];
                }
              });
            },
            e[0], p[0], i[0]);
      }
      if (!add) exchange(g, flux, sizes, sizes, tick, 500, stats);
    }
  }

  void field_halos(int tick, bool evolved = true) {
    const auto ext = grid.extent();
    const int rows = ny;
    int sizes[2] = {};
    auto line = edges.data();
    for (int s = 0; s < 2; ++s)
      if (g.active(s, tick)) {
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
    exchange(g, fields, sizes, sizes, tick, 100, stats);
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

  void advance(T dt, int step, int tick) {
    double start = MPI_Wtime();
    Range mark(g.ratio > 1 ? "coarse_bulk" : "fine_bulk");
    ++stats.kicks;
    stats.visits += pt.number();
    if (tick % g.macro) stats.ordinary_visits += pt.number();
    const bool endpoint = production && tick % g.macro == 0;
    mover.advance<Scheme::staggered>(dt, endpoint ? 0 : step + 1,
                                     endpoint || (step + 1) % period == 0);
    Exec::sync_stream();
    double source_start = MPI_Wtime(), before_wait = stats.wait;
    share_sources(tick);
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
    if (production && g.rank + 1 == g.ranks) solver.apply_outer_sponge(g.ratio);
    solver.assemble_total_fields();
    if (g.sort_interval && (step + 1) % g.sort_interval == 0) {
      mover.sort_particles();
      ++stats.sorts;
    }
    Exec::sync_stream();
    const double end = MPI_Wtime();
    stats.bulk += end - start - source_seconds;
    if (stats.trace) {
      stats.intervals.emplace_back(start, source_start);
      stats.intervals.emplace_back(source_start + source_seconds, end);
    }
  }

  void reflux(int tick) {
    int w = width, rows = ny;
    int size[2] = {};
    for (int s = 0; s < 2; ++s)
      if (g.active(s, tick) && g.neighbor_ratio(s) != g.ratio)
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
    exchange(g, flux, size, size, tick, 200, stats);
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

  void pack_migrants(bool left, bool right, bool for_output) {
    int *c0 = counts[0].tx.data(), *c1 = counts[1].tx.data();
    Migrant *m0 = migrations[0].tx.data(), *m1 = migrations[1].tx.data();
    int cap0 = migrations[0].tx.size(), cap1 = migrations[1].tx.size();
    auto ext = grid.extent();
    const int a = for_output ? g.left : g.pleft,
              b = for_output ? g.right : g.pright, base = g.start;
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

  void migrate(int tick, bool for_output = false) {
    const bool left = g.active(0, tick), right = g.active(1, tick);
    for (int s = 0; s < 2; ++s)
      if (g.active(s, tick)) counts[s].tx.assign(Exec::exec_tag{}, 0);
    pack_migrants(left, right, for_output);
    auto ext = grid.extent();
    const int base = g.start;
    bool retry[2] = {};
    int one[2] = {1, 1}, out[2] = {}, in[2] = {};
    exchange(g, counts, one, one, tick, 300, stats);
    for (int s = 0; s < 2; ++s)
      if (g.active(s, tick)) {
        out[s] = *counts[s].host_tx.data();
        in[s] = *counts[s].host_rx.data();
        int capacity = migrations[s].tx.size();
        if (out[s] > capacity) {
          // The first pass left every excess slot live. Preserve its packed
          // prefix and collect just those remaining particles on the retry.
          size_t grown = std::min<size_t>(
              INT_MAX, std::max(size_t(out[s]), 2 * size_t(capacity)));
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
    if (retry[0] || retry[1]) pack_migrants(retry[0], retry[1], for_output);
    exchange(g, migrations, out, in, tick, 400, stats);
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
        if (!for_output && g.neighbor_ratio(s) != g.ratio) {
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

  void sync(int tick) {
    if (!g.active(0, tick) && !g.active(1, tick)) return;
    Range mark("active_neighbor_sync");
    auto t = MPI_Wtime(), old = stats.wait;
    reflux(tick);
    field_halos(tick);
    migrate(tick);
    Exec::sync_stream();
    stats.seam += MPI_Wtime() - t - (stats.wait - old);
  }
};

#include "ks_patch_diagnostics.hpp"
#include "ks_patch_output.hpp"

void
start_crossing(Coupling& c) {
  auto& g = c.g;
  auto ext = c.grid.extent();
  for (int face : g.faces)
    for (int lane = 0; lane < 2; ++lane)
      for (int side : {-1, 1}) {
        int i = face + lane * collar + (side < 0 ? -1 : 0) - g.start + 2;
        if (i < g.pleft || i >= g.pright) continue;
        int j = g.nt / 2 + lane * 6 + side;
        auto idx = Conf::idx(index_t<2>(i, j), ext);
        for (int sign : {-1, 1})
          ptc_append(exec_tags::dynamic{}, c.pt,
                     {side < 0 ? .995 : .005, .4, 0}, {3. * sign, .2, 1.},
                     idx.linear, 1.,
                     gen_ptc_type_flag(sign < 0 ? PtcType::electron
                                                : PtcType::positron));
      }
}

void
constraints(Coupling& c, int face, double* peak) {
  c.solver.compute_divs_e_b();
  auto& dd = data<scalar_field<Conf>>("divE");
  auto& db = data<scalar_field<Conf>>("divB");
  for (auto f : {&dd, &db, &c.rho}) f->copy_to_host();
  for (int j = 2; j <= c.g.nt + 2; ++j)
    for (int i = c.g.left; i < c.g.right; ++i) {
      if (std::abs(i + c.g.start - 2 - face) > 12) continue;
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

// Import a synchronous integer-momentum snapshot into local padded tiles.
double
import_snapshot(const std::string& path, Coupling& c, bool collar_owned) {
  const auto& g = c.g;
  detail::radial_layout dst{g.cuts, g.nr, g.nt, 2, 2, 1};
  H5File file(path, H5OpenMode::read_parallel);
  if (!file.is_valid()) throw std::runtime_error("Cannot open KS snapshot");
  auto old = detail::snapshot_radial_layout(file, dst, g.ranks);
  if (file.exists("ph_num")) {
    auto photons = file.read_vector<uint64_t>("ph_num");
    if (std::any_of(photons.begin(), photons.end(),
                    [](uint64_t n) { return n != 0; }))
      throw std::invalid_argument(
          "Patch torus evolution has no photon transport");
  }
  auto ext = c.grid.extent();
  auto read = [&](const std::string& name, auto& field) {
    if (file.shape(name) !=
        std::vector<hsize_t>{hsize_t(g.nt + 4), hsize_t(g.nr + 4)})
      throw std::runtime_error("Incompatible KS field or exterior guards: " +
                               name);
    file.read_subset(field, name, index_t<2>(g.start, 0), ext,
                     index_t<2>(0, 0));
    field.copy_to_device();
  };
  for (const auto key : {"Edelta", "Bdelta", "E0", "B0", "J"}) {
    auto& field = data<vector_field<Conf>>(key);
    for (int k = 0; k < 3; ++k)
      read(std::string(key) + std::to_string(k + 1), field[k]);
  }
  c.rho.init_dev(Exec::exec_tag{});
  for (auto key : {"Rho_e", "Rho_p", "Rho_i"}) {
    auto& species = data<scalar_field<Conf>>(key);
    read(key, species[0]);
    Exec::launch(
        [=] LAMBDA(auto total, auto part) {
          Exec::loop(size_t(0), ext.size(),
                     [&] LAMBDA(auto n) { total[n] += part[n]; });
        },
        c.rho[0], species[0]);
  }
  if (file.exists("Rho_total")) read("Rho_total", c.rho[0]);
  auto counts = file.read_vector<uint64_t>("ptc_num");
  auto offset =
      std::accumulate(counts.begin(), counts.begin() + g.rank, uint64_t(0));
  detail::read_radial_particles<Conf>(
      file, "particles", c.pt, counts[g.rank], offset, g.rank, old, dst,
      collar_owned ? g.faces : std::vector<int>{}, collar, pad);
  return file.read_scalar<double>("time");
}

void
run(const std::string& layout, const std::string& problem, int nr, int nt,
    int steps, int sm, const std::string& prefix,
    domain_comm<Conf, exec_policy_dynamic>* comm = nullptr) {
  if (steps < 1)
    throw std::invalid_argument("positive macrostep count required");
  auto& env = sim_env(nullptr, nullptr, true);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const bool production = comm != nullptr;
  const auto g = partition(layout, problem, nr, nt, sm, rank, ranks);
  const bool tor = problem == "torus", cross = problem == "crossing",
             out = problem == "wave-out";
  if (!tor && !cross && !out && problem != "wave-in")
    throw std::invalid_argument("unknown problem");
  if (g.h <= 0 || !std::isfinite(g.h) || int64_t(steps) * g.macro > INT_MAX)
    throw std::invalid_argument("invalid fine clock duration");
  int64_t requested = env.params().get_as<int64_t>("rho_interval", 20);
  if (requested <= 0 || requested > INT_MAX / g.macro)
    throw std::invalid_argument("Invalid rho_interval for patch clocks");
  const int rho_ticks = tor ? std::lcm(int(requested), g.macro) : g.macro;
  int period = production ? int(requested) : rho_ticks / g.ratio;
  std::unique_ptr<OutputCadence> cadence;
  const auto sponge = env.params().get_as<int64_t>("damping_length", 0);
  const auto seed = env.params().get_as<int64_t>("random_seed", 13579);
  const auto max_ptc = env.params().get_as<int64_t>("max_ptc_num", 0);
  if (production) {
    cadence = std::make_unique<OutputCadence>(g.macro);
    if (g.cuts.back() - g.cuts[g.ranks - 1] < sponge)
      throw std::invalid_argument(
          "Outer sponge exceeds the last owned radial slab");
  }
  configure(g.h, g.stop - g.start, nt, false);
  auto& params = env.params();
  params.add("lower", std::vector<double>{g.lower + g.start * g.dx, 0.});
  params.add("size", std::vector<double>{g.dx * (g.stop - g.start), M_PI});
  if (production) {
    params.add("fld_output_interval", int64_t(cadence->fld));
    params.add("ptc_output_interval", int64_t(cadence->tracked));
    params.add("random_seed", seed);
    params.add("damping_length", g.rank + 1 == g.ranks ? sponge : int64_t(0));
  }
  params.add("rho_interval", int64_t(period));
  params.add("current_smoothing", int64_t(sm));
  uint64_t capacity = tor ? g.initial_slots + g.initial_slots / 2 +
                                uint64_t(2 * pad) * nt + 4096
                          : 1024;
  int64_t reserve = params.get_as<int64_t>("ks_min_ptc_capacity", 0);
  if (reserve < 0)
    throw std::invalid_argument("Negative local particle reserve");
  capacity = std::max(capacity, uint64_t(reserve));
  if (production && max_ptc > 0) {
    if (uint64_t(max_ptc) < std::max(g.initial_slots, uint64_t(reserve)))
      throw std::invalid_argument(
          "max_ptc_num cannot hold the planned patch population or reserve");
    capacity = uint64_t(max_ptc);
  }
  if (capacity > INT_MAX ||
      uint64_t(g.stop - g.start + 4) * (nt + 4ull) >= INT_MAX)
    throw std::invalid_argument(
        "Patch exceeds the local index range; increase the rank count");
  params.add("max_ptc_num", int64_t(capacity));
  // This grid spans just one padded patch. Global ownership was consumed by
  // partition().
  if (params.has("radial_cuts"))
    params.add("radial_cuts", std::vector<int64_t>{});
  // The remaining slabs have radial predictor halos on their left.
  // Only rank zero owns the physical excision surface and its normal current.
  params.add("ks_inner_excision",
             g.rank == 0 && params.get_as<bool>("ks_inner_excision", false));
  grid_ks_t<Conf> grid;
  params.add("dt", g.h * g.ratio);
  grid.offset[0] = g.start;
  share_measures(grid, g);
  params.add("lower", std::vector<double>{g.lower, 0.});
  auto mover = env.register_system<Mover>(grid);
  auto solver = env.register_system<Solver>(grid);
  nonown_ptr<Moments> moments;
  nonown_ptr<Tracker> tracker;
  nonown_ptr<bh_injector<Conf>> floor;
  std::unique_ptr<Exporter> io;
  if (production) {
    moments = env.register_system<Moments>(grid);
    tracker = env.register_system<Tracker>(grid);
    if (params.get_as<bool>("use_bh_injector", false)) {
      floor = env.register_system<bh_injector<Conf>>(grid);
      floor->set_radial_ownership(g.left, g.right);
      if (g.neighbor_ratio(1) > g.ratio)
        floor->set_coarse_source_collar(g.right - (collar + sm + 3),
                                        g.neighbor_ratio(1) / g.ratio);
      data<scalar_field<Conf>>("pair_injected").include_in_snapshot(true);
    }
    data<scalar_field<Conf>>("Rho_total").include_in_snapshot(true);
    io = std::make_unique<Exporter>(grid, comm);
    io->set_radial_output_slab(g.cuts, g.rank, g.macro);
  }
  env.init();
  if (production) {
    io->init();
    data<multi_array_data<uint32_t, 2>>("ptc_number")
        .resize(extent_t<2>(ranks, 1));
  }
  // Start the crossing regression with empty packets to exercise the growth
  // path.
  Coupling c(g, grid, *mover, *solver, period, cross ? 0 : 16 * nt);
  c.production = production;
  int step0 = 0;
  double time0 = 0;
  const auto restart = params.get_as<std::string>("ks_restart_snapshot", "");
  if (!restart.empty()) {
    auto t0 = import_snapshot(restart, c,
                              layout == "octaves" || layout == "split" ||
                                  layout == "split_fixed" ||
                                  layout == "split_control");
    if (production) {
      H5File file(restart, H5OpenMode::read_parallel);
      step0 = file.read_scalar<uint32_t>("step");
      time0 = t0;
      io->resume_output_series(restart, file);
      auto& rng = data<rng_states_t<Exec::exec_tag>>("rng_states");
      if (file.shape("rng_states") !=
          std::vector<hsize_t>{hsize_t(rng.size()) * 4 * ranks})
        throw std::runtime_error("Incompatible snapshot RNG rank/lane count");
      io->read(rng, "rng_states", file, true);
      uint32_t next = 0;
      if (file.exists("ks_next_ptc_id")) {
        file.read_subset(&next, 1, "ks_next_ptc_id", rank, 1, 0);
      } else {
        std::vector<uint64_t> high(ranks, 0);
        auto ids = host_values(c.pt.id, c.pt.number());
        for (uint64_t id : ids)
          if ((id >> 32) < uint64_t(ranks))
            high[id >> 32] =
                std::max<uint64_t>(high[id >> 32], uint64_t(uint32_t(id)) + 1);
        MPI_Allreduce(MPI_IN_PLACE, high.data(), ranks, MPI_UINT64_T, MPI_MAX,
                      MPI_COMM_WORLD);
        if (high[rank] > UINT32_MAX)
          throw std::runtime_error("Particle ID space exhausted");
        next = high[rank];
      }
      c.pt.ptc_id().copy_prefix_from_host(&next, 1);
      if (floor != nullptr && file.exists("pair_injected")) {
        auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
        file.read_subset(injected, "pair_injected", index_t<2>(g.start, 0),
                         grid.extent(), index_t<2>(0, 0));
        injected.copy_to_device();
      }
      env.set_time(time0);
      env.set_step(step0);
    }
    Logger::print_info(
        "Imported synchronized torus snapshot at step {} time {}", step0, t0);
  } else if (tor) {
    if (!init_sane_torus_field(c.B, grid, torus(), g.bp))
      throw std::runtime_error("missing SANE field");
    initialize_particles(grid, torus(), false, g.pleft, g.pright, true,
                         g.density);
    if (!production)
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
  if (production && restart.empty()) {
    mover->initialize_charge(rank);
    c.share_sources(0);
    c.reflux(0);
    c.share_species(0);
  }
  c.field_halos(false, false);
  mover->kick_only(T(-.5 * g.h * g.ratio));
  if (production && restart.empty())
    output_endpoint(c, *io, *moments, *tracker, *cadence, 0, false);
  Exec::sync_stream();
  c.stats = Stats{};
  size_t n0 = c.pt.number();
  std::string file = prefix + "." + std::to_string(rank);
  std::ofstream probe;
  if (!tor && !cross) {
    probe.open(file + ".wave");
    probe.exceptions(std::ios::badbit | std::ios::failbit);
  }
  std::vector<double> peak(3 * g.faces.size(), 0.);
  int output = params.get_as<int64_t>("ks_profile_every_macro", 0);
  if (output < 0 || (output && ((int64_t(output) * g.macro) % rho_ticks ||
                                (int64_t(steps) * g.macro) % rho_ticks)))
    throw std::invalid_argument(
        "Profile output must coincide with a charge deposit on every level");
  bool perf = params.get_as<bool>("ks_timing_only", false);
  c.stats.trace = params.get_as<bool>("ks_trace_bulk", false);
  if (output) write_profile(c, file + ".p0");
  size_t hbm = 0;
  auto mem = [&]() {
#if defined(__HIPCC__) && defined(GPU_ENABLED)
    size_t free = 0, total = 0;
    if (hipMemGetInfo(&free, &total) != hipSuccess)
      throw std::runtime_error("hipMemGetInfo");
    hbm = std::max(hbm, total - free);
#endif
  };
  mem();
  MPI_Barrier(MPI_COMM_WORLD);
  auto t = MPI_Wtime();
  double last_log = t;
  int last_step = step0;
  for (int k = 0; k < steps; ++k) {
    // Each rank walks only its own clock. Interior levels synchronize each
    // side independently at the common endpoint of those two neighbors.
    for (int sub = g.ratio; sub <= g.macro; sub += g.ratio) {
      // A stock snapshot can be centered at any fine step. Establish clocks
      // at that shared endpoint while retaining absolute output timestamps.
      int tick = (step0 - step0 % g.macro) + k * g.macro + sub;
      c.advance(T(g.h * g.ratio), tick / g.ratio - 1, tick);
      if (production) {
        env.set_step(tick + step0 % g.macro);
        env.set_time(time0 + (k * g.macro + sub) * g.h);
        if (g.active(0, tick) || g.active(1, tick)) {
          c.reflux(tick);
          c.field_halos(tick);
        }
        if (tick % g.macro == 0 ||
            (floor != nullptr && tick % (g.ratio * period) == 0))
          c.share_species(tick);
        if (floor != nullptr) {
          const size_t first = c.pt.number();
          floor->update(g.h * g.ratio, tick / g.ratio);
          if (c.pt.number() > first)
            mover->kick_only(T(-.5 * g.h * g.ratio), first, c.pt.number());
        }
        // Include newborns in the same phase-aware transfer as crossing
        // particles. A coarse owner never gets ahead of its finer neighbor.
        if (g.active(0, tick) || g.active(1, tick)) c.migrate(tick);
      } else {
        c.sync(tick);
      }
    }
    if (production) {
      const int step = env.get_step();
      int stop = env.s_stop_requested ? 1 : 0;
      MPI_Allreduce(MPI_IN_PLACE, &stop, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      output_endpoint(c, *io, *moments, *tracker, *cadence, step,
                      stop || (k + 1 == steps && cadence->snap));
      c.integral.assign(Exec::exec_tag{}, 0.);
      if (step - last_step >= cadence->perf || stop || k + 1 == steps) {
        uint64_t slots = c.pt.number(), sum = 0, peak = 0;
        MPI_Reduce(&slots, &sum, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&slots, &peak, 1, MPI_UINT64_T, MPI_MAX, 0, MPI_COMM_WORLD);
        double now = MPI_Wtime();
        Logger::print_info(
            "Step {} time={} particles (occupied)={} max/rank={} ms/fine "
            "step={:.3f}",
            step, env.get_time(), sum, peak,
            1000 * (now - last_log) / (step - last_step));
        last_log = now;
        last_step = step;
      }
      if (stop) {
        Logger::print_info("SIGUSR1 checkpoint complete at shared endpoint {}",
                           step);
        steps = k + 1;
        break;
      }
    }
    if (output && ((k + 1) % output == 0 || k + 1 == steps))
      write_profile(c, file + ".p" + std::to_string(k + 1));
    if (cross)
      for (size_t f = 0; f < g.faces.size(); ++f)
        constraints(c, g.faces[f], peak.data() + 3 * f);
    if (!tor && !cross && k % 2 == 1) {
      for (double r : {10.7, 11.9}) {
        int gi = std::lround((std::log(r) - g.lower) / g.dx);
        if (gi < g.low || gi >= g.high) continue;
        auto idx =
            Conf::idx(index_t<2>(gi - g.start + 2, 2 + nt / 2), grid.extent());
        c.D[2].copy_to_host(idx.linear, 1);
        probe << std::setprecision(10) << g.macro * (k + 1) * g.h << " " << r
              << " " << c.D[2][idx] << "\n";
      }
    }
  }
  Exec::sync_stream();
  c.stats.wall = MPI_Wtime() - t;
  mem();
  if (production && !c.stats.trace && !output) {
    uint64_t peak = hbm;
    MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_UINT64_T, MPI_MAX,
                  MPI_COMM_WORLD);
    Logger::print_info("Max GPU memory at macro endpoint: {} bytes", peak);
    return;
  }
  if (c.stats.trace) {
    std::ofstream timings(file + ".trace");
    timings << std::setprecision(14);
    for (auto ab : c.stats.intervals)
      timings << ab.first - t << " " << ab.second - t << "\n";
  }
  Logger::print_info_all("PATCH_MEM hbm_bytes={} live_start={} stride={}", hbm,
                         n0, g.ratio);
  auto cells = host_values(c.pt.cell, c.pt.number());
  uint64_t live = 0;
  std::vector<int> travel(g.faces.size() * 4);
  for (auto cell : cells)
    if (cell != empty_cell) {
      ++live;
      if (!cross) continue;
      auto pos = get_pos(Conf::idx(cell, grid.extent()), grid.extent());
      int i = pos[0] + g.start - 2;
      for (size_t f = 0; f < g.faces.size(); ++f)
        for (int lane = 0; lane < 2; ++lane) {
          int j = nt / 2 + lane * 6, face = g.faces[f] + lane * collar;
          if (std::abs(i - face) > 12) continue;
          if (pos[1] == j - 1 && i >= face) ++travel[4 * f + 2 * lane];
          if (pos[1] == j + 1 && i < face) ++travel[4 * f + 2 * lane + 1];
        }
    }
  if (cross) {
    bool good = true;
    MPI_Allreduce(MPI_IN_PLACE, peak.data(), peak.size(), MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, travel.data(), travel.size(), MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    uint64_t total = live;
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
    for (size_t f = 0; f < g.faces.size(); ++f) {
      auto p = peak.data() + 3 * f;
      if (!rank)
        std::cout << "CROSS " << std::setprecision(12) << p[0] << " " << p[1]
                  << " " << p[2] << " " << total << " " << travel[4 * f] << " "
                  << travel[4 * f + 1] << " " << travel[4 * f + 2] << " "
                  << travel[4 * f + 3] << " face=" << g.faces[f] << std::endl;
      if (total != 8 * g.faces.size() || !(p[0] > 0) || p[1] > p[0] * 3e-6 ||
          p[2] > p[0] * 2e-8 ||
          *std::min_element(travel.begin() + 4 * f,
                            travel.begin() + 4 * f + 4) < 1)
        good = false;
    }
    if (!good) throw std::runtime_error("seam constraint/crossing regression");
  }
  if (c.stats.kicks != int64_t(steps) * g.macro / g.ratio)
    throw std::runtime_error("patch clock dispatch count mismatch");
  if (tor && !production && !perf && !output) write_disk(c, file);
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
run_configured_ks_octaves() {
  auto& env = sim_env();
  auto& p = env.params();
  std::unique_ptr<domain_comm<Conf, exec_policy_dynamic>> comm;
  try {
    auto cells = p.get_as<std::vector<int64_t>>("N");
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (cells.size() != 2 || cells[0] <= 0 || cells[0] > INT_MAX ||
        cells[1] <= 0 || cells[1] > INT_MAX ||
        (p.has("guard") && p.get_as<std::vector<int64_t>>("guard") !=
                               std::vector<int64_t>{2, 2}) ||
        (p.has("ranks") && p.get_as<std::vector<int64_t>>("ranks") !=
                               std::vector<int64_t>{ranks, 1}))
      throw std::invalid_argument(
          "Independent KS clocks require ranks=[world_size,1] and guard=[2,2]");
    if (p.get_as<int64_t>("damping_length_horizon", 0) ||
        !p.get_as<bool>("use_implicit", true) ||
        std::abs(p.get_as<double>("implicit_beta", .53) - .53) > 1e-10)
      throw std::invalid_argument(
          "Independent clocks require beta=.53 Picard and zero horizon sponge "
          "length");
    if (p.get_as<bool>("use_radiation", true) ||
        p.get_as<bool>("ks_subcycle", false))
      throw std::invalid_argument(
          "Independent KS clocks require radiation and the legacy subcycle "
          "mode to be disabled");
    if (p.get_as<double>("bh_spin", spin) != spin ||
        p.get_as<double>("ion_mass", 8.) != 8. ||
        !p.get_as<bool>("normalize_to_ion_mass", true) ||
        p.get_as<double>("q_e", 1.) != 1. ||
        p.get_as<double>("torus_temp", .04) != .04 ||
        p.get_as<double>("torus_r_lower", 6.2) != 6.2 ||
        p.get_as<double>("torus_r_max", 12.) != 12. ||
        p.get_as<int64_t>("ppc", 16) != 16)
      throw std::invalid_argument(
          "Clock study uses the a=.99, mu=8 ion-normalized, T=.04 quiet "
          "16-marker torus");
    auto faces =
        p.has("ks_octave_cells")
            ? p.get_as<std::vector<int64_t>>("ks_octave_cells").size()
            : (p.has("ks_octave_radii")
                   ? p.get_as<std::vector<double>>("ks_octave_radii").size()
                   : 1);
    if (faces < 1 || faces > 4)
      throw std::invalid_argument("Need 1 to 4 clock interfaces");
    int ratio = 1 << faces;
    auto steps = p.get_as<int64_t>("max_steps", 0);
    if (steps <= 0 || steps > INT_MAX - ratio)
      throw std::invalid_argument(
          "max_steps exceeds the supported patch clock range");
    if (env.is_restart()) {
      p.add("ks_restart_snapshot", env.restart_file());
      env.finish_restart();  // the patch reader handles the saved global mesh
    }
    if (p.has("ks_restart_snapshot")) {
      H5File file(p.get_as<std::string>("ks_restart_snapshot"),
                  H5OpenMode::read_parallel);
      if (!file.is_valid())
        throw std::runtime_error("Cannot open patch restart");
      steps -= file.read_scalar<uint32_t>("step");
    }
    if (steps <= 0 || steps > INT_MAX - ratio)
      throw std::invalid_argument("Invalid remaining fine-step count");
    if (steps % ratio) {
      steps += ratio - steps % ratio;
      Logger::print_info("Rounding run end up to the next shared endpoint");
    }
    p.add("patch_dt", p.get_as<double>("dt", 0.));
    auto dir =
        std::filesystem::path(p.get_as<std::string>("output_dir", "Data"));
    std::filesystem::create_directories(dir);
    comm = std::make_unique<domain_comm<Conf, exec_policy_dynamic>>();
    run("octaves", "torus", int(cells[0]), int(cells[1]), int(steps / ratio),
        p.get_as<int64_t>("current_smoothing", 5), (dir / "disk").string(),
        comm.get());
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}

int
run_ks_patch(int argc, char** argv) {
  try {
    if (argc != 8 && argc != 9)
      throw std::invalid_argument(
          "layout problem Nr Ntheta macrosteps smoothing output_prefix");
    if (argc == 9) sim_env(nullptr, nullptr, true).params().parse(argv[8]);
    run(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
        std::stoi(argv[5]), std::stoi(argv[6]), argv[7]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    int mpi = 0;
    MPI_Initialized(&mpi);
    if (mpi) MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
  return 0;
}
