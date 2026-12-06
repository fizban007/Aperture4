#pragma once
#include <climits>
// A single-tile integrator experiment. None of these stepping choices affects
// production systems. The stock arm runs the linked production
// update_particles.
#include "torus_sane.h"
#include "data/particle_data.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_updater.h"

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Aperture;
namespace ks_tile {
using Conf = Config<2>;
using Exec = exec_policy_dynamic<Conf>;
using T = Conf::value_t;
using Vec = vec_t<T, 3>;
using Ctx = ptc_context<2, int32_t, uint32_t, T>;
using Policy = coord_policy_gr_ks_sph<Conf>;
using Solver =
    field_solver_mod<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>;
using Base = ptc_updater<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>;
constexpr double spin = .99;
enum class Scheme { stock, cached, verlet, staggered };
constexpr std::array<const char*, 4> names{"stock", "cached", "verlet",
                                           "staggered"};

template <class F>
F&
data(const char* key) {
  F* f;
  sim_env().get_data(key, &f);
  return *f;
}

template <class Interp, class Idx, class Field>
HD_INLINE void
gather(Ctx& c, Idx idx, const extent_t<2>& ext, Field d, Field b) {
  Interp interp;
  for (int k = 0; k < 3; ++k) {
    c.E[k] = interp(c.x, d[k], idx, ext, stagger_t(7 ^ (1 << k)));
    c.B[k] = interp(c.x, b[k], idx, ext, stagger_t(1 << k));
  }
}

template <class P>
HD_INLINE Ctx
read_slot(P pt, size_t n) {
  Ctx c{};
  c.cell = pt.cell[n];
  c.flag = pt.flag[n];
  c.sp = get_ptc_type(c.flag);
  c.p = {pt.p1[n], pt.p2[n], pt.p3[n]};
  c.x = {pt.x1[n], pt.x2[n], pt.x3[n]};
  c.gamma = pt.E[n];
  return c;
}
template <class P>
HD_INLINE void
write_momentum(P pt, size_t n, const Ctx& c) {
  pt.p1[n] = c.p[0];
  pt.p2[n] = c.p[1];
  pt.p3[n] = c.p[2];
  pt.E[n] = c.gamma;
}

class Mover : public Base {
  struct Endpoint {
    uint32_t cell;
    Vec x, p;
    T energy;
  };
  buffer<Endpoint> cache{Exec::tmp_mem_type()};

 public:
  using Base::Base;
  // Initialization, final centering of staggered diagnostics, or the second
  // Verlet kick. This reads the *current* collocated D,B time level.
  void kick_only(T interval, size_t first = 0,
                 size_t last = std::numeric_limits<size_t>::max()) {
    const auto count = std::min(last, ptc->number());
    auto charges = m_charges, masses = m_masses;
    Exec::launch(
        [=] LAMBDA(auto pt, auto d, auto b) {
          const auto& g = Exec::grid();
          auto ext = g.extent();
          Exec::loop(first, count, [&] LAMBDA(auto n) {
            auto c = read_slot(pt, n);
            if (c.cell == empty_cell) return;
            auto idx = Conf::idx(c.cell, ext);
            auto pos = get_pos(idx, ext);
            auto x = g.coord_global(pos, c.x);
            x[0] = Policy::x1(x[0]);
            x[1] = Policy::x2(x[1]);
            gather<ks_linear_gather_2d>(c, idx, ext, d, b);
            gr_ks_boris_update<T, true>(T(spin), x, c.p, c.gamma, c.B, c.E,
                                        interval, charges[c.sp] / masses[c.sp]);
            write_momentum(pt, n, c);
          });
        },
        *ptc, *E, *B);
  }

  // A fresh quiet start has coincident ion/electron shapes. Populate the
  // species diagnostics at t=0 using exactly the mover's endpoint deposit.
  void initialize_charge(uint32_t rank) {
    const auto charges = m_charges;
    const auto n = ptc->number();
    Exec::launch(
        [=] LAMBDA(auto pt, auto j, auto rho, auto total) {
          auto ext = Exec::grid().extent();
          Exec::loop(size_t(0), n, [&] LAMBDA(size_t k) {
            auto c = read_slot(pt, k);
            c.new_x = c.x;
            c.dc.set(0);
            c.weight = charges[c.sp] * pt.weight[k];
            deposit_t<2, Conf::spline_t, true>{}(
                c, j, rho, total, Conf::idx(c.cell, ext), ext, T(1), true);
            pt.id[k] = (uint64_t(rank) << 32) | k;
            pt.aux1[k] = T(0);
#ifdef PARA_PERP
            pt.work_para[k] = pt.work_perp[k] = pt.work_curv[k] = T(0);
#endif
          });
        },
        *ptc, *J, Rho, *rho_total);
    uint32_t next = n;
    ptc->ptc_id().copy_prefix_from_host(&next, 1);
    m_coord_policy->template process_J_Rho<Exec>(*J, Rho, *rho_total, T(1),
                                                 true);
    filter_current(m_filter_times, 0);
  }

  void save_endpoints(T dt) {
    auto count = ptc->number();
    if (cache.size() != count) cache.resize(count);
    auto out = cache.data();
    auto policy = *m_coord_policy;
    auto charges = m_charges, masses = m_masses;
    Exec::launch(
        [=] LAMBDA(auto pt, auto d, auto b) {
          const auto& g = Exec::grid();
          auto ext = g.extent();
          Exec::loop(size_t(0), count, [&] LAMBDA(auto n) {
            auto c = read_slot(pt, n);
            if (c.cell == empty_cell) return;
            auto idx = Conf::idx(c.cell, ext);
            auto pos = get_pos(idx, ext);
            c.q = charges[c.sp];
            c.m = masses[c.sp];
            gather<interpolator<Conf::spline_t, 2>>(c, idx, ext, d, b);
            policy.update_ptc(g, ext, c, pos, dt);
            out[n] = {uint32_t(Conf::idx(pos, ext).linear), c.new_x, c.p,
                      c.gamma};
          });
        },
        *ptc, *E, *B);
  }

  template <Scheme S>
  void advance(T dt, uint32_t step, bool charge = true) {
    if constexpr (S == Scheme::stock) {
      update_particles(dt, step);
    } else {
      if constexpr (S == Scheme::cached) save_endpoints(dt);
      using Tag = Exec::exec_tag;
      J->init_dev(Tag{});
      rho_total->init_dev(Tag{});
      for (size_t k = 0; k < Rho.size(); ++k) Rho[k]->init_dev(Tag{});
      const auto count = ptc->number();
      auto in = cache.data();
      auto policy = *m_coord_policy;
      const bool physical_wall = policy.inner_excision();
      auto charges = m_charges, masses = m_masses;
      Exec::launch(
          [=] LAMBDA(auto pt, auto d, auto b, auto j, auto rho, auto total) {
            const auto& g = Exec::grid();
            auto ext = g.extent();
            Exec::loop(size_t(0), count, [&] LAMBDA(auto n) {
              auto c = read_slot(pt, n);
              if (c.cell == empty_cell) return;
              auto idx = Conf::idx(c.cell, ext);
              auto pos = get_pos(idx, ext);
              c.weight = charges[c.sp] * pt.weight[n];
              if constexpr (S == Scheme::cached) {
                const auto end = in[n];
                auto goal = get_pos(Conf::idx(end.cell, ext), ext);
                for (int k = 0; k < 2; ++k) c.dc[k] = goal[k] - pos[k];
                pos = goal;
                c.new_x = end.x;
                c.p = end.p;
                c.gamma = end.energy;
              } else {
                auto x = g.coord_global(pos, c.x);
                x[0] = Policy::x1(x[0]);
                x[1] = Policy::x2(x[1]);
                gather<interpolator<Conf::spline_t, 2>>(c, idx, ext, d, b);
                T kick = S == Scheme::verlet ? dt * T(.5) : dt;
                gr_ks_boris_update<T, true>(T(spin), x, c.p, c.gamma, c.B, c.E,
                                            kick, charges[c.sp] / masses[c.sp]);
                // Gravity transports both x and the covector over the full
                // drift.
                policy.move_ptc(g, c, x, pos, dt, false, true);
              }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
              constexpr bool skip_zero = true;
#else
          constexpr bool skip_zero=false;
#endif
              const bool absorbed = physical_wall && pos[0] < int(g.guard[0]);
              auto last = Conf::idx(pos, ext);
              deposit_t<2, Conf::spline_t, skip_zero> deposit;
              deposit(c, j, rho, total, idx, ext, dt, charge && !absorbed);
              if (absorbed)
                deposit.drain_inner_endpoint(c, j, last, int(g.guard[0]) - pos[0], dt);
              write_momentum(pt, n, c);
              pt.x1[n] = c.new_x[0];
              pt.x2[n] = c.new_x[1];
              pt.x3[n] = c.new_x[2];
              pt.cell[n] = absorbed ? empty_cell : last.linear;
            });
          },
          *ptc, *E, *B, *J, Rho, *rho_total);
      policy.template process_J_Rho<Exec>(*J, Rho, *rho_total, dt, charge);
    }
    filter_current(m_filter_times, step);
    clear_guard_cells();
  }
};

// Stratified quantiles of the production truncated energy law and paired
// opposing BL meridional velocities, common to colocated electrons and ions.
struct BL {
  double r, th, delta, sigma, area, lapse, beta, c, emin;
  BL(double radius, double angle, double l) : r(radius), th(angle) {
    double s = std::sin(th), a = spin;
    delta = r * r - 2 * r + a * a;
    sigma = r * r + square(a * std::cos(th));
    area = square(r * r + a * a) - a * a * delta * s * s;
    lapse = std::sqrt(delta * sigma / area);
    beta = -2 * a * r / area;
    c = std::sqrt(1 + l * l * sigma / (area * s * s));
    emin = lapse * c - beta * l;
  }
  double density(const torus_orbit& t) const {
    return torus_density_moment(r, spin, delta, sigma, area, std::sin(th),
                                1 / std::sqrt(1 + 2 * r / sigma), emin, t.e0,
                                t.emax, t.temp);
  }
  Vec momentum(const torus_orbit& t, double quantile, double angle) const {
    double thermal = t.temp / (lapse * c);
    double g = 1 - thermal * std::log1p(quantile *
                                        std::expm1(-(t.emax - emin) / t.temp));
    double u = c * std::sqrt((g - 1) * (g + 1)),
           energy = lapse * c * g - beta * t.lz;
    return {T(u * std::sqrt(sigma / delta) * std::cos(angle) -
              (spin * t.lz - 2 * r * energy) / delta),
            T(u * std::sqrt(sigma) * std::sin(angle)), T(t.lz)};
  }
};

torus_orbit
torus() {
  double r = 12, root = std::sqrt(r),
         denom = std::pow(r, .75) * std::sqrt(r * root - 3 * root + 2 * spin);
  double l = (r * r - 2 * spin * root + spin * spin) / denom;
  return {spin, 6.2, r, BL(r, M_PI / 2, l).emin, BL(6.2, M_PI / 2, l).emin,
          l,    .04};
}

size_t
initialize_particles(const grid_ks_t<Conf>& grid, const torus_orbit& t,
                     bool cold, int first = 2, int last = INT_MAX,
                     bool full_torus = false, double density_scale = 20.95) {
  auto& pt = data<particle_data_t>("particles");
  std::vector<T> x[3], p[3], e, w;
  std::vector<uint32_t> flags, cells;
  const double ref = BL(12, M_PI / 2, t.lz).density(t);
  for (int j = 2; j < int(grid.N[1]) + 2; ++j)
    for (int i = first; i < std::min(int(grid.N[0]) + 2, last); ++i) {
      for (int xy = 0; xy < 2; ++xy) {
        T f = T(.25 + .5 * xy);
        double r = std::exp(grid.coord(0, i, f)),
               th = grid.coord(1, j, T(1) - f);
        BL bl(r, th, t.lz);
        // Vacuum margins keep every orbit and its shape inside the tile.
        if (cold) {
          if (i < 5 || j < 5 || i >= int(grid.N[0]) - 1 ||
              j >= int(grid.N[1]) - 1)
            continue;
        } else if (r < (full_torus ? t.r_in : 9.) || (!full_torus && r > 19) ||
                   bl.emin >= t.emax)
          continue;
        // Equal species density 100/9 makes omega_p^2=n*(1/m_e+1/m_i)=100.
        // The torus loader instead divides its total-species scale by all 16
        // slots.
        double density = cold ? 200. / 9. : density_scale * bl.density(t) / ref;
        for (int k = 0; k < 4; ++k) {
          auto u = cold ? Vec(T(0))
                        : bl.momentum(t, (k / 2 + .5) / 2,
                                      M_PI * (k % 2) + M_PI * (k / 2) * .5 +
                                          xy * M_PI * .25);
          T energy = ks_metric_2d<T>(spin, r, th).u0(u);
          for (auto sp : {PtcType::electron, PtcType::ion}) {
            x[0].push_back(f);
            x[1].push_back(1 - f);
            x[2].push_back(0);
            for (int c = 0; c < 3; ++c) p[c].push_back(u[c]);
            e.push_back(energy);
            w.push_back(
                density * r *
                (bl.sigma * std::sin(th) * std::sqrt(1 + 2 * r / bl.sigma)) /
                16);
            flags.push_back(gen_ptc_type_flag(sp));
            cells.push_back(Conf::idx(index_t<2>(i, j), grid.extent()).linear);
          }
        }
      }
    }
  auto n = w.size();
  if ((!full_torus && n == 0) || n > pt.size())
    throw std::runtime_error("invalid quiet population");
  if (!n) {
    pt.set_num(0);
    return 0;
  }
  pt.x1.copy_prefix_from_host(x[0].data(), n);
  pt.x2.copy_prefix_from_host(x[1].data(), n);
  pt.x3.copy_prefix_from_host(x[2].data(), n);
  pt.p1.copy_prefix_from_host(p[0].data(), n);
  pt.p2.copy_prefix_from_host(p[1].data(), n);
  pt.p3.copy_prefix_from_host(p[2].data(), n);
  pt.flag.copy_prefix_from_host(flags.data(), n);
  pt.cell.copy_prefix_from_host(cells.data(), n);
  pt.E.copy_prefix_from_host(e.data(), n);
  pt.weight.copy_prefix_from_host(w.data(), n);
  pt.set_num(n);
  return n;
}

void
configure(double dt, int nr, int nt, bool cold) {
  auto& p = sim_env(nullptr, nullptr, false).params();
  p.add("N", std::vector<int64_t>{nr, nt});
  p.add("guard", std::vector<int64_t>{2, 2});
  p.add("lower", cold ? std::vector<double>{std::log(1.e5), M_PI / 2 - .08}
                      : std::vector<double>{std::log(7.5), 0});
  p.add("size", cold ? std::vector<double>{.16, .16}
                     : std::vector<double>{std::log(22. / 7.5), M_PI});
  p.add("dt", dt);
  p.add("bh_spin", spin);
  p.add("use_implicit", true);
  p.add("implicit_beta", .53);
  p.add("damping_length", int64_t(0));
  p.add("damping_length_horizon", int64_t(0));
  p.add("num_species", int64_t(3));
  p.add("max_ptc_num", int64_t(nr) * nt * 16);
  p.add("max_ph_num", int64_t(1));
  p.add("rho_interval", int64_t(1));
  p.add("sort_interval", int64_t(0));
  p.add("random_seed", int64_t(13579));
  p.add("current_smoothing", int64_t(cold ? 0 : 5));
  p.add("fld_output_interval", int64_t(10000000));
  p.add("normalize_to_ion_mass", true);
  p.add("q_e", 1.);
  p.add("ion_mass", 8.);
  if (!p.has("torus_field_mode")) p.add("torus_field_mode", std::string("sane_double_loop"));
  if (!p.has("torus_loop_p")) p.add("torus_loop_p", 2.);
  if (!p.has("torus_loop_rho_c")) p.add("torus_loop_rho_c", .2);
  if (!p.has("torus_loop_taper_r")) p.add("torus_loop_taper_r", 8.);
  if (!p.has("torus_loop_taper_width")) p.add("torus_loop_taper_width", .55);
  if (!p.has("torus_guide_kappa")) p.add("torus_guide_kappa", .71);
}

template <class V>
auto
host_values(const V& v, size_t n) {
  using S = std::remove_cv_t<std::remove_reference_t<decltype(*v.host_ptr())>>;
  std::vector<S> result(n);
  v.copy_prefix_to_host(result.data(), n);
  return result;
}

double
kinetic(const grid_ks_t<Conf>& grid) {
  auto& pt = data<particle_data_t>("particles");
  auto n = pt.number();
  auto cells = host_values(pt.cell, n);
  auto flags = host_values(pt.flag, n);
  auto x = host_values(pt.x1, n), y = host_values(pt.x2, n),
       w = host_values(pt.weight, n);
  auto pr = host_values(pt.p1, n), pth = host_values(pt.p2, n),
       l = host_values(pt.p3, n);
  double result = 0;
  for (size_t i = 0; i < n; ++i) {
    if (cells[i] == empty_cell)
      throw std::runtime_error("tile particle left domain");
    auto pos = get_pos(Conf::idx(cells[i], grid.extent()), grid.extent());
    double r = std::exp(grid.coord(0, pos[0], x[i])),
           th = grid.coord(1, pos[1], y[i]);
    ks_metric_2d<double> g(spin, r, th);
    double gamma = g.alpha * g.u0({pr[i], pth[i], l[i]});
    double m = get_ptc_type(flags[i]) == int(PtcType::electron) ? .125 : 1.;
    result += m * w[i] * (gamma - 1) * grid.cell_size();
  }
  return result;
}

void
dump(const std::string& path, const grid_ks_t<Conf>& grid,
     buffer<double>& integrated) {
  auto ext = grid.extent();
  size_t n = ext.size();
  std::ofstream f(path, std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<double> plane(n);
  for (auto name : {"E", "B"}) {
    auto& v = data<vector_field<Conf>>(name);
    v.copy_to_host();
    for (int c = 0; c < 3; ++c) {
      for (size_t k = 0; k < n; ++k) plane[k] = v[c][Conf::idx(k, ext)];
      f.write(reinterpret_cast<const char*>(plane.data()), n * sizeof(double));
    }
  }
  auto values = host_values(integrated, 3 * n);
  f.write(reinterpret_cast<const char*>(values.data()), 3 * n * sizeof(double));
}

}  // namespace ks_tile
