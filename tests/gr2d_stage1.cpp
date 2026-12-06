// A single-tile integrator experiment. None of these stepping choices affects
// production systems. The stock arm runs the linked production
// update_particles.
#include "../problems/gr_2d_kerr_schild/src/torus_sane.h"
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
namespace {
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
  void kick_only(T interval) {
    const auto count = ptc->number();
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
  void advance(T dt, uint32_t step) {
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
              deposit_t<2, Conf::spline_t, skip_zero>{}(c, j, rho, total, idx,
                                                        ext, dt, true);
              write_momentum(pt, n, c);
              pt.x1[n] = c.new_x[0];
              pt.x2[n] = c.new_x[1];
              pt.x3[n] = c.new_x[2];
              pt.cell[n] = Conf::idx(pos, ext).linear;
            });
          },
          *ptc, *E, *B, *J, Rho, *rho_total);
      policy.template process_J_Rho<Exec>(*J, Rho, *rho_total, dt, true);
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
                     bool cold) {
  auto& pt = data<particle_data_t>("particles");
  std::vector<T> x[3], p[3], e, w;
  std::vector<uint32_t> flags, cells;
  const double ref = BL(12, M_PI / 2, t.lz).density(t);
  for (int j = 2; j < int(grid.N[1]) + 2; ++j)
    for (int i = 2; i < int(grid.N[0]) + 2; ++i) {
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
        } else if (r < 9 || r > 19 || bl.emin >= t.emax)
          continue;
        // Equal species density 100/9 makes omega_p^2=n*(1/m_e+1/m_i)=100.
        // The torus loader instead divides its total-species scale by all 16
        // slots.
        double density = cold ? 200. / 9. : 20.95 * bl.density(t) / ref;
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
  if (n == 0 || n > pt.size())
    throw std::runtime_error("invalid quiet population");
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
  p.add("torus_field_mode", std::string("sane_double_loop"));
  p.add("torus_loop_p", 2.);
  p.add("torus_loop_rho_c", .2);
  p.add("torus_loop_taper_r", 8.);
  p.add("torus_loop_taper_width", .55);
  p.add("torus_guide_kappa", .71);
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

template <Scheme S>
void
tile(double dt, int steps, const std::string& prefix, int nr, int nt,
     bool cold) {
  configure(dt, nr, nt, cold);
  auto& env = sim_env();
  grid_ks_t<Conf> grid;
  auto mover = env.register_system<Mover>(grid);
  auto solver = env.register_system<Solver>(grid);
  env.init();
  auto t = torus();
  auto& b = data<vector_field<Conf>>("Bdelta");
  if (!cold && !init_sane_torus_field(b, grid, t, .0587437841858445))
    throw std::runtime_error("missing SANE field");
  // A weak, smooth toroidal displacement excites the electron response
  // without changing div D in axisymmetry.
  data<vector_field<Conf>>("Edelta").set_values(2, [cold](auto x, auto th,
                                                          auto) {
    double r = std::exp(x);
    if (cold) return .001 / (r * std::sin(th));
    return .007 *
           std::exp(-square((r - 12) / 1.4) - square((th - M_PI / 2) / .25)) /
           r;
  });
  solver->assemble_total_fields();
  auto count = initialize_particles(grid, t, cold);
  auto ext = grid.extent();
  const size_t n = ext.size();
  buffer<double> integrated(3 * n, Exec::tmp_mem_type());
  integrated.assign(Exec::exec_tag{}, 0.0);
  double k0 = kinetic(grid);
  dump(prefix + ".initial", grid, integrated);
  if constexpr (S == Scheme::staggered) mover->kick_only(T(-dt / 2));
  Exec::sync_stream();
  auto start = std::chrono::steady_clock::now();
  for (int step = 0; step < steps; ++step) {
    mover->template advance<S>(T(dt), step);
    auto dest = integrated.data();
    Exec::launch(
        [=] LAMBDA(auto j) {
          Exec::loop(size_t(0), n, [&] LAMBDA(auto i) {
            for (int c = 0; c < 3; ++c)
              dest[c * n + i] += dt * j[c][Conf::idx(i, ext)];
          });
        },
        data<vector_field<Conf>>("J"));
    solver->update(dt, step);
    if constexpr (S == Scheme::verlet) mover->kick_only(T(dt / 2));
  }
  Exec::sync_stream();
  auto seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  // The diagnostic is destructive only after the last step. In production
  // moments need a centered copy, and a restart must save the native phase.
  if constexpr (S == Scheme::staggered) mover->kick_only(T(dt / 2));
  double k1 = kinetic(grid);
  dump(prefix + ".final", grid, integrated);
  std::ofstream f(prefix + ".meta");
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f << std::setprecision(17) << nr << " " << nt << " " << dt << " " << steps
    << " " << count << " " << k0 << " " << k1 << " " << seconds << "\n";
}

using V = vec_t<double, 3>;
// A smooth manufactured magnetized KS orbit. Prescribed fields vary in both
// space and time, so querying the new endpoint is observable at first order.
void
orbit_kick(V x, V& p, double t, double dt, bool stationary) {
  V b{.02 * std::cos(.7 * t) / x[0], .035 * (1 + .2 * std::sin(t)) / x[0],
      .08 / x[0]};
  V d{.032 * std::sin(1.2 * t) + .012 * std::cos(x[1]),
      .012 * std::cos(.8 * t) / x[0], .02 * std::sin(.6 * t) / x[0]};
  if (stationary) {
    // A_phi=0.025 r^2 sin^2(theta), A_t=0. The KS shift requires
    // nonzero Eulerian D even though the coordinate electric field vanishes.
    using G = Metric_KS::spatial<double>;
    double r = x[0], s = std::sin(x[1]), c = std::cos(x[1]);
    ks_metric_2d<double> g(spin, r, x[1]);
    double root = G::sqrt_gamma(spin, r, s, c);
    b = {.05 * r * r * s * c / root, -.05 * r * s * s / root, 0.};
    double dphi = -root * g.beta * b[1] / g.alpha;
    d = {G::gu13(spin, r, s, c) * dphi, 0., G::gu33(spin, r, s, c) * dphi};
  }
  double u0;
  gr_ks_boris_update<double, true>(spin, x, p, u0, b, d, dt, -8.);
}
std::array<double, 6>
orbit(Scheme m, double dt, int steps, bool stationary = false) {
  V x{12., 1.45, 0.}, p{.18, .7, 3.8};
  if (m == Scheme::staggered) orbit_kick(x, p, 0, -dt / 2, stationary);
  for (int i = 0; i < steps; ++i) {
    double t = i * dt;
    orbit_kick(x, p, t, m == Scheme::staggered ? dt : dt / 2, stationary);
    gr_ks_geodesic_advance_2d(spin, dt, x, p, false, 0.);
    if (m != Scheme::staggered)
      orbit_kick(x, p, m == Scheme::verlet ? t + dt : t, dt / 2, stationary);
  }
  if (m == Scheme::staggered) orbit_kick(x, p, dt * steps, dt / 2, stationary);
  return {x[0], x[1], x[2], p[0], p[1], p[2]};
}

void
modes() {
  // Linear, homogeneous Maxwell + cold electrons, frequency 10/M. In units
  // normalized to omega_p, E and velocity have the same energy weight.
  constexpr double h = .0012, omega = 10., time = 4.8;
  auto ref = orbit(Scheme::verlet, h / 16, 64000);
  for (int k = 0; k < 4; ++k)
    for (int factor : {1, 2, 4}) {
      auto m = Scheme(k);
      double dt = h * factor, d = dt * omega;
      int steps = 4000 / factor;
      double e = 1, v = 0, x = 0, max_energy = 0;
      if (m == Scheme::staggered) v -= .5 * d * e;
      for (int i = 0; i < steps; ++i) {
        const double old = e;
        double mid = v + (m == Scheme::staggered ? d : .5 * d) * old;
        double dx = d * mid;
        x += dx;
        e -= dx;
        v = mid;
        if (m != Scheme::staggered)
          v += .5 * d * (m == Scheme::verlet ? e : old);
        double sync = v + (m == Scheme::staggered ? .5 * d * e : 0);
        max_energy = std::max(max_energy, std::abs(e * e + sync * sync - 1));
      }
      double sync = v + (m == Scheme::staggered ? .5 * d * e : 0);
      auto constants = [](const std::array<double, 6>& y) {
        double r = y[0], th = y[1], s = std::sin(th);
        V u{y[3], y[4], y[5]};
        return std::array<double, 2>{-Metric_KS::spatial<double>::u_0(
                                         spin, r, s, std::cos(th), u, false),
                                     u[2] - 8 * .025 * r * r * s * s};
      };
      auto initial = constants({12., 1.45, 0., .18, .7, 3.8});
      auto final = constants(orbit(m, dt, steps, true));
      double de = std::abs(final[0] - initial[0]),
             dl = std::abs(final[1] - initial[1]);
      std::cout << std::setprecision(12) << "STATIC " << names[k] << " "
                << factor << " " << de << " " << dl << "\n";
      if (!(de < 1.e-5 && dl < 1.e-4))
        throw std::runtime_error("stationary KS invariant regression");
      auto state = orbit(m, dt, steps);
      double ex = 0, ep = 0;
      for (int j = 0; j < 3; ++j) {
        ex += square((state[j] - ref[j]) * (j == 0 ? 1. : 12.));
        ep += square((state[j + 3] - ref[j + 3]) / (j == 0 ? 1. : 12.));
      }
      std::cout << std::setprecision(12) << "MODE " << names[k] << " " << factor
                << " "
                << std::hypot(e - std::cos(omega * time),
                              sync - std::sin(omega * time))
                << " " << max_energy << " "
                << std::abs(x - (1 - std::cos(omega * time))) << " "
                << std::sqrt(ex) << " " << std::sqrt(ep) << "\n";
      if (!std::isfinite(ep + ex + max_energy) ||
          ((m == Scheme::verlet || m == Scheme::staggered) &&
           (max_energy > square(d) * .27 || std::sqrt(ex) > .0001 ||
            std::sqrt(ep) > .0001)) ||
          ((m == Scheme::stock || m == Scheme::cached) && max_energy < .1))
        throw std::runtime_error("mode convergence regression");
    }
}
}  // namespace

int
main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "modes") {
      modes();
      return 0;
    }
    if (argc != 7 && argc != 8)
      throw std::invalid_argument(
          "expected scheme dt steps output-prefix Nr Ntheta [cold], or modes");
    double dt = std::stod(argv[2]);
    int steps = std::stoi(argv[3]), nr = std::stoi(argv[5]),
        nt = std::stoi(argv[6]);
    if (!(dt > 0) || steps <= 0 || nr < 8 || nt < 8)
      throw std::invalid_argument("invalid tile/time");
    std::string s = argv[1], p = argv[4];
    bool cold = argc == 8 && std::string(argv[7]) == "cold";
    if (argc == 8 && !cold)
      throw std::invalid_argument("unknown initial condition");
    if (s == "stock")
      tile<Scheme::stock>(dt, steps, p, nr, nt, cold);
    else if (s == "cached")
      tile<Scheme::cached>(dt, steps, p, nr, nt, cold);
    else if (s == "verlet")
      tile<Scheme::verlet>(dt, steps, p, nr, nt, cold);
    else if (s == "staggered")
      tile<Scheme::staggered>(dt, steps, p, nr, nt, cold);
    else
      throw std::invalid_argument("unknown scheme");
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
