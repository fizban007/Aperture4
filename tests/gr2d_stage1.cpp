#include "../problems/gr_2d_kerr_schild/src/ks_tile_integrators.hpp"

using namespace ks_tile;
namespace {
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
