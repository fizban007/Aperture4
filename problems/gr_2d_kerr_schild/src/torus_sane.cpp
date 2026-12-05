#include "torus_sane.h"
#include "framework/environment.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <vector>

namespace Aperture {
namespace {
double
raw_moment(const torus_orbit& t, double r, double th) {
  if (r < t.r_in || th <= 0 || th >= M_PI) return 0;
  double s = std::sin(th), c = std::cos(th);
  double d = r * r - 2 * r + t.a * t.a, h = r * r + t.a * t.a * c * c;
  double area = square(r * r + t.a * t.a) - t.a * t.a * d * s * s;
  double emin =
      2 * t.a * r * t.lz / area +
      std::sqrt(d * h / area) * std::sqrt(1 + t.lz * t.lz * h / (area * s * s));
  if (emin >= t.emax) return 0;
  return torus_density_moment(r, t.a, d, h, area, s,
                              1 / std::sqrt(1 + 2 * r / h), emin, t.e0, t.emax,
                              t.temp);
}
}  // namespace

bool
init_sane_torus_field(vector_field<Config<2>>& b,
                      const grid_ks_t<Config<2>>& grid,
                      const torus_orbit& orbit, double bp) {
  auto& params = sim_env().params();
  if (!params.has("torus_field_mode")) return false;
  auto mode = params.get_as<std::string>("torus_field_mode");
  if (mode == "legacy") return false;
  if (mode != "sane_double_loop")
    throw std::invalid_argument("Unknown torus_field_mode: " + mode);
  auto option = [&](const char* key, double fallback) {
    return params.has(key) ? params.get_as<double>(key, fallback) : fallback;
  };
  double q = option("torus_loop_q", 2.0);
  double p = option("torus_loop_p", 8.0);
  double cut = option("torus_loop_rho_c", 0.15);
  double r0 = option("torus_loop_r0", 0.0);
  // Zero radius leaves A_phi unchanged. Both lengths are in units of M.
  double taper_r = option("torus_loop_taper_r", 0.0);
  double taper_w = option("torus_loop_taper_width", 1.0);
  // Signed peak added guide amplitude / Bp in the KS Eulerian frame.
  double kappa = option("torus_guide_kappa", 0.0);
  if (!std::isfinite(taper_r) || taper_r < 0 ||
      !std::isfinite(taper_w) || taper_w <= 0 || !std::isfinite(kappa))
    throw std::invalid_argument(
        "SANE guide and taper require finite kappa, taper radius >= 0 "
        "and taper width > 0");
  if (!std::isfinite(q) || !std::isfinite(p) || p <= 1 ||
      !(cut >= 0 && cut < 1) || !std::isfinite(r0) || r0 < 0 ||
      !std::isfinite(bp) || !(orbit.temp > 0))
    throw std::invalid_argument(
        "SANE torus needs finite parameters, p > 1, "
        "0 <= rho_c < 1, r0 >= 0 and positive temperature");

  // Particle weights use the signed time-current moment divided by its
  // equatorial reference value. Use the same ratio before finding rho_max.
  double normalization = raw_moment(orbit, orbit.r_ref, M_PI / 2);
  if (normalization == 0 || !std::isfinite(normalization))
    throw std::runtime_error("SANE torus has invalid reference density");
  auto density = [&](double r, double th) {
    return raw_moment(orbit, r, th) / normalization;
  };
  // Global logical vertex indices give neighboring ranks identical A_phi
  // at shared corners, including guard replicas.
  Config<2>::value_t lower[2] = {1, 1};
  params.get_array("lower", lower);
  const int nx = grid.dims[0], ny = grid.dims[1];
  const int first_i = grid.offset[0] - grid.guard[0];
  const int first_j = grid.offset[1] - grid.guard[1];
  auto radius = [&](int i) {
    return std::exp(lower[0] + (i + first_i) * double(grid.delta[0]));
  };
  auto theta = [&](int j) {
    return lower[1] + (j + first_j) * double(grid.delta[1]);
  };
  std::vector<double> radii(nx + 1), flux(size_t(nx + 1) * (ny + 1));
  auto at = [&](int i, int j) -> double& {
    return flux[size_t(j) * (nx + 1) + i];
  };
  for (int i = 0; i <= nx; ++i) radii[i] = radius(i);
  double peak = 0;
  struct {
    double value;
    int radial_index;
  } eq_peak{0, 0};
  for (int i = grid.guard[0]; i <= grid.guard[0] + grid.N[0]; ++i) {
    double rho = density(radii[i], M_PI / 2);
    if (rho > eq_peak.value) eq_peak = {rho, i + first_i};
  }
  for (int j = 0; j <= ny; ++j) {
    for (int i = 0; i <= nx; ++i) {
      at(i, j) = density(radii[i], theta(j));
      if (i >= grid.guard[0] && i <= grid.guard[0] + grid.N[0] &&
          j >= grid.guard[1] && j <= grid.guard[1] + grid.N[1])
        peak = std::max(peak, at(i, j));
    }
  }
  const bool mpi = sim_env().use_mpi();
  if (mpi) {
    MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (r0 == 0)
      MPI_Allreduce(MPI_IN_PLACE, &eq_peak, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                    MPI_COMM_WORLD);
  }
  if (!(peak > 0))
    throw std::runtime_error("SANE torus has no resolved density");
  if (r0 == 0)
    r0 = std::exp(lower[0] + eq_peak.radial_index * double(grid.delta[0]));

  // (r/r0)^q absorbs a constant into A0 and keeps the unit-amplitude
  // potential well scaled. The same corner value enters both Yee fluxes.
  // Positive lobe, negative lobe, peak |B_p|^2, peak guide excess at centers.
  double extrema[4] = {};
  bool invalid = false;
  for (int i = 0; i <= nx; ++i) {
    double radial = std::pow(radii[i] / r0, q) * std::log(radii[i] / r0);
    if (taper_r > 0) {
      double x = (radii[i] - taper_r) / taper_w;
      double e = std::exp(-std::abs(x));
      radial *= (x >= 0 ? 1.0 : e) / (1.0 + e);
    }
    for (int j = 0; j <= ny; ++j) {
      double excess = at(i, j) / peak - cut;
      double value = excess > 0 ? radial * std::pow(excess, p) : 0;
      invalid |= !std::isfinite(value);
      at(i, j) = value;
      if (i >= grid.guard[0] && i <= grid.guard[0] + grid.N[0] &&
          j >= grid.guard[1] && j <= grid.guard[1] + grid.N[1]) {
        extrema[0] = std::max(extrema[0], value);
        extrema[1] = std::max(extrema[1], -value);
      }
    }
  }
  auto face = [&](int component, int i, int j) {
    double diff =
        component == 0 ? at(i, j + 1) - at(i, j) : at(i, j) - at(i + 1, j);
    return diff == 0 ? 0.0 : diff / grid.m_Ab[component][grid.get_idx(i, j)];
  };
  for (int j = grid.guard[1]; j < grid.guard[1] + grid.N[1]; ++j) {
    for (int i = grid.guard[0]; i < grid.guard[0] + grid.N[0]; ++i) {
      double r = std::sqrt(radii[i] * radii[i + 1]),
             th = theta(j) + 0.5 * grid.delta[1];
      double h = r * r + square(orbit.a * std::cos(th));
      double br = 0.5 * (face(0, i, j) + face(0, i + 1, j));
      double bt = 0.5 * (face(1, i, j) + face(1, i, j + 1));
      double b2 = (1 + 2 * r / h) * br * br + h * bt * bt;
      invalid |= !std::isfinite(b2);
      extrema[2] = std::max(extrema[2], b2);
      if (kappa != 0)
        extrema[3] = std::max(extrema[3], density(r, th) / peak - cut);
    }
  }
  if (invalid) extrema[2] = std::numeric_limits<double>::infinity();
  if (mpi)
    MPI_Allreduce(MPI_IN_PLACE, extrema, kappa != 0 ? 4 : 3, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
  if (!(extrema[0] > 0 && extrema[1] > 0 && extrema[2] > 0 &&
        std::isfinite(extrema[2])))
    throw std::runtime_error(
        "SANE field needs two resolved, finite lobes on opposite sides of r0");

  if (kappa != 0 && !(extrema[3] > 0))
    throw std::runtime_error("SANE guide has no resolved torus center");
  double scale = bp / std::sqrt(extrema[2]);
  for (auto idx : b[0].indices()) {
    auto pos = get_pos(idx, grid.extent());
    b[0][idx] = scale * face(0, pos[0], pos[1]);
    b[1][idx] = scale * face(1, pos[0], pos[1]);
    b[2][idx] = 0;
    if (kappa != 0) {
      // B^phi lives at the (r, theta) cell center. The squared positive
      // excess has zero slope at cutoff. A unit vector along the axial
      // Killing direction has phi component 1/sqrt(gamma_phi_phi).
      int i = pos[0];
      double r = std::sqrt(radii[i] * radii[i + 1]);
      double th = theta(pos[1]) + 0.5 * grid.delta[1];
      double excess = density(r, th) / peak - cut;
      if (excess > 0) {
        double gpp = Metric_KS::spatial<double>::g_33(
            orbit.a, r, std::sin(th), std::cos(th));
        b[2][idx] = (kappa * bp) * square(excess / extrema[3]) / std::sqrt(gpp);
      }
    }
  }
  b.copy_to_device();
  Logger::print_info(
      "SANE double loop: r0={}, density peak={}, Bp={}, flux scale={}", r0,
      peak, bp, scale);
  return true;
}
}  // namespace Aperture
