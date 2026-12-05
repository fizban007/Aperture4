#pragma once

#include "data/fields.h"
#include "framework/config.h"
#include "systems/grid_ks.h"
#include "systems/physics/metric_kerr_schild.hpp"

namespace Aperture {

// The Vlasov number-current moment used for both particle weights (Scalar)
// and differences of the magnetic flux function (double).
template <typename T>
HD_INLINE T
torus_density_moment(T r, T a, T delta, T sigma, T area, T sinth, T lapse,
                     T emin, T e0, T emax, T temp) {
  T prefactor = 2.0 * M_PI * temp / math::sqrt(delta * sinth * sinth);
  T low = math::exp(-(emin - e0) / temp);
  T high = math::exp(-(emax - e0) / temp);
  T st = prefactor * ((temp - emax) * high - (temp - emin) * low);
  T sphi = prefactor * (low - high);
  T st_up = -(area * st + 2.0 * a * r * sphi) / (delta * sigma);
  return lapse * st_up;
}

struct torus_orbit {
  double a, r_in, r_ref, e0, emax, lz, temp;
};

// Returns false for the executable's original field initialization.
bool init_sane_torus_field(vector_field<Config<2>>& b,
                           const grid_ks_t<Config<2>>& grid,
                           const torus_orbit& orbit, double bp);

}  // namespace Aperture
