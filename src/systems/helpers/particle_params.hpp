#pragma once

#include "core/enum_types.h"
#include "framework/environment.h"
#include "utils/vec.hpp"
#include <stdexcept>

namespace Aperture {

template <typename T>
void
init_species_charge_mass(vec_t<T, max_ptc_types>& charges,
                         vec_t<T, max_ptc_types>& masses) {
  // Keep the original parameter precision in both fp32 and fp64 builds.
  float q_e = 1.0f, ion_mass = 1.0f;
  bool normalize_to_ion_mass = false;
  auto& params = sim_env().params();
  params.get_value("q_e", q_e);
  params.get_value("ion_mass", ion_mass);
  params.get_value("normalize_to_ion_mass", normalize_to_ion_mass);
  if (!(ion_mass > 0)) throw std::invalid_argument("ion_mass must be positive");

  for (int i = 0; i < max_ptc_types; ++i) {
    charges[i] = q_e;
    masses[i] = q_e;
  }
  charges[int(PtcType::electron)] = -q_e;
  if (normalize_to_ion_mass) {
    masses[int(PtcType::electron)] = masses[int(PtcType::positron)] =
        T(q_e) / ion_mass;
  } else {
    masses[int(PtcType::ion)] *= ion_mass;
  }
}

inline uint32_t
charge_deposit_interval(uint32_t interval) {
  sim_env().params().get_value("rho_interval", interval);
  if (!interval) throw std::invalid_argument("rho_interval must be positive");
  return interval;
}

}  // namespace Aperture
