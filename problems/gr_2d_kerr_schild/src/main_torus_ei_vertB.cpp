/*
 * Copyright (c) 2020 Alex Chen.
 * This file is part of Aperture (https://github.com/fizban007/Aperture4.git).
 *
 * Aperture is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Aperture is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include "torus_sane.h"
#include "core/cuda_control.h"
#include "core/enum_types.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "injector.h"
#include "systems/data_exporter.h"
#include "systems/domain_comm.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/gather_tracked_ptc.h"
#include "systems/compute_moments_gr_ks.h"
#include "systems/grid_ks.h"
#include "systems/radiative_transfer_impl.hpp"
#include "systems/radiation/gr_ks_ic_radiation_scheme_fido.hpp"
#include "systems/radiation/default_radiation_scheme_gr.hpp"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_injector_new.h"
#include "systems/ptc_updater.h"
#include "utils/util_functions.h"
#include "utils/hdf_wrapper.h"
#include "utils/interpolation.hpp"
// #define BOOST_MATH_DISABLE_FLOAT128
// #include "boost/math/special_functions/gamma.hpp"

int run_configured_ks_octaves();

using namespace std;

namespace Aperture {

  template <typename Conf>
  void initial_vacuum_wald(vector_field<Conf> &B0, vector_field<Conf> &D0,
                          const grid_ks_t<Conf> &grid);

  template <typename Conf>
  void initial_vacuum_wald_limited(vector_field<Conf> &B0, vector_field<Conf> &D0,
                                  const grid_ks_t<Conf> &grid, Scalar r_in, Scalar r_out);

  HOST_DEVICE Scalar Delta(Scalar r, Scalar a){
    return r * r - 2.0 * r + a * a;
  } 

  HOST_DEVICE Scalar Sigma( Scalar r, Scalar th,Scalar a){
    return r * r + a * a * math::cos(th) * math::cos(th);
  }

  // HOST_DEVICE Scalar blnormLower(Scalar r, Scalar th, Scalar a, Scalar p_t, Scalar p_r, Scalar p_th, Scalar Lz){
  //   Scalar Delta = blDelta(r,a);
  //   Scalar Sigma = blSigma(r,th,a);
  //   Scalar sin2 =  math::sin(th) * math::sin(th);
  //   Scalar cos2 =  math::cos(th) * math::cos(th);
  //   Scalar numerator =  p_t * p_t * (a * a * Delta * sin2 - (a * a + r * r) * (a * a + r * r)) + 
  //                     p_r * p_r * Delta * Delta + 
  //                     p_th * p_th * Delta + 
  //                     Lz * Lz * (Sigma - 2.0 * r)/sin2
  //                      - 4.0 * a * r * Lz * p_t;
  //   return numerator/(Delta * Sigma);
  // }
  
  

  HOST_DEVICE Scalar A(Scalar r, Scalar th, Scalar a){ 
    return (a * a + r * r) * (a * a + r * r) - a * a * Delta(r,a) * math::sin(th) * math::sin(th);
  }

  HOST_DEVICE Scalar blbetaphi(Scalar r, Scalar th, Scalar a){
    return  - 2.0 * a * r/A(r, th, a);
  }

  HOST_DEVICE Scalar blalpha(Scalar r, Scalar th, Scalar a){
    return math::sqrt(Delta(r,a) * Sigma(r,th,a)/A(r, th, a));
  }

  HOST_DEVICE Scalar ksalpha(Scalar r, Scalar th, Scalar a){
    return math::sqrt(Delta(r,a) * Sigma(r,th,a)/(r * r + a * a * math::cos(th) * math::cos(th)));
  }

  HOST_DEVICE Scalar ksDetGamma(Scalar r, Scalar th, Scalar a) {
    Scalar costh = math::cos(th);
    Scalar sinth = math::sin(th);
    Scalar common = r * r + a * a * costh * costh;
    return common * (r * r + 2.0 * r + a * a * costh * costh) * sinth * sinth;
  } 

  // HOST_DEVICE Scalar energy(Scalar r, Scalar th, Scalar a, Scalar p_r, Scalar p_th, Scalar lz){
  //   Scalar Delta = blDelta(r,a);
  //   Scalar Sigma = blSigma(r,th,a);
  //   Scalar sinth =  math::sin(th);
  //   Scalar discriminant = p_r * p_r * Delta * Delta + 
  //                     p_th * p_th * Delta + 
  //                     Lz * Lz * (Sigma - 2.0 * r)/sin2+1;
  //   return  blalpha(r, th, a)*math::sqrt(discriminant)- blbetaphi(r, th, a) * Lz;
  // }

  //Emin is in in the middle
  HOST_DEVICE Scalar Emin(Scalar r, Scalar th, Scalar a, Scalar Lz){
    Scalar Av = A(r, th, a);
    Scalar C = math::sqrt(Lz * Lz * Sigma(r,th,a)/(Av * math::sin(th) * math::sin(th)) + 1.0);//unsure what to call this
    Scalar alpha = blalpha(r, th, a);
    Scalar beta3 = blbetaphi(r, th, a);
    return  - beta3 * Lz + alpha * C;
  }

  HOST_DEVICE Scalar globalEmin(Scalar a, Scalar r0){
    Scalar r03= r0 * r0 * r0;
    Scalar term= a*a*a + a * r0 * (r0 - 2.0);
    Scalar sqrtterm = r03 * term * term;
    Scalar num = a*a * r0*r0 * (5.0-3.0 * r0) + r03 * (r0-3.0) * (r0-2.0) * (r0-2.0) - 2.0 * math::sqrt(sqrtterm);
    Scalar denom = r03 * ( (r0-3.0) * (r0-3.0) * r0 - 4.0 * a*a );
    return math::sqrt(num/denom);
  }

  HOST_DEVICE Scalar AngularMomentum(Scalar a,  Scalar r0, Scalar E0){
    Scalar a3= a * a * a;
    Scalar term= a3+ a * r0 * (r0 - 2.0);
    Scalar sqrtterm = r0*r0*r0 * term * term;
    Scalar num = a * a3 + a*a * r0 *(3.0* r0 - 4.0) - math::sqrt(sqrtterm);
    Scalar denom = a * (a*a - (r0 - 2.0)*(r0 - 2.0) * r0);
    return E0*num/denom;
  }

  HOST_DEVICE Scalar energyMax(Scalar a, Scalar rmin, Scalar Lz){
    return Emin(rmin,M_PI/2, a, Lz); 
  }


  // HOST_DEVICE Scalar blp_r_max(Scalar r, Scalar th, Scalar a, Scalar Emax, Scalar Lz) {
  //   Scalar Delta = Metric_KS::Delta(a, r);
  //   Scalar Sigma = Metric_KS::rho2(a, r, th);
  //   return math::sqrt(Sigma/Delta * invp_t(r, th, a, Emax, Lz));
  // }

  // HOST_DEVICE Scalar blp_th_max(Scalar r, Scalar th, Scalar a, Scalar Emax, Scalar Lz) {
  //   Scalar Sigma = Metric_KS::rho2(a, r, th);
  //   return math::sqrt(Sigma * invp_t(r, th, a, Emax, Lz));
  // }
 
  




  HOST_DEVICE vec_t<Scalar,3> torus_momentum(Scalar r, Scalar th, Scalar a, Scalar Emax, Scalar Temp, Scalar Lz, rand_state& state) {
    // Minimum allowed energy at this position
    Scalar Sigmav = Sigma(r,th,a);
    Scalar Av = A(r, th, a);
    Scalar C = math::sqrt(Lz * Lz * Sigmav/(Av * math::sin(th) * math::sin(th)) + 1);//unsure what to call this
    Scalar alpha = blalpha(r, th, a);
    Scalar beta3 = blbetaphi(r, th, a);
    Scalar Emin_val =  - beta3 * Lz + alpha * C;
    if ( Emin_val >=   Emax) {
      // printf("Emin >=  Emax: r - >%f, th - >%f, Emin - >%f, Emax - >%f\n", r, th, Emin_val,Emax);
      return vec_t<Scalar, 3>{0, 0, 0};
    }
    Scalar Deltav = Delta(r,a);
    Scalar That = Temp/(alpha * C);
    Scalar phatmaxval = (Emax + beta3 * Lz)/(alpha * C);
    Scalar phatmax2 =  phatmaxval * phatmaxval - 1.0;
    // Sampling. Unlike torus_vertB, which draws phat^2 from the
    // non-relativistic exp(-phat^2/2That), this inverts the CDF of the exact
    // relativistic Boltzmann factor exp(-(ghat-1)/That) in the Lorentz factor
    // ghat = sqrt(1+phat^2), truncated at ghat_max. Since ghat - 1 =
    // (E - Emin)/(alpha*C), this is consistent with the energy-space Boltzmann
    // integral that torus_Density uses to set the particle weights. The two
    // agree to O(phat^2); they diverge once That approaches ~0.1.
    Scalar u1 =  rng_uniform<Scalar>(state);
    Scalar Zscaled = 1.0 - math::exp(-(math::sqrt(1.0 + phatmax2) - 1.0) / That);
    Scalar phatval = 1.0 - That * math::log(1.0 - u1 * Zscaled);
    Scalar phat = math::sqrt(phatval*phatval - 1.0);
    Scalar energy =  - beta3 * Lz + alpha * C * math::sqrt(1 + phat * phat);
    Scalar u2 =  rng_uniform<Scalar>(state);
    Scalar blp_r = C * math::sqrt(Sigmav/Deltav) * phat * math::cos(2.0 * M_PI * u2);
    Scalar blp_th = C * math::sqrt(Sigmav) * phat * math::sin(2.0 * M_PI * u2);
    Scalar ksp_r = blp_r - (a * Lz - 2.0 * r * energy) / Deltav;
    // printf("r - >%f, th - >%f, Emin - >%f, Emax - >%f, pt - >%f, pr - >%f, pth - >%f,pphi - >%f,phat - >%f,phatmax - >%f\n", r, th, Emin_val,Emax, - energy,ksp_r,blp_th,Lz,phat,math::sqrt(phatmax2));
    // Scalar s = 0.01;
    // if(14 + s>r && r>14 - s && th>M_PI/2 - s && th<M_PI/2 + s){
    //   printf("%f,",phat);
    // }
    return vec_t<Scalar, 3>{ksp_r, blp_th, Lz};
    // printf("Failed: r = %f, th = %f, Emin = %f,Emax = %f, \n", r, th, Emin_val,Emax);
  }
  
  HOST_DEVICE Scalar torus_Density(Scalar r, Scalar th, Scalar a, Scalar E0, Scalar Emax, Scalar Temp, Scalar Lz) {
    Scalar Deltav = Delta(r,a);
    Scalar Sigmav = Sigma(r, th, a);
    Scalar Av = A(r, th, a);
    Scalar sinth = math::sin(th);
    return torus_density_moment(r, a, Deltav, Sigmav, Av, sinth,
                                Metric_KS::alpha(a, r, th), Emin(r, th, a, Lz),
                                E0, Emax, Temp);
  }

//   template <typename Conf> void magnetic_loop(vector_field<Conf> &B0, vector_field<Conf> &D0, const grid_ks_t<Conf> &grid) {
//     typename Conf::value_t Bp = 1.0;
//     sim_env().params().get_value("Bp", Bp);
//     int ppc = 20;
//     sim_env().params().get_value("ppc", ppc);
//     double set_max_density = 1.0;
//     sim_env().params().get_value("torus_max_density", set_max_density);
//     //this is the radius of the inner edge of the torus
//     double r_lower = 10.0;
//     sim_env().params().get_value("torus_r_lower", r_lower);
//     //this is the radius of maximum density
//     double r_max = 14.0;
//     sim_env().params().get_value("torus_r_max", r_max);
//     double spin = 0.999;
//     sim_env().params().get_value("bh_spin", spin);
//     double temp = 0.001;
//     sim_env().params().get_value("torus_temp", temp);
//     double E0= globalEmin(spin, r_max);
//     double Lz = AngularMomentum(spin, r_max, E0);
//     double Emax = energyMax(spin, r_lower, Lz);
//     double max_density = torus_Density(r_max, M_PI/2, spin, E0, Emax, temp, Lz);

//     exec_policy_dynamic<Conf>::launch(
//         [Bp] LAMBDA(auto B, auto D, auto a) {
//           auto &grid = exec_policy_dynamic<Conf>::grid();
//           auto ext = grid.extent();

//           // for (auto idx : grid_stride_range(Conf::begin(ext), Conf::end(ext)))
//           // {
//           exec_policy_dynamic<Conf>::loop(
//               Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
//                 auto pos = get_pos(idx, ext);
//                 auto r = grid_ks_t<Conf>::radius(
//                     grid.template coord<0>(pos[0], false));
//                 auto r_s =
//                     grid_ks_t<Conf>::radius(grid.template coord<0>(pos[0], true));
//                 auto th =
//                     grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], false));
//                 auto th_s =
//                     grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], true));
//                 if (math::abs(th_s) < TINY){th_s = (th_s < 0.0f ? -1.0f : 1.0f) * 0.01 * grid.delta[1];}
//                 //this is the correct 
//                 Scalar prefactor =  Bp / max_density /math::sqrt{ (r_s * r_s + a * a * math::cos(th_s) * math::cos(th_s)) * 
//                                           (r_s * r_s - 2.0* r_s + a * a * math::cos(th_s) * math::cos(th_s))  *
//                                            math::sin(th_s) * math::sin(th_s) };
//                 Scalar eps = 1e-6;

//                 if(torus_Density(r_s, th_s, spin, E0,Emax, temp, Lz)/max_density < 0.2){//cut off to avoid magnetization blow up 
//                   B[0][idx] = 0.0;
//                   B[1][idx] = 0.0;
//                 }
//                 else{
//                   B[0][idx] = prefactor * (torus_Density(r_s,th_s+eps,spin, E0,Emax, temp, Lz)-
//                                           torus_Density(r_s,th_s-eps,spin, E0,Emax, temp, Lz))/(2.0 * eps);
//                   B[1][idx] =  prefactor * (torus_Density(r_s+eps,th_s,spin, E0,Emax, temp, Lz)-
//                                           torus_Density(r_s-eps,th_s,spin, E0,Emax, temp, Lz))/(2.0 * eps);
//                 }
                
//                 B[2][idx] = 0.0;

//                 D[0][idx] = 0.0;
//                 D[1][idx] = 0.0;
//                 D[2][idx] = 0.0;
//               });
//         },
//         B0, D0, grid.a);
//   exec_policy_dynamic<Conf>::sync();
// }
  


}  // namespace Aperture



using namespace Aperture;

int
main(int argc, char  * argv[]) {
  typedef Config<2> Conf;
  using value_t = Conf::value_t;

  auto &env = sim_environment::instance(&argc, &argv, true);

  if (env.params().has("ks_multioctave") && env.params().get_as<bool>("ks_multioctave", false))
    return run_configured_ks_octaves();

  // env.params().add("log_level", (int64_t)LogLevel::debug);

  domain_comm<Conf, exec_policy_dynamic> comm;
  // The torus always creates ions, including when radiative transfer is off.
  if (env.params().get_as<int64_t>("num_species", 2) <= int(PtcType::ion)) {
    Logger::print_err("torus_ei_vertB needs num_species >= 3 for the ion charge deposit");
    return 1;
  }

  grid_ks_t<Conf> grid(comm);

  auto pusher = env.register_system<ptc_updater<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(grid, &comm);
  auto moments = env.register_system<compute_moments_gr_ks<Conf, exec_policy_dynamic>>(grid);
  env.register_system<gather_tracked_ptc<Conf, exec_policy_dynamic>>(grid);
  bool use_radiation = true, use_bh_injector = false;
  env.params().get_value("use_radiation", use_radiation);
  env.params().get_value("use_bh_injector", use_bh_injector);
  if (use_radiation) {
    env.register_system<radiative_transfer<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph,
                                           default_radiation_scheme_gr>>(grid, &comm);
  }
  auto solver = env.register_system<field_solver_mod<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(grid, &comm);
  if (use_bh_injector) env.register_system<bh_injector<Conf>>(grid);
  auto exporter  = env.register_system<data_exporter<Conf, exec_policy_dynamic>>(grid, &comm);

  env.init();

  int ppc = 20;
  env.params().get_value("ppc", ppc);
  double set_max_density = 1.0;
  env.params().get_value("torus_max_density", set_max_density);
  //this is the radius of the inner edge of the torus
  double r_lower = 10.0;
  env.params().get_value("torus_r_lower", r_lower);
  //this is the radius of maximum density
  double r_max = 14.0;
  env.params().get_value("torus_r_max", r_max);
  double spin = 0.999;
  env.params().get_value("bh_spin", spin);
  double temp = 0.001;
  env.params().get_value("torus_temp", temp);
  double Bp = 1.0;
  env.params().get_value("Bp", Bp);
  //some constants
  double E0= globalEmin(spin, r_max);
  double Lz = AngularMomentum(spin, r_max, E0);
  double Emax = energyMax(spin, r_lower, Lz);
  double max_density = torus_Density(r_max, M_PI/2, spin, E0, Emax, temp, Lz);

  // Prepare initial field 
  vector_field<Conf> *B, *D, *B0, *D0;
  env.get_data("B0", &B0);
  env.get_data("E0", &D0);
  env.get_data("Bdelta", &B);
  env.get_data("Edelta", &D);

  if (init_sane_torus_field(*B, grid, {spin, r_lower, r_max, E0, Emax, Lz, temp}, Bp)) {
    solver->assemble_total_fields();
  } else {
    initial_vacuum_wald_limited(*B0, *D0, grid, 0.0, 1000.0);
  }

//magnetic field loop
// exec_policy_dynamic<Conf>::launch(
//     [Bp, E0, Emax, Lz, temp, spin, max_density] LAMBDA(auto B, auto D, auto a) {
//       auto &grid = exec_policy_dynamic<Conf>::grid();
//       auto ext = grid.extent();
//       exec_policy_dynamic<Conf>::loop(
//           Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
//             auto pos = get_pos(idx, ext);
//             auto r = grid_ks_t<Conf>::radius(
//                 grid.template coord<0>(pos[0], false));
//             auto r_s =
//                 grid_ks_t<Conf>::radius(grid.template coord<0>(pos[0], true));
//             auto th =
//                 grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], false));
//             auto th_s =
//                 grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], true));
//             if (math::abs(th_s) < TINY){th_s = (th_s < 0.0f ? -1.0f : 1.0f) * 0.01 * grid.delta[1];}
//             Scalar prefactor =  Bp / max_density / math::sqrt( ksDetGamma(r_s,th_s,spin) );
//             Scalar eps = 1e-4;//come up with a better standard for this. 
//             Scalar rho = torus_Density(r_s, th_s, spin, E0,Emax, temp, Lz);
//             if(rho/max_density > 0.4){//cut off to avoid magnetization blow up 
//               Scalar dAdr = (torus_Density(r+eps,th_s,spin, E0,Emax, temp, Lz)-
//                           torus_Density(r-eps,th_s,spin, E0,Emax, temp, Lz))/(2.0 * eps);
//               Scalar dAdth = (torus_Density(r_s,th+eps,spin, E0,Emax, temp, Lz)-
//                             torus_Density(r_s,th-eps,spin, E0,Emax, temp, Lz))/(2.0 * eps);
                                      
//               B[0][idx] = prefactor * dAdth;
//               B[1][idx] = - prefactor * dAdr;
//               // B[2][idx] = - ksalpha(r_s, th_s, spin)/Delta(r_s,spin) * prefactor * dAdth;
//               B[2][idx] = 0.0;
//             }
//             else{
//               B[0][idx] = 0.0;
//               B[1][idx] = 0.0;
//               B[2][idx] = 0.0;
//             }
            
//             D[0][idx] = 0.0;
//             D[1][idx] = 0.0;
//             D[2][idx] = 0.0;
//           });
//       },
//       *B, *D, grid.a);
//   exec_policy_dynamic<Conf>::sync();

  ptc_injector_dynamic<Conf> ptc_inj(grid);
  // The initial torus is an electron-ion plasma rather than pairs. Slots are
  // still filled two at a time -- even slot electron, odd slot PtcType::ion --
  // so the torus starts charge neutral; the ion/electron mass ratio is the
  // "ion_mass" parameter. Secondaries from pair production remain e+/e- with
  // equal mass in either normalization.
  // NOTE: requires num_species = 3 in the config, because PtcType::ion == 2
  // and the ion charge deposit indexes Rho[sp] with no bounds check.
  ptc_inj.inject_e_i_plasma(
      // First function is the injection criterion for each cell. pos is an
      // index_t<Dim> object marking the cell in the grid. Returns true for
      // cells that inject and false for cells that do nothing.
      [spin,Lz,Emax,r_lower] LAMBDA(auto &pos, auto &grid, auto &ext) {
        auto r = grid_ks_t<Conf>::radius( grid.template coord<0>(pos[0], false));
        auto th = grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], false));
        if (r < r_lower) {return false;}
        if( Emin(r,th, spin, Lz) >=  Emax) {return false;}
        return true;
      },
      // Second function returns the number of particles injected in each cell.
      // This includes all species
      [ppc] LAMBDA(auto &pos, auto &grid, auto &ext) {
        return ppc;
      },
      // Third function is the momentum distribution of the injected particles.
      // Returns a vec_t<value_t, 3> object encoding the 3D momentum of this
      // particular particle
      [spin,Emax,temp,Lz] LAMBDA(auto &x_global, rand_state &state, PtcType type) {
        value_t r = grid_ks_t<Conf>::radius(x_global[0]);  
        value_t theta = grid_ks_t<Conf>::theta(x_global[1]); 
        return torus_momentum(r, theta, spin, Emax, temp, Lz, state);
      },
      // Fourth function is the particle weight, which can depend on the global
      // coordinate.
      [ppc,spin,Lz,E0,Emax,temp,set_max_density,max_density,r_lower] LAMBDA(auto &x_global, PtcType type) {
        value_t r = grid_ks_t<Conf>::radius(x_global[0]);
        value_t th = grid_ks_t<Conf>::theta(x_global[1]);
        if (r < r_lower) { return value_t(0.0); }
        if( Emin(r,th, spin, Lz)  >=   Emax) {return value_t(0.0);}
        value_t density= torus_Density(r, th, spin, E0, Emax, temp, Lz);
        value_t sqrt_gamma = Metric_KS::sqrt_gamma(spin, r, th);
        value_t w = set_max_density/max_density * (density * r * sqrt_gamma) / ppc;
        // if (density / max_density < 5e-3) {
        //   w = 0.0;
        // }
        return w; 
      });

  env.run();

  return 0;
}
