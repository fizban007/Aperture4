// Tile-integrated orthonormal moments. Include every live particle, even when
// its fine owner lies across the field cut. Sum overlapping tiles in analysis.
void
write_profile(Coupling& c, const std::string& path) {
  constexpr int sx = 4, sy = 8, nf = 16, stride = nf + 2 * 14;
  const int begin = c.g.start / sx, nx = (c.g.stop + sx - 1) / sx - begin;
  const int nt = c.g.nt, ny = (nt + sy - 1) / sy, lo = c.g.left, hi = c.g.right,
            base = c.g.start;
  const double dx = c.g.dx, dy = M_PI / nt, lower = c.g.lower;
  buffer<double> bins(size_t(nx) * ny * stride, Exec::tmp_mem_type());
  bins.assign(Exec::exec_tag{}, 0.);
  auto ptr = bins.data();
  auto ext = c.grid.extent();
  c.solver.compute_divs_e_b();
  Exec::launch(
      [=] LAMBDA(auto b, auto d, auto q, auto gd, auto gb, auto area) {
        Exec::loop(0, (hi - lo) * nt, [&] LAMBDA(int n) {
          int i = lo + n % (hi - lo), j = n / (hi - lo), global = i + base - 2;
          auto idx = Conf::idx(index_t<2>(i, j + 2), ext);
          double* row = ptr + stride * ((j / sy) * nx + global / sx - begin);
          double r = exp(lower + (global + .5) * dx), th = (j + .5) * dy;
          using M = Metric_KS::spatial<double>;
          double sn = sin(th), co = cos(th), gr = M::g_11(spin, r, sn, co),
                 gt = M::g_22(spin, r, sn, co);
          double gp = M::g_33(spin, r, sn, co), gx = M::g_13(spin, r, sn, co);
          double a = sqrt(gr - gx * gx / gp), bb = sqrt(gt), cc = sqrt(gp);
          // B is face centered. D is edge centered (Dphi is on a 2D vertex).
          double br = .5 * (b[0][idx] + b[0][idx.inc_x()]),
                 bt = .5 * (b[1][idx] + b[1][idx.inc_y()]), bp = b[2][idx];
          double dr = .5 * (d[0][idx] + d[0][idx.inc_y()]),
                 dt = .5 * (d[1][idx] + d[1][idx.inc_x()]);
          double dp = .25 * (d[2][idx] + d[2][idx.inc_x()] + d[2][idx.inc_y()] +
                             d[2][idx.inc_x().inc_y()]);
          double B[3] = {a * br, bb * bt, cc * bp + gx * br / cc},
                 D[3] = {a * dr, bb * dt, cc * dp + gx * dr / cc};
          double vol = 2 * M_PI * area.Ab[2][idx], charge = q[idx],
                 G = double(gd[idx]) - charge;
          double v[nf] = {1.,
                          .5 * (B[0] * B[0] + B[1] * B[1]),
                          .5 * B[2] * B[2],
                          -B[0] * B[2],
                          B[0],
                          B[1],
                          B[2],
                          D[0],
                          D[1],
                          D[2],
                          G * G,
                          double(gb[idx]) * gb[idx],
                          charge * charge,
                          0.,
                          0.,
                          0.};
          for (int k = 0; k < 13; ++k) atomic_add(row + k, v[k] * vol);
          // Flux on the radial face, uniformly averaged over contributing
          // columns.
          atomic_add(row + 13,
                     M_PI * fabs(double(b[0][idx])) * area.Ab[0][idx] / sx);
          int horizon =
              int(floor((log(1 + sqrt(1 - spin * spin)) - lower) / dx + .5));
          if (global == horizon)
            atomic_add(row + 14,
                       M_PI * fabs(double(b[0][idx])) * area.Ab[0][idx]);
        });
      },
      c.B, c.D, c.rho, data<scalar_field<Conf>>("divE"),
      data<scalar_field<Conf>>("divB"), c.grid.get_grid_ptrs());
  auto occupied = c.pt.number();
  const T half = T(.5 * c.g.h * c.g.ratio);
  Exec::launch(
      [=] LAMBDA(auto pt, auto d, auto b) {
        const auto& grid = Exec::grid();
        Exec::loop(size_t(0), occupied, [&] LAMBDA(auto n) {
          if (pt.cell[n] == empty_cell) return;
          auto ctx = read_slot(pt, n);
          auto idx = Conf::idx(ctx.cell, ext);
          auto pos = get_pos(idx, ext);
          int global = base + pos[0] - 2, j = pos[1] - 2;
          if (global < base || global >= base + int(ext[0]) - 4 || j < 0 ||
              j >= nt)
            return;
          auto x = grid.coord_global(pos, ctx.x);
          x[0] = Policy::x1(x[0]);
          x[1] = Policy::x2(x[1]);
          bool ion = ctx.sp == int(PtcType::ion);
          gather<ks_linear_gather_2d>(ctx, idx, ext, d, b);
          gr_ks_boris_update<T, true>(T(spin), x, ctx.p, ctx.gamma, ctx.B,
                                      ctx.E, half, ion ? T(1) : T(-8));
          using M = Metric_KS::spatial<double>;
          double r = x[0], sn = sin(double(x[1])), co = cos(double(x[1]));
          double gr = M::g_11(spin, r, sn, co), gt = M::g_22(spin, r, sn, co),
                 gp = M::g_33(spin, r, sn, co), gx = M::g_13(spin, r, sn, co);
          double a = sqrt(gr - gx * gx / gp);
          double u[4] = {0., (ctx.p[0] - gx / gp * ctx.p[2]) / a,
                         ctx.p[1] / sqrt(gt), ctx.p[2] / sqrt(gp)};
          u[0] = sqrt(1 + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]);
          double w = 2 * M_PI * dx * dy * double(pt.weight[n]), w0 = w / u[0];
          double* row = ptr + stride * ((j / sy) * nx + global / sx - begin);
          double ur = M::alpha(spin, r, sn, co) * u[1] / (a * u[0]) -
                      M::beta1(spin, r, sn, co);
          atomic_add(row + 15, -w * (ion ? 1. : .125) * ur);
          row += nf + (ion ? 14 : 0);
          for (int k = 0; k < 4; ++k) atomic_add(row + k, w0 * u[k]);
          int k = 4;
          for (int l = 0; l < 4; ++l)
            for (int m = l; m < 4; ++m) atomic_add(row + k++, w0 * u[l] * u[m]);
        });
      },
      c.pt, c.D, c.B);
  auto vals = host_values(bins, bins.size());
  std::ofstream f(path, std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  const int32_t head[] = {begin, nx, ny, stride};
  f.write(reinterpret_cast<const char*>(head), sizeof(head));
  f.write(reinterpret_cast<const char*>(vals.data()),
          vals.size() * sizeof(double));
}
