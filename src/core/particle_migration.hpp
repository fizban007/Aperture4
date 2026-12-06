#pragma once

#include "framework/config.h"

namespace Aperture {
// A corner packet is forwarded without reinterpretation. Encode its cell
// once, using the final owner's width, including for periodic wraparound.
template <class Conf, class G>
HD_INLINE uint32_t
migrated_cell(uint32_t cell, const G& grid, int zone) {
  auto ext = grid.extent();
  auto idx = Conf::idx(cell, ext);
  int dx = zone % 3 - 1;
  int dy = (zone / 3) % 3 - 1;
  if constexpr (Conf::dim == 2) {
    if (dx && grid.radial_frame_width) {
      auto pos = get_pos(idx, ext);
      int width = grid.radial_neighbor_width[dx > 0];
      pos[0] += dx < 0 ? width : -int(grid.N[0]);
      pos[1] -= dy * int(grid.N[1]);
      ext[0] = width + 2 * grid.guard[0];
      ext.get_strides();
      return Conf::idx(pos, ext).linear;
    }
  }
  // Uniform layout (and a polar-only crossing) uses the original index shifts.
  if constexpr (Conf::dim == 3)
    return idx.dec_z((zone / 9 - 1) * int(grid.N[2]))
        .dec_y(dy * int(grid.N[1]))
        .dec_x(dx * int(grid.N[0]))
        .linear;
  if constexpr (Conf::dim == 2)
    return idx.dec_y(dy * int(grid.N[1])).dec_x(dx * int(grid.N[0])).linear;
  return idx.dec_x(dx * int(grid.N[0])).linear;
}
}  // namespace Aperture
