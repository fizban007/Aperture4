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

#include "buffer.hpp"
#include "core/gpu_translation_layer.h"
#include "core/gpu_error_check.h"

#include <algorithm>
#include "utils/kernel_helper.hpp"
#include "utils/range.hpp"

namespace Aperture {

template <typename T>
void ptr_assign_async(T* dst, size_t count, const T& value, gpuStream_t stream) {
  if (!count) return;
  // Includes positive zero and integer -1. Inspect the representation so
  // negative floating zero and NaN payloads retain their exact bit patterns.
  const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
  if (std::all_of(bytes + 1, bytes + sizeof(T),
                  [&](unsigned char b) { return b == bytes[0]; })) {
    GpuSafeCall(gpuMemsetAsync(dst, bytes[0], count * sizeof(T), stream));
  } else {
    kernel_exec_policy policy;
    policy.set_stream(stream);
    kernel_launch(policy, [count, value] __device__(T* dst) {
      for (auto n : grid_stride_range(size_t(0), count)) dst[n] = value;
    }, dst);
  }
}

template <typename T>
void ptr_assign(exec_tags::device, T* array, size_t start, size_t end, const T& value) {
  if (end <= start) return;
  ptr_assign_async(array + start, end - start, value, 0);
  GpuSafeCall(gpuStreamSynchronize(0));
}

template <typename T>
void ptr_copy(exec_tags::device, T* src, T* dst, size_t num, size_t src_pos, size_t dst_pos) {
  if (!num || src + src_pos == dst + dst_pos) return;
  GpuSafeCall(gpuMemcpyAsync(dst + dst_pos, src + src_pos, num * sizeof(T),
                             gpuMemcpyDeviceToDevice, 0));
  GpuSafeCall(gpuStreamSynchronize(0));
}

template void ptr_assign_async(int*, size_t, const int&, gpuStream_t);
template void ptr_assign(exec_tags::device, int*, size_t, size_t, const int&);
template void ptr_assign_async(long*, size_t, const long&, gpuStream_t);
template void ptr_assign(exec_tags::device, long*, size_t, size_t, const long&);
template void ptr_assign_async(uint32_t*, size_t, const uint32_t&, gpuStream_t);
template void ptr_assign(exec_tags::device, uint32_t*, size_t, size_t, const uint32_t&);
template void ptr_assign_async(uint64_t*, size_t, const uint64_t&, gpuStream_t);
template void ptr_assign(exec_tags::device, uint64_t*, size_t, size_t, const uint64_t&);
template void ptr_assign_async(float*, size_t, const float&, gpuStream_t);
template void ptr_assign(exec_tags::device, float*, size_t, size_t, const float&);
template void ptr_assign_async(double*, size_t, const double&, gpuStream_t);
template void ptr_assign(exec_tags::device, double*, size_t, size_t, const double&);

template void ptr_copy(exec_tags::device, int*, int*, size_t, size_t, size_t);
template void ptr_copy(exec_tags::device, long*, long*, size_t, size_t, size_t);
template void ptr_copy(exec_tags::device, uint32_t*, uint32_t*, size_t, size_t, size_t);
template void ptr_copy(exec_tags::device, uint64_t*, uint64_t*, size_t, size_t, size_t);
template void ptr_copy(exec_tags::device, float*, float*, size_t, size_t, size_t);
template void ptr_copy(exec_tags::device, double*, double*, size_t, size_t, size_t);

}
