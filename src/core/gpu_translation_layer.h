/*
 * Copyright (c) 2022 Alex Chen.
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

#pragma once

#if (defined(HIP_ENABLED) && defined(__HIPCC__)) || \
    (defined(CUDA_ENABLED) && defined(__CUDACC__))
#define HOST_DEVICE __host__ __device__
#define HD_INLINE __host__ __device__ __forceinline__
#define LAMBDA __device__
#else
#define HOST_DEVICE
#define HD_INLINE inline
#define LAMBDA
#endif

#if defined(CUDA_ENABLED) || defined(HIP_ENABLED)
#define GPU_ENABLED
#include <cstdlib>
#if defined(HIP_ENABLED)
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

// #define FORCE_INLINE [[clang::always_inline]]

using gpuError_t = hipError_t;
using gpuStream_t = hipStream_t;
using gpuDeviceProp_t = hipDeviceProp_t;
using gpuFuncAttributes = hipFuncAttributes;

#define gpuSuccess hipSuccess
#define gpuDeviceSynchronize() hipDeviceSynchronize()
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuMemsetAsync hipMemsetAsync
#define gpuGetLastError() hipGetLastError()
#define gpuGetErrorString(err) hipGetErrorString(err)
#define gpuGetDevice(devId) hipGetDevice(devId)
#define gpuGetDeviceProperties(prop, id) hipGetDeviceProperties(prop, id)
#define gpuFuncGetAttributes(attrib, f) hipFuncGetAttributes(attrib, f)
#define gpuGetDeviceCount(num) hipGetDeviceCount(num)
#define gpuSetDevice(id) hipSetDevice(id)

// Memory management Functions
#define gpuMalloc(ptr, size) hipMalloc(ptr, size)
#define gpuMallocManaged(ptr, size) hipMallocManaged(ptr, size)
#define gpuFree(ptr) hipFree(ptr)
#define gpuMallocHost(ptr, size) hipHostMalloc(ptr, size)
#define gpuFreeHost(ptr) hipHostFree(ptr)
#define gpuMemcpy(dst, src, size, kind) hipMemcpy(dst, src, size, kind)
#define gpuMemcpyAsync(dst, src, size, kind, stream) \
  hipMemcpyAsync(dst, src, size, kind, stream)
#define gpuMemcpyToSymbol(dst, src, size) hipMemcpyToSymbol(dst, src, size)
#define gpuMemGetInfo(free, total) hipMemGetInfo(free, total)

#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice

#elif defined(CUDA_ENABLED)
#include <cuda_runtime.h>

// #define FORCE_INLINE __forceinline__

using gpuError_t = cudaError;
using gpuStream_t = cudaStream_t;
using gpuDeviceProp_t = cudaDeviceProp;
using gpuFuncAttributes = cudaFuncAttributes;

#define gpuSuccess cudaSuccess
#define gpuDeviceSynchronize() cudaDeviceSynchronize()
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuMemsetAsync cudaMemsetAsync
#define gpuGetLastError() cudaGetLastError()
#define gpuGetErrorString(err) cudaGetErrorString(err)
#define gpuGetDevice(devId) cudaGetDevice(devId)
#define gpuGetDeviceProperties(prop, id) cudaGetDeviceProperties(prop, id)
#define gpuFuncGetAttributes(attrib, f) cudaFuncGetAttributes(attrib, f)
#define gpuGetDeviceCount(num) cudaGetDeviceCount(num)
#define gpuSetDevice(id) cudaSetDevice(id)

// Memory management Functions
#define gpuMalloc(ptr, size) cudaMalloc(ptr, size)
#define gpuMallocManaged(ptr, size) cudaMallocManaged(ptr, size)
#define gpuFree(ptr) cudaFree(ptr)
#define gpuMallocHost(ptr, size) cudaMallocHost(ptr, size)
#define gpuFreeHost(ptr) cudaFreeHost(ptr)
#define gpuMemcpy(dst, src, size, kind) cudaMemcpy(dst, src, size, kind)
#define gpuMemcpyAsync(dst, src, size, kind, stream) \
  cudaMemcpyAsync(dst, src, size, kind, stream)
#define gpuMemcpyToSymbol(dst, src, size) cudaMemcpyToSymbol(dst, src, size)
#define gpuMemGetInfo(free, total) cudaMemGetInfo(free, total)

#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice

#endif
#endif

