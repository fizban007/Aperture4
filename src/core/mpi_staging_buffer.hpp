#pragma once

#include "core/gpu_error_check.h"
#include "core/gpu_translation_layer.h"
#include <cstddef>
#include <memory>

namespace Aperture {

// Scratch space for an MPI packet. The caller finishes outstanding requests
// before growing it and fills the new packet before sending.
template <typename T>
class mpi_staging_buffer {
  struct deleter {
    void operator()(T* ptr) const {
#ifdef GPU_ENABLED
      GpuSafeCall(gpuFreeHost(ptr));
#else
      delete[] ptr;
#endif
    }
  };

 public:
  T* data() const { return storage_.get(); }

  void reserve(std::size_t count) {
    if (count <= capacity_) return;
    storage_.reset();
    capacity_ = 0;
#ifdef GPU_ENABLED
    void* ptr = nullptr;
    GpuSafeCall(gpuMallocHost(&ptr, count * sizeof(T)));
    storage_.reset(static_cast<T*>(ptr));
#else
    storage_.reset(new T[count]);
#endif
    capacity_ = count;
  }

 private:
  std::unique_ptr<T[], deleter> storage_;
  std::size_t capacity_ = 0;
};

}  // namespace Aperture
