#pragma once

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define DUORT_HAS_NVTX 1
#endif
#endif

#ifndef DUORT_HAS_NVTX
#define DUORT_HAS_NVTX 0
#endif

namespace duort {

class ScopedNvtxRange {
 public:
  explicit ScopedNvtxRange(const char* name) noexcept {
#if DUORT_HAS_NVTX
    nvtxRangePushA(name);
#else
    (void)name;
#endif
  }

  ~ScopedNvtxRange() noexcept {
#if DUORT_HAS_NVTX
    nvtxRangePop();
#endif
  }

  ScopedNvtxRange(const ScopedNvtxRange&) = delete;
  ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;
};

}  // namespace duort

#define DUORT_NVTX_CONCAT_INNER(a, b) a##b
#define DUORT_NVTX_CONCAT(a, b) DUORT_NVTX_CONCAT_INNER(a, b)
#define DUORT_NVTX_RANGE(name) ::duort::ScopedNvtxRange DUORT_NVTX_CONCAT(_duort_nvtx_, __COUNTER__)(name)
