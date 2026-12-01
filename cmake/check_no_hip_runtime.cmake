# SPDX-License-Identifier: AGPL-3.0-only
# Fails the vj208_offload_bench build when the binary links a GPU runtime other than
# VegaJet's own KFD runtime. Input: VJ208_DYN, the `readelf -d` dump of the binary.
if(NOT DEFINED VJ208_DYN OR NOT EXISTS "${VJ208_DYN}")
  message(FATAL_ERROR "check_no_hip_runtime: missing dynamic-section dump (VJ208_DYN=${VJ208_DYN})")
endif()
file(READ "${VJ208_DYN}" dyn)
foreach(lib amdhip64 hip amdsmi drm_amdgpu opencl ROCm)
  if(dyn MATCHES "(NEEDED|SONAME)[^\n]*lib${lib}[^\n]*")
    message(FATAL_ERROR "vj208_offload_bench links a HIP/ROCm runtime (lib${lib}); it must use core/kfd_device.hpp only")
  endif()
endforeach()
