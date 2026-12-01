# SPDX-License-Identifier: AGPL-3.0-only
# vj_cwsr_probe: forces a KFD queue preemption (CWSR save/restore) under load to reproduce the 2026-12-01
# SQC instruction-fetch faults at the trap-handler reservation. Device tool: gfx906 build only.
if(NOT VEGAJET_CPU_ONLY)
  add_executable(vj_cwsr_probe tools/vj_cwsr_probe.cpp)
  target_include_directories(vj_cwsr_probe PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
  target_compile_options(vj_cwsr_probe PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(vj_cwsr_probe PRIVATE vegajet_core Threads::Threads)
endif()
