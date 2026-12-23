// SPDX-License-Identifier: AGPL-3.0-only
// The shim of m5n_gate_emu plus what whole kernels need: kernel arguments by segment pointer and the exchange's builtins.
#pragma once
#include "../../m5n_gate_emu/hip/hip_runtime.h"
namespace emu { inline const void* g_kernarg; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
#define __builtin_amdgcn_kernarg_segment_ptr() ((const __attribute__((address_space(4))) void*)::emu::g_kernarg)
#define __builtin_amdgcn_readfirstlane(v) (v)
#define __builtin_amdgcn_s_memrealtime() 0ull
#define __builtin_amdgcn_s_sleep(n) ((void)0)
#define __threadfence_system() ((void)0)
#define __popc(v) uint32_t(__builtin_popcount(v))
inline uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
#define amdgpu_num_vgpr(n) unused
