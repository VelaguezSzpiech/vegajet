#pragma once
#include <immintrin.h>
struct emu_half { unsigned short v; };
static inline emu_half __ushort_as_half(unsigned short v) { return {v}; }
static inline float __half2float(emu_half h) { return _cvtsh_ss(h.v); }
