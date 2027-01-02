// Kernels of test_values.py: sign flags, local atomics that return the old value, groups that wait for each other
#include <hip/hip_runtime.h>
#define K extern "C" __global__
// out[n][lane]: one result per form
#define PUT(n) o[(n) * 64 + t] = r;
K void flags(const unsigned* a, const unsigned* b, unsigned* o) { const unsigned t = threadIdx.x; unsigned x = a[t], y = b[t], r; unsigned long long m = 0x5555555555555555ull;
  asm volatile("v_cndmask_b32_e64 %0, -%1, |%2|, %3" : "=v"(r) : "v"(x), "v"(y), "s"(m)); PUT(0)
  asm volatile("v_cndmask_b32_e64 %0, %1, -|%2|, %3" : "=v"(r) : "v"(x), "v"(y), "s"(m)); PUT(1)
  asm volatile("v_cvt_f32_f16_e64 %0, -|%1|" : "=v"(r) : "v"(x)); PUT(2)
  asm volatile("v_max_f32_e64 %0, -%1, |%2|" : "=v"(r) : "v"(x), "v"(y)); PUT(3)
  asm volatile("v_fma_mix_f32 %0, -%1, |%2|, 1.0 op_sel_hi:[0,0,0] clamp" : "=v"(r) : "v"(x), "v"(y)); PUT(4)
  asm volatile("v_sub_u32_e64 %0, %1, %2 clamp" : "=v"(r) : "v"(x), "v"(y)); PUT(5)
  asm volatile("v_subrev_u32_e64 %0, %1, %2 clamp" : "=v"(r) : "v"(x), "v"(y)); PUT(6)
  asm volatile("v_add_u32_e64 %0, %1, %2 clamp" : "=v"(r) : "v"(x), "v"(y)); PUT(7)
  r = 7u; asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf" : "+v"(r) : "v"(x)); PUT(8)
  r = 7u; asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0" : "+v"(r) : "v"(x)); PUT(9)
  r = 7u; asm volatile("v_mov_b32_dpp %0, %1 row_bcast:31 row_mask:0xc bank_mask:0xf" : "+v"(r) : "v"(x)); PUT(10)
  r = 7u; asm volatile("v_add_u32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0x5 bank_mask:0x3" : "+v"(r) : "v"(x), "v"(y)); PUT(11) }
K void rtn(const unsigned* a, const unsigned* b, unsigned* o) { __shared__ unsigned l[64]; const unsigned t = threadIdx.x; unsigned r, at = t * 4u, x = b[t], z = a[t] ^ 5u; int n = 0;
#define ONE(op) l[t] = a[t]; __syncthreads(); asm volatile(op " %0, %1, %2\n s_waitcnt lgkmcnt(0)" : "=&v"(r) : "v"(at), "v"(x) : "memory"); PUT(n) ++n; __syncthreads(); r = l[t]; PUT(n) ++n;
  ONE("ds_add_rtn_u32") ONE("ds_sub_rtn_u32") ONE("ds_rsub_rtn_u32") ONE("ds_inc_rtn_u32") ONE("ds_dec_rtn_u32") ONE("ds_min_rtn_i32") ONE("ds_max_rtn_i32") ONE("ds_min_rtn_u32") ONE("ds_max_rtn_u32") ONE("ds_and_rtn_b32") ONE("ds_or_rtn_b32") ONE("ds_xor_rtn_b32") ONE("ds_wrxchg_rtn_b32") ONE("ds_min_rtn_f32") ONE("ds_max_rtn_f32") ONE("ds_add_rtn_f32")
  const unsigned c = t & 1u ? a[t] : 1u; l[t] = a[t]; __syncthreads(); asm volatile("ds_cmpst_rtn_b32 %0, %1, %2, %3\n s_waitcnt lgkmcnt(0)" : "=&v"(r) : "v"(at), "v"(c), "v"(x) : "memory"); PUT(n) ++n; __syncthreads(); r = l[t]; PUT(n) ++n;
  l[t] = a[t]; __syncthreads(); asm volatile("ds_mskor_rtn_b32 %0, %1, %2, %3\n s_waitcnt lgkmcnt(0)" : "=&v"(r) : "v"(at), "v"(x), "v"(z) : "memory"); PUT(n) ++n; __syncthreads(); r = l[t]; PUT(n) ++n;
  l[0] = 100u; __syncthreads(); unsigned one = 1u, zero = 0u; asm volatile("ds_add_rtn_u32 %0, %1, %2\n s_waitcnt lgkmcnt(0)" : "=&v"(r) : "v"(zero), "v"(one) : "memory"); PUT(n) ++n; __syncthreads(); r = l[0]; PUT(n) ++n;
  l[t] = a[t]; __syncthreads(); r = 0xabcd1234u; asm volatile("ds_read_u8_d16_hi %0, %1 offset:1\n s_waitcnt lgkmcnt(0)" : "+v"(r) : "v"(at)); PUT(n) ++n; asm volatile("ds_write_b16_d16_hi %0, %1\n" :: "v"(at), "v"(x) : "memory"); __syncthreads(); r = l[t]; PUT(n) ++n; }
// every group adds one and waits until `want` have come: works only when all of them are on the card at once
K void meet(unsigned* count, unsigned* o, unsigned want) { const unsigned t = threadIdx.x; if (t == 0) { atomicAdd(count, 1u); unsigned spin = 0, s; do { asm volatile("global_load_dword %0, %1, off glc\n s_waitcnt vmcnt(0)" : "=&v"(s) : "v"(count) : "memory"); ++spin; } while (s < want && spin < 4000000000u); } __syncthreads(); o[blockIdx.x * 128u + t] = blockIdx.x + 1u; }

// Loads whose value arrives late. late_bad is the page fault of 2026-12-25 11:01: the address of the second load is built in registers that the first one still has to fill.
#define LATE(name, BODY) K void name(const unsigned* a, unsigned* o) { const unsigned long long q = (unsigned long long)(a + threadIdx.x); const unsigned lo = (unsigned)q, hi = (unsigned)(q >> 32); unsigned r = 0; \
  asm volatile("v_mov_b32 v18, %1\n v_mov_b32 v19, %2\n " BODY : "+&v"(r) : "v"(lo), "v"(hi) : "v18", "v19", "v20", "v21", "memory"); o[threadIdx.x] = r; }
LATE(late_bad, "global_load_dwordx2 v[20:21], v[18:19], off\n v_mov_b32 v20, v18\n v_mov_b32 v21, v19\n global_load_dword %0, v[20:21], off\n s_waitcnt vmcnt(0)")
LATE(late_read, "global_load_dword v20, v[18:19], off\n v_mov_b32 %0, v20\n s_waitcnt vmcnt(0)")
LATE(late_count, "global_load_dword v20, v[18:19], off\n global_load_dword v21, v[18:19], off\n s_waitcnt vmcnt(1)\n v_mov_b32 %0, v21\n s_waitcnt vmcnt(0)")
LATE(late_ok, "global_load_dword v20, v[18:19], off\n global_load_dword v21, v[18:19], off\n s_waitcnt vmcnt(1)\n v_mov_b32 %0, v20\n s_waitcnt vmcnt(0)\n v_mov_b32 v21, v20")
LATE(late_twice, "global_load_dword %0, v[18:19], off\n global_load_dword %0, v[18:19], off\n s_waitcnt vmcnt(0)")
// exponent, mantissa and class of 32 and 64 bit numbers, compiled for groups of 64
extern "C" __global__ __launch_bounds__(64) void parts(const double* a, unsigned* o) { const unsigned t = threadIdx.x; const double d = a[t]; const float f = float(d); double m; float n; int e, g; unsigned long long c, k;
    asm("v_frexp_exp_i32_f64_e32 %0, %4\n v_frexp_mant_f64_e32 %1, %4\n v_frexp_exp_i32_f32_e32 %2, %5\n v_frexp_mant_f32_e32 %3, %5\n" : "=&v"(e), "=&v"(m), "=&v"(g), "=&v"(n) : "v"(d), "v"(f));
    asm("v_cmp_class_f64_e64 %0, %2, %3\n v_cmp_class_f64_e64 %1, %2, %4\n" : "=&s"(c), "=&s"(k) : "v"(d), "v"(0x260u), "v"(0x003u));
    __builtin_memcpy(o + t * 8, &m, 8); o[t * 8 + 2] = e; o[t * 8 + 3] = g; __builtin_memcpy(o + t * 8 + 4, &n, 4); o[t * 8 + 5] = c >> t & 1; o[t * 8 + 6] = k >> t & 1; o[t * 8 + 7] = 0; }
