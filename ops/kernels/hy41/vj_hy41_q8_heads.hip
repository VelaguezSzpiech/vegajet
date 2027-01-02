// SPDX-License-Identifier: AGPL-3.0-only
// One token, 256 threads per group; same ABI as plain absorb and values.
#include "ops/kernels/hy41/vj_hy41_q8_role.hiph"
using namespace vegajet::hy41;
#define HY_HEAD_FN extern "C" __global__ __launch_bounds__(256,1) __attribute__((amdgpu_num_vgpr(48))) void
HY_HEAD_FN vj_hy41_q8_k8(AbsorbKA a) { q8role::absorb<8,8>(a,blockIdx.x); }
HY_HEAD_FN vj_hy41_q8_k16(AbsorbKA a) { q8role::absorb<16,4>(a,blockIdx.x); }
HY_HEAD_FN vj_hy41_q8_v8(ValuesKA a) { q8role::values<8>(a,blockIdx.x); }
HY_HEAD_FN vj_hy41_q8_v16(ValuesKA a) { q8role::values<16>(a,blockIdx.x); }
#undef HY_HEAD_FN
