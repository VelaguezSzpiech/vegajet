import subprocess,re
def show(p): return subprocess.check_output(['git','show','846d7b9:'+p],text=True)
K='ops/kernels/m5n/'
a=show(K+'vj_m5n_attn.hip'); i=a.index('// LayerNorm (dim=3072) + fused Q8 quant'); j=a.index('extern "C" __global__ __launch_bounds__(64)\nvoid vj_m5n_kv_append')
m=show(K+'vj_m5n_moe.hip'); p=m.index('// Same router top-10, summing 4 deterministic'); q=m.index('// Group (token, expert) pairs into items')
open(K+'vj_m5n_prefill_attn_moe.hip','w').write('''// SPDX-License-Identifier: AGPL-3.0-only
// Prefill-only (M >= 5) relatives of the kernels in vj_m5n_attn.hip and vj_m5n_moe.hip. They live in their own code object
// so that the decode code objects stay exactly as they are.
#include "vj_m5n_attn_body.hiph"

'''+a[i:j]+m[p:q].rstrip()+'\n')
g=show(K+'vj_m5n_glue.hip'); r=g.index('// Batched embed: grid')
open(K+'vj_m5n_prefill_glue.hip','w').write('''// SPDX-License-Identifier: AGPL-3.0-only
// Prefill-only (M >= 5) relatives of the kernels in vj_m5n_glue.hip, in their own code object.
#include <hip/hip_runtime.h>

#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"
#include "ops/kernels/m5n/m5n_dev.hiph"

using namespace vegajet::m5n;

'''+g[r:])
w=show('ops/kernels/vj_wave_reduce.hiph'); s=w.index('// Fast 8-lane row sum'); t=w.index('template <uint32_t O, uint32_t N, uint32_t Done>')
o=subprocess.check_output(['git','show','m5n/wins:ops/kernels/vj_wave_reduce.hiph'],text=True)
k=o.index('template <uint32_t O, uint32_t N, uint32_t Done>')
open('ops/kernels/vj_wave_reduce.hiph','w').write(o[:k]+w[s:t]+o[k:])
b=open('tools/m5n/build_engine.sh').read()
b=re.sub(r'<<<<<<< HEAD\n.*?>>>>>>> 846d7b9\n','''# JOBS: compiler processes (default 4, the site limit; use 2 while a GPU job runs).
printf '%s\\\\n' ops/kernels/vj_gemv_q8_fused ops/kernels/vj_m5n_gdp ops/kernels/m5n/vj_m5n_moe \\\\
    ops/kernels/m5n/vj_m5n_attn ops/kernels/m5n/vj_m5n_glue ops/kernels/m5n/vj_m5n_set \\\\
    ops/kernels/m5n/vj_m5n_stage1 ops/kernels/m5n/vj_m5n_stage2 ops/kernels/m5n/vj_m5n_ar_mix ops/kernels/m5n/vj_m5n_overlap \\\\
    ops/kernels/m5n/vj_m5n_set4 ops/kernels/m5n/vj_m5n_attn_down ops/kernels/m5n/vj_m5n_multi ops/kernels/m5n/vj_m5n_mtp \\\\
    ops/kernels/m5n/vj_m5n_gemm_q8 ops/kernels/m5n/vj_m5n_gdp_prefill ops/kernels/m5n/vj_m5n_ar_prefill \\\\
    ops/kernels/m5n/vj_m5n_moe_prefill ops/kernels/m5n/vj_m5n_attn_prefill ops/kernels/m5n/vj_m5n_prefill_attn_moe \\\\
    ops/kernels/m5n/vj_m5n_prefill_glue | xargs -P "${JOBS:-4}" -I{} sh -ec '
''',b,flags=re.S)
open('tools/m5n/build_engine.sh','w').write(b)
