from pathlib import Path
import os
C=Path(os.environ['S'])/'ops/kernels/m5n'
s=Path('../int8/vj_m5n_row_mix_i8.hip').read_text()
s=s[s.index('// Full wave64.'):s.index('extern "C"')]
codec=Path('../int8/row_codec.hpp').read_text()
math=codec[codec.index('ROW_FN float peak'):codec.index('\n}\n#undef')].replace('ROW_FN','ROW_FN')
codec=codec[:codec.index('namespace row8')] + '''namespace vegajet::m5n::row8 {
template <unsigned N> struct Layout {
    static_assert(N==1024 || N==256);
    static constexpr unsigned threads=N, width=3*N, stride=8*N, scale_offset=width, flag_offset=2*width;
    static_assert(scale_offset+4<=flag_offset && flag_offset+4<=stride);
};
''' +math+'\n} // namespace vegajet::m5n::row8\n#undef ROW_FN\n'
(C/'vj_m5n_row_codec.hpp').write_text(codec)
head='''// SPDX-License-Identifier: AGPL-3.0-only
// One signed byte per element and one FP32 scale per sender and row.
// Keep the full-width epoch and the system-scope publication protocol.
#pragma once
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_row_codec.hpp"
namespace vegajet::m5n::row8 {
template <unsigned N> struct Exchange {
    using L = Layout<N>;
    static constexpr unsigned waves_per_row=N/64;
'''
s=s.replace('row8::threads','N').replace('row8::scale_offset','L::scale_offset').replace('row8::flag_offset','L::flag_offset').replace('row8::stride','L::stride')
s=s.replace('waves[16]','waves[waves_per_row]').replace('waves[i&15]', 'waves[i&(waves_per_row-1)]')
s=s.replace('    m=fold16(m);','    if constexpr(N==1024) m=fold16(m); else m=fold<1>(fold<2>(m));').replace('Each 16-lane subgroup','Each subgroup')
s=s.replace('    const unsigned i = threadIdx.x, at', '    const unsigned i = threadIdx.x, at')
(C/'vj_m5n_row_i8.hiph').write_text(head+s+'};\n} // namespace vegajet::m5n::row8\n')
f=C/'vj_m5n_compact.hip'
s=f.read_text()
if 'row8::Exchange' not in s:
 s=s.replace('#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"','''#ifdef M5N_INT8_ROWS
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
#else
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
#endif''')
 x='    if (!row_fp16::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;'
 s=s.replace(x, '#ifdef M5N_INT8_ROWS\n'+x.replace('row_fp16::','row8::Exchange<1024>::')+'\n#else\n'+x+'\n#endif')
 f.write_text(s)
f=C/'vj_m5n_row_mix.hip'
s=f.read_text()
if 'row8::Exchange' not in s:
 s=s.replace('#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"','''#ifdef M5N_INT8_ROWS
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
#define VJ_ROW_KERNEL vj_m5n_row_mix_i8
#else
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
#define VJ_ROW_KERNEL vj_m5n_row_mix
#endif''')
 s=s.replace('void vj_m5n_row_mix(', 'void VJ_ROW_KERNEL(')
 x='    if (!row_fp16::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;'
 s=s.replace(x,'#ifdef M5N_INT8_ROWS\n'+x.replace('row_fp16::','row8::Exchange<1024>::')+'\n#else\n'+x+'\n#endif')
 f.write_text(s)
f=C/'vj_m5n_overlap_m_body.hiph'
s=f.read_text()
if 'M5N_INT8_LATENT' not in s:
 x='    __shared__ union { fastm::SetLds<MM> gemv; float sq[12]; } lds;'
 s=s.replace(x,'#ifdef M5N_INT8_LATENT\n    __shared__ struct { float sq[12]; } lds;\n#else\n'+x+'\n#endif',1)
 x='    if (t >= m) return fastm::seg_wg<MM>(up, t - m, k->rg, m, lds.gemv);'
 s=s.replace(x,'#ifdef M5N_INT8_LATENT\n    if (t >= m) return;\n#else\n'+x+'\n#endif',1)
 x='    if (!ar_cells<E>(ar, t, v)) return;'
 s=s.replace(x,'#ifdef M5N_INT8_LATENT\n    if (!row8::Exchange<256>::fetch(ar, t, v)) return;\n#else\n'+x+'\n#endif',1)
 f.write_text(s)
(C/'vj_m5n_latent_i8.hip').write_text('''// SPDX-License-Identifier: AGPL-3.0-only
// Packed verification dispatches exactly M reduction groups. The shared
// FFN product is launched separately and retains the original Q8 kernel.
#define M5N_INT8_LATENT
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
static_assert(sizeof(vegajet::m5n::UpLatFastKA) == 320 && m5n::kLatent == 768);
extern "C" __global__ __launch_bounds__(256)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_latent_i8(const vegajet::m5n::UpLatFastKA) {
    up_lat_fast<4>();
}
''')
