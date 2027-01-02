import os
from pathlib import Path
src=Path(os.environ['S'])/'ops/kernels/m5n'
base=Path('../int8/vj_m5n_row_mix_i8.hip').read_text()
base=base[:base.index('extern "C"')]
base=base.replace('// Full wave64.', 'namespace row_int8 {\n// Full wave64.')+'\n}  // namespace row_int8\n'
codec=Path('../int8/row_codec.hpp').read_text()
Path('row_codec.hpp').write_text(codec)
Path('transfer.hiph').write_text(base)
down=(src/'vj_m5n_compact.hip').read_text().replace('ops/kernels/m5n/vj_m5n_row_mix.hiph','transfer.hiph').replace('row_fp16::fetch','row_int8::fetch')
Path('down.hip').write_text(down)
s=(src/'vj_m5n_overlap_m_body.hiph').read_text()
f=s[s.index('    // The latent of row t'):s.index('template <uint32_t MM>\n__device__ __forceinline__ void stage2_fast')]
f=f.replace('ar_cells<E>(ar, t, v)','row_int8::fetch(ar, t, v)')
head='''extern "C" __global__ __launch_bounds__(256)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_latent_i8(const UpLatFastKA) {
    static_assert(sizeof(UpLatFastKA)==320 && m5n::kLatent==768);
    __shared__ struct { float sq[12]; } lds;
    const auto* k=VJ_KERNARG(UpLatFastKA);
    const uint32_t m=k->m, t=blockIdx.x, tid=threadIdx.x;
    const FastSeg& up=*(const FastSeg*)&k->up;
    if(t>=m) return;
'''
Path('lat_codec.hpp').write_text(codec.replace('width=3072, threads=1024, stride=8192, scale_offset=3072, flag_offset=6144','width=768, threads=256, stride=2048, scale_offset=768, flag_offset=1536'))
lf=base.replace('"row_codec.hpp"','"lat_codec.hpp"').replace('waves[16]','waves[4]').replace('waves[i&15]','waves[i&3]').replace('m=fold16(m);','m=fold<1>(fold<2>(m));')
Path('latent.hip').write_text(lf+head+f)
