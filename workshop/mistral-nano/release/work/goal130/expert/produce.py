from pathlib import Path
import os
d=Path(os.environ['S'])/'ops/kernels/m5n'
s=(d/'vj_m5n_compact.hip').read_text()
a=(d/'vj_m5n_row_mix.hip').read_text()
a=a[a.index('static_assert'):].replace('extern "C" __global__ __launch_bounds__(1024)\n    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_row_mix(const MixFastKA) {\n    const auto* k = VJ_KERNARG(MixFastKA);','__device__ static __forceinline__ void compact_rows(const DownMixFastKA* k) {')
assert 'compact_rows' in a
key='using namespace m5n;'
s=s.replace(key,key+'\n#if !UP\n'+a+'\n#endif')
s=s.replace('return mix_row(*(const AllreduceKA*)&ka->ar, *(const WriteMixKA*)&ka->mix, blockIdx.x);','return compact_rows(ka);')
Path('rowdown.hip').write_text(s)
