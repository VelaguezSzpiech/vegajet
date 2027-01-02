"""Generate a standalone probe in an isolated checkout of this revision, never in the engine tree."""
from pathlib import Path
import sys
root = Path(sys.argv[1])
assert not (root/'.git').exists()
k = root/'ops/kernels'
s = (k/'vj_ds41_iq1m_state.hip').read_text()
d = (k/'vj_ds41_iq1m_dense_row1.hip').read_text()
# Keep state arithmetic and all barriers. Guard the fifth wave only up to the
# first barrier; later stores are already restricted to the original lanes.
mix = s[s.index('namespace vjstate {', s.index('void vj_ds41_iq1m_state_push(')):]
mix = mix[:mix.index('} // namespace vjstate')+len('} // namespace vjstate')]
mix = mix.replace('    using namespace vjposthcm6;', '#pragma clang fp contract(off)\n    using namespace vjposthcm6;')
mix = mix.replace('    const uint64_t cb =', '    if (wv < 4u) {\n    const uint64_t cb =',1)
mix = mix.replace('    __syncthreads();','    }\n    __syncthreads();',1)
assert 'if (wv < 4u)' in mix
state = s[:s.index('} // namespace vjstate')+len('} // namespace vjstate')]+'\n'+mix
(k/'pair_state.hpp').write_text(state)
# Only expose the two co-dispatches. Never change the ABI of an existing entry.
parts = d.split('extern "C" __global__')
assert len(parts)==4
text = '#include "pair_state.hpp"\n'+parts[0]
names=[]
for src,kind,args in [(parts[2],'gu','DenseQ5kGuF32Args'),(parts[3],'qa','DenseF32Args')]:
    name='vj_ds41_iq1m_mixpair_'+kind
    names.append(name)
    text += f'''struct {kind}_args {{ {args} dense; vjposthcm6::Args state; }};
extern "C" __global__ __launch_bounds__(320, 3) ST_VGPR(64)
void {name}({kind}_args p) {{
    if (blockIdx.x < vjstate::kMixWgs) {{ vjstate::mix<1u>(p.state); return; }}
    const auto a=p.dense;
'''+src.split(' {\n',1)[1].replace('blockIdx.x, row0','blockIdx.x - vjstate::kMixWgs, row0')
assert text.count('blockIdx.x - vjstate::kMixWgs')==2
(k/'vj_ds41_iq1m_mixpair.hip').write_text(text)
with (k/'hsaco_gates.txt').open('a') as f:
    for name in names: print(name,'tiled',file=f)
with (root/'cmake/hsaco_manifest.cmake').open('a') as f:
    print('\nvj_hsaco_register(NAME vj_ds41_iq1m_mixpair SRC ops/kernels/vj_ds41_iq1m_mixpair.hip LANE ds41_step0)',file=f)
# buildmod's source scan includes the standalone bench, not the engine tool.
