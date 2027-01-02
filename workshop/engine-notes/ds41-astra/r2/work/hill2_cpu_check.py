from pathlib import Path
import subprocess,os
R=Path(__file__).resolve().parents[1]
s=(R/'src/tools/iq_prefill_decode.cpp').read_text()
assert 'const unsigned prompt_cap=dense_r64::in_place() ? PrefillKfd::FlowVerify::kMaxRows : 64u;' in s
assert s.count('const unsigned n=std::min(prompt_cap,length-pos);')==3
assert 'const unsigned n=std::min(64u,length-pos);' not in s
print('PASS: all three verify-sweep prompt fills select the existing six-row FlowVerify path for single-copy p8; original-layout path keeps 64 rows',flush=True)
for p8 in ('0','1'):
 for test in ('iq_flow_m6','iq_p2p_chain_m6','iq_dense_r64'):
  subprocess.run([str(R/'work/b/hill1/tests'/test)],env=dict(os.environ,VJ_IQ_DENSE_P8=p8),check=True)
print('PASS: six existing arithmetic and dispatch regression checks',flush=True)
