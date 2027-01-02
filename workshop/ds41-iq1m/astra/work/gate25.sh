set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
for f in wave23/*.hsaco q523/*.hsaco; do cmp "$f" ../../main/work/hs25/${f##*/}; done
nice -n19 python3 -B ../../gate/prove_objects.py wave23 ../../main/work/hs23 ../src/proofs/iq-wave-x/p.json vj_ds41_iq1m_gu_m1_f32_{iq1s,iq1m,iq2xxs,iq2xs,iq2s}=147456 vj_ds41_iq1m_down_m1_f32_{iq1s,iq1m,iq2xxs,iq2xs,iq2s}=163840
nice -n19 python3 -B ../../gate/prove_objects.py q523 ../../main/work/hs23 ../src/proofs/iq-q5-header/p.json vj_ds41_iq1m_dense_{q5k_f32=393216,q5k_gu_f32=24576,q8_0_f32=40960}
