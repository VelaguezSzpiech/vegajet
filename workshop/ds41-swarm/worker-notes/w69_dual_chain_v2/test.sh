#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ROOT=/srv/dev-bulk/vj-ds41-swarm/repo
python3 - "$ROOT" <<'PY'
import sys,pathlib
root=pathlib.Path(sys.argv[1])
repo=root/'ops/kernels'
# Candidate files at deliverable root
cand_chain=pathlib.Path('vj_ds41_sol_chain.hip').read_text()
cand_dual=pathlib.Path('vj_ds41_sol_dual.hip').read_text()
cand_rope=pathlib.Path('vj_ds41_rope_ring_device.hpp').read_text()
# Baseline original files from repo
base_chain=(repo/'vj_ds41_sol_chain.hip').read_text()
base_dual=(repo/'vj_ds41_sol_dual.hip').read_text()
base_rope=(repo/'vj_ds41_rope_ring_device.hpp').read_text()

def cut(s,start,end):
    p=s.index(start); return s[p:s.index(end,p)]
def rename_fn(s,old,new):
    assert old in s
    return s.replace(old,new,1)

old_quad=cut(base_chain,'VJ_TB_DEV void sol_chain_quad','\n#else\n')
old_quad=rename_fn(old_quad,'sol_chain_quad','baseline_sol_chain_quad_old')
cand_quad=cut(cand_chain,'template<bool Aligned>','\n// One sincos')
cand_quad=rename_fn(cand_quad,'sol_chain_quad','candidate_sol_chain_quad')

base_rot=cut(base_dual,'VJ_TB_DEV float sol_dual_lane_fast','\n\n#ifdef VJ_SOL_DUAL_CHAIN')
base_rot=rename_fn(base_rot,'sol_dual_lane_fast','baseline_sol_dual_lane_fast')
cand_rot=cut(cand_dual,'VJ_TB_DEV float sol_dual_lane_fast','\n\n#ifdef VJ_SOL_DUAL_CHAIN')
cand_rot=rename_fn(cand_rot,'sol_dual_lane_fast','candidate_sol_dual_lane_fast')

base_rstore=cut(base_rope,'VJ_CHAIN_INLINE void rope_ring_store','\n\nVJ_CHAIN_INLINE float attn_chain_ring_load')
base_rstore=rename_fn(base_rstore,'rope_ring_store','baseline_rope_ring_store')
cand_rstore=cut(cand_rope,'VJ_CHAIN_INLINE void rope_ring_store','\n\nVJ_CHAIN_INLINE float attn_chain_ring_load')
cand_rstore=rename_fn(cand_rstore,'rope_ring_store','candidate_rope_ring_store')

base_srot=cut(base_chain,'VJ_TB_DEV void sol_chain_rotate_pair','\n\n// 128-thread')
base_srot=rename_fn(base_srot,'sol_chain_rotate_pair','baseline_sol_chain_rotate_pair')
cand_srot=cut(cand_chain,'VJ_TB_DEV void sol_chain_rotate_pair','\n\n// 128-thread')
cand_srot=rename_fn(cand_srot,'sol_chain_rotate_pair','candidate_sol_chain_rotate_pair')

# Ring store: candidate body differs from baseline only by the loop-selection guard and pragma.
assert 'pragma nounroll' in cand_rstore and 'xj = j == 0u' in cand_rstore
# Candidate helper calls exactly the same sincosf_local with one body.
helper=cand_rope[cand_rope.index('__device__ __noinline__ float2 sol_dual_chain_sincos'):cand_rope.index('// Single-token D=512')]
assert 'sincosf_local(angle, &s, &c)' in helper and 'return make_float2(s, c)' in helper
# Candidate side_pair calls the shared helper instead of inlining sincosf_local.
side_start=cand_rope.index('VJ_CHAIN_INLINE void attn_chain_side_pair')
side=cand_rope[side_start:cand_rope.index('\n#if defined(VJ_DS41_CSA_CPU_EMU)', side_start)]
assert 'sol_dual_chain_sincos' in side
# Candidate standalone (non-fused) branches remain present.
assert 'if (q_wgs == 384u)' in cand_chain and 'sol_chain_quad<false>' in cand_chain
# The fused path uses the fast 0-LDS template with uniform g0 and no shared q/s staging.
tile=cand_chain[cand_chain.index('#ifdef VJ_SOL_DUAL_CHAIN\nVJ_TB_DEV void sol_chain_tile'):]
assert 'sol_chain_quad<true>' in tile
assert '__shared__ uint4 q[40]' not in tile and '__shared__ float s[40]' not in tile
with open('replay.inc','w') as f:
    for fn in (old_quad,cand_quad,base_rot,cand_rot,base_rstore,cand_rstore,base_srot,cand_srot):
        print(fn,file=f)
        print(file=f)
print('source assertions OK')
PY
python3 test_241624.py
flock /tmp/vj-compile-w69dc.lock nice -n 15 g++ -O2 -ffp-contract=off -std=c++20 -I"$ROOT" -I"$ROOT/ops/kernels" oracle.cpp -o oracle
nice -n 15 ./oracle
