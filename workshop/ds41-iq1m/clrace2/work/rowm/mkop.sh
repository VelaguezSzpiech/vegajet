#!/bin/bash
# mkop.sh: laneC.hip -> engine source (kernel names lane3, lane6)
cd "$(dirname "$0")"; python3 - <<'P'
s=open('laneC.hip').read()
a=s.index('#ifndef VJ_LANE_ABI'); b=s.index('#endif\n',a)+7
s=s[:a]+'using LaneArgs = DenseLaneArgs;\n'+s[b:]
a=s.index('#ifdef VJ_LM')
s=s[:a]+'''extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(128)))
void vj_ds41_iq1m_dense_q5k_lane3_f32(DenseLaneArgs) { lane_rows<3u, kLaneSets>(); }
extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(128)))
void vj_ds41_iq1m_dense_q5k_lane6_f32(DenseLaneArgs) { lane_rows<6u, kLaneSets>(); }
'''
open('../../src/ops/kernels/vj_ds41_iq1m_dense_lane.hip','w').write(s)
P
