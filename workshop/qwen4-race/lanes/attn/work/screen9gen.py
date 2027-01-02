# Build isolated exact HIP screen(s) from the heat-guarded round 7 harness.
from pathlib import Path
w=Path('work')
h=(w/'gdn6.cpp').read_text().split('#ifdef HOST\ntemplate<class F> void compare')[0]
h=h.replace('#include "gdn6.inc"','#include "ops/kernels/q4/vj_q4_attn.hip"\n#include "gdn9.inc"\nconstexpr auto record_stride=kGdnRecord;')
s=(w/'screen7.cpp').read_text().replace('#include "screen7_exact.inc"',h)
s=s.replace('Arm arms[3];','Arm arms[4];').replace('Output,3','Output,4').replace('j<3','j<4').replace('r<3','r<4').replace('(j+rep)%3','(j+rep)%4')
s=s[:s.index('                const ReplayKA lazy')] + '''                const GdnReplayKA lazy{a,state.saved};
                if(!arm)vj_q4_gdn_defer<<<dim3(H,M),1024>>>(lazy);
                else if(arm==1)vj_q4_sched_1024_1_1_0_0<<<dim3(H,M),1024>>>(lazy);
                else if(arm==2)vj_q4_sched_512_1_1_1_0<<<dim3(H,M),512>>>(lazy);
                else vj_q4_sched_512_0_0_1_0<<<dim3(H,M),512>>>(lazy);
''' +s[s.index('            }\n            CHECK(hipEventRecord(stop)'):]
s=s.replace('std::vector<float> full=b.state,con=b.conv;', '''std::vector<float> full=b.state,con=b.conv,saved=b.saved;
            CHECK(hipMemcpy(saved.data(),(void*)arms[0].saved,saved.size()*4,hipMemcpyDeviceToHost));''')
s=s.replace('auto actual=b.decode(r*2);','const auto& actual=b.state;').replace('if(memcmp(actual.data(),full.data()', 'if(memcmp(saved.data(),b.saved.data(),saved.size()*4)||memcmp(actual.data(),full.data()')
s=s.replace('H=%u D=%u','H=%u arm=%u').replace('M,H,r*2,orig','M,H,r,orig')
(w/'screen9.cpp').write_text(s)
s=(w/'out7screen.cpp').read_text().replace('out6.inc','out8.inc').replace('vj_q4_lout_9_1_1','vj_q4_lo4_6_1_16_2').replace('launch_bounds__(576) void vj_q4_lo4_6_1_16_2','launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(5))) void vj_q4_lo4_6_1_16_2').replace('lin_out_body<9,1,1>','lo4<6,4,1,16,2>').replace('vj_q4_lo4_6_1_16_2<<<blocks,576>>>','vj_q4_lo4_6_1_16_2<<<dim3((rows+23)/24,(m+15)/16),384>>>')
(w/'screen9out.cpp').write_text(s)
