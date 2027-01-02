from pathlib import Path
r=Path('replay11.cpp').read_text();main=r[r.index('int main'):];main=main[:main.index('  if(mode==1||mode==2)')]+' }\n puts("BIT EXACT PASS");return 0;\n}\n';main=main.replace('if(!(mode&1))','if(!mode)').replace('((mode&1)?1:2)','2')
k='''#include "ops/kernels/q4/vj_q4_moe_grp.hip"
#include "ops/kernels/q4/vj_q4_moe_l.hip"
#ifdef Q4_EMU
#define UP_OCC
#else
#define UP_OCC __attribute__((amdgpu_waves_per_eu(6,6)))
#endif
__device__ __forceinline__ unsigned local12(){
 unsigned i=threadIdx.x;
#ifndef Q4_EMU
 asm volatile("v_mov_b32 %0,%1" : "=v"(i):"v"(i));
#endif
 return i;
}
''';up=[];src=Path('../src/ops/kernels/q4/vj_q4_moe_l.hip').read_text();body=src[src.index('template<unsigned F,bool Tiled'):src.index('template<unsigned F> __device__ __forceinline__ void tiledUp8')]
for m,tag in enumerate(['base','twin','triple','tlate']):
 up.append(('else ' if m else '')+'if(mode==%d){RUNUP(%s,8);}'%(m,tag if m else 'vj_q4_stream'))
 if not m:continue
 b=body.replace('void up8(',f'void {tag}12(').replace('unsigned lane=threadIdx.x&63,wave=Q4_UNIFORM(threadIdx.x>>6)','unsigned tid=local12(),lane=tid&63,wave=Q4_UNIFORM(tid>>6)').replace('        if (threadIdx.x<task.n*8)', '        unsigned tid=local12(),lane=tid&63;\n        if (tid<task.n*8)')
 if tag in ('late','tlate'):b=b.replace('#pragma unroll 1','    lane=local12()&63;\n#pragma unroll 1')
 if tag in ('twin','tlate'):b=b.replace('        int sum=','        Q4_SCHED_BARRIER();\n        int sum=')
 if tag=='triple':b=b.replace('        float gate=','        float dx=d[t][lane];\n        Q4_SCHED_BARRIER();\n        float gate=').replace('.dot(l,h,d[t][lane],sum)', '.dot(l,h,dx,sum)')
 k+=b
 for fmt in [4,5]:
  k+=f'''extern "C" __global__ __launch_bounds__(512) UP_OCC void {tag}_up{fmt}(MoeGrpUpKA a){{
 unsigned n=*VJ_GLOBAL_PTR(const uint32_t,a.n_tasks);
 for(unsigned j=blockIdx.y;j<n;j+=a.single_pass){{
   Task8 task(VJ_GLOBAL_PTR(const uint4,a.tasks)[j]);
   if(task.e==65535){tag}12<kWFmtQ8,true,true>(a,task);else {tag}12<kWFmtQ{fmt}K,true,true>(a,task);
   if(j+a.single_pass<n)__syncthreads();
 }}
}}
'''
main=main[:main.index('  if(!mode){RUNUP')]+''.join(up)+'\n'+main[main.index('#ifdef Q4_EMU\n  }\n'):];main=main.replace('mode<4','mode<%d'%len(up));Path('lds12.hip').write_text(k);Path('lds12.cpp').write_text('#include "lds12.hip"\n'+Path('stream.cpp').read_text().split('vj_q4_moe_l.hip"')[1].split('#ifndef PROBE_COMMON')[0]+main)
Path('lds12.sh').write_text(Path('issue12.sh').read_text().replace('issue12','lds12').replace('check12','checklds12'))
