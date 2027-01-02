from pathlib import Path
r=Path('replay11.cpp').read_text();main=r[r.index('int main'):];main=main[:main.index('  if(mode==1||mode==2)')]+main[main.index('  RUN(vj_q4_moe8_quant'):];main=main.replace('if(!(mode&1))','if(!mode)').replace('((mode&1)?1:2)','2')
k='''#include "ops/kernels/q4/vj_q4_moe_grp.hip"
#include "ops/kernels/q4/vj_q4_moe_l.hip"
#ifdef Q4_EMU
#define UP_OCC
#else
#define UP_OCC __attribute__((amdgpu_waves_per_eu(6,6)))
#endif
''';up=[];dn=[]
for m,tag in enumerate(['base','early','pipe','embed']):
 up.append(('else ' if m else '')+'if(mode==%d){RUNUP(%s,8);}'%(m,tag if m else 'vj_q4_stream'))
 dn.append('else if(mode==%d){RUNDN(%s);}'%(m,tag) if m else '')
 if not m:continue
 for fmt,fn,s,ty,b in [('up4','streamUp8','single_pass','Up',512),('up5','streamUp8','single_pass','Up',512),('dn5','packedDown8','pad0','Down',256),('dn6','streamDown8','pad0','Down',256)]:
  k+=f'''extern "C" __global__ __launch_bounds__({b}) UP_OCC void {tag}_{fmt}(MoeGrp{ty}KA a){{
 unsigned j=blockIdx.y,stride=a.{s};auto src=VJ_GLOBAL_PTR(const uint4,a.tasks);
 auto first=src[j];
 '''+('unsigned n=first.y>>8;' if m==3 else 'unsigned n=*VJ_GLOBAL_PTR(const uint32_t,a.n_tasks);')+'''
 Q4_SCHED_BARRIER();
 for(;j<n;j+=stride){
  Task8 task(first);
 '''+('task.n&=255;' if m==3 else '')+('if(j+stride<n)first=src[j+stride];' if m==2 else '')+f'''
  if(task.e==65535){fn}<kWFmtQ8>(a,task,j);else {fn}<kWFmtQ{fmt[-1]}K>(a,task,j);
  if(j+stride<n){{__syncthreads();'''+('first=src[j+stride];' if m!=2 else '')+'}\n }\n}\n'
main=main[:main.index('  if(!mode){RUNUP')]+''.join(up)+'\n'+main[main.index('#ifdef Q4_EMU\n  }\n'):];main=main.replace('else {RUNDN(vj_q4_pair16);}',''.join(dn)).replace('for(unsigned mode=0;', 'unsigned length=0;std::vector<uint4> table(max);for(unsigned mode=0;').replace('put(plan.n_tasks,&n,4);','length=n;std::copy(tasks.begin(),tasks.end(),table.begin());put(plan.tasks,table.data(),max*16);put(plan.n_tasks,&n,4);').replace('  unsigned gy=m*2;', '  if(mode==3){for(auto &t:table)t.y|=length<<8;put(plan.tasks,table.data(),16*max);}\n  unsigned gy=m*2;')
Path('issue12.hip').write_text(k);Path('issue12.cpp').write_text('#include "issue12.hip"\n'+Path('stream.cpp').read_text().split('vj_q4_moe_l.hip"')[1].split('#ifndef PROBE_COMMON')[0]+main)
PY='''set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'
nice -n19 bash wgate.sh issue12
nice -n19 g++ $F -DQ4_EMU issue12.cpp -o $O/check12
nice -n19 $O/check12 16 0 tmp/mockplans/plan16.0.0
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip issue12.cpp -o $O/issue12 -Wl,-rpath,$R/lib
for arg in 30.8.10 30.29.33 16.1.24 16.24.6;do
 nice -n19 /srv/dev/projects/irongate/sim/forecast $O/issue12 ${arg//./ }X plans11/plan$arg >issue12.$arg.log 2>&1
 grep -E 'BIT EXACT|TIME INVALID|FAIL' issue12.$arg.log
done
'''.replace('${arg//./ }X','$(echo $arg|cut -d. -f1,2|tr . " ")');Path('issue12.sh').write_text(PY)
