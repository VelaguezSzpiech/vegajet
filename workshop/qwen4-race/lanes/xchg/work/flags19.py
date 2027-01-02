# Scope experiment on host-backed, never submitted AQL packets. Existing files are read-only.
import re,os,pathlib,subprocess as sp
P=pathlib.Path;O=P('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=P('/srv/dev/opt/therock-7.12');h=O/'headers'
env=dict(os.environ,TMPDIR=str(O),VJ_Q4_MAX_ROWS='96',VJ_Q4_SCAN_SPLIT='47',VJ_Q4_CACHE_PACKED='1',VJ_Q4_KV_SPLIT='1',VJ_Q4_GTT_VERIFY='1',VJ_Q4_GTT_INPUTS='1',VJ_Q4_RAW_INPUTS='1',VJ_Q4_AR_SPLIT='1',VJ_Q4_AR_STRIPE='1')
limited=O/'dynamic/tools/q4';limited.mkdir(parents=True,exist_ok=True)
for src in (h/'tools/q4').glob('*.hpp'):
 s=src.read_text()
 mask=os.getenv('MASK','all')
 conv=lambda t: re.sub(r'std::getenv\("(VJ_Q4_[A-Z_0-9]+)"\)',r'record19::read<"\1">()',t)
 if mask=='all' or src.name=='q4_xchg.hpp' or (mask=='runtime' and src.name=='q4_runtime.hpp'):s=conv(s)
 elif mask in ('own','both','fullpar') and src.name=='q4_runtime.hpp':
  for start,end in [('    void record_step(', '    // Embeddings and n-gram'), ('    void dispatch_ar_hc_combine(', '    // One launch for: last')]:
   i=s.index(start);j=s.index(end,i);s=s[:i]+conv(s[i:j])+s[j:]
 if mask in ('both','fullpar') and src.name=='q4_runtime.hpp':
  s=s.replace('after[i]=ar_tag.record','record19::Scope scope; after[i]=ar_tag.record')
 if mask=='fullpar':s=conv(s)
 (limited/src.name).write_text(s)
p=(O/'record19.cpp').read_text().replace('r.k.ar_stripe.object=103;','r.k.ar_split.object=r.k.ar_stripe.object=103;')
p=p.replace('for(int j=0;j<90;j++)','for(int j=0;j<90;j++)').replace('bool parallel=(j+k)&1;setenv("VJ_Q4_PAR_RECORD",parallel?"1":"0",1);','''bool parallel=(j+k)&1;
   setenv("VJ_Q4_PAR_RECORD","0",1);
   setenv("VJ_Q4_AR_STRIPE",j%3 ? "1":"0",1);''')
p=p.replace('e.record_step(good,true);','if(parallel){record19::Scope s;e.record_step(good,true);}else e.record_step(good,true);')
p=p.replace('assert(a.ar.me==i','assert(p->workgroup_size_x==(j%3 ? 256:1024));assert(a.ar.me==i')
if mask in ('both','fullpar'):p=p.replace('setenv("VJ_Q4_PAR_RECORD","0",1);','setenv("VJ_Q4_PAR_RECORD",parallel?"1":"0",1);')
(O/'flags19.cpp').write_text(p)
sp.run(['nice','-n','19','g++','-std=c++20','-O2','-include','work/flags19.hpp','-I'+str(O/'dynamic'),'-I'+str(h),'-Isrc','-I'+str(R/'include'),O/'flags19.cpp',*O.parents[1].glob('*.o'),'-L'+str(R/'lib'),'-lhsa-runtime64','-pthread','-Wl,-rpath,'+str(R/'lib'),'-o',O/'flags19'],env=env,check=True)
for minimal in (False,True) if mask in ('all','both','fullpar') else (False,):
 print('minimal env',minimal,flush=True)
 e={k:v for k,v in env.items() if not minimal or k.startswith('VJ_Q4_') or k=='PATH'}
 sp.run(['nice','-n','19','taskset','-c','6-8',O/'flags19'],env=e,check=True)
