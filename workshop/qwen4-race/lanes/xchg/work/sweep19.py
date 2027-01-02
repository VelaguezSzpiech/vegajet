# Quantify upper bound from faster getenv in the recorder using startup-only
# effective constants in a disposable diagnostic. Not suitable for the real
# engine because the experiment switches must stay hot-swappable.
import os,re,pathlib,subprocess as sp
P=pathlib.Path;O=P('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=P('/srv/dev/opt/therock-7.12');h=O/'headers'
for affinity in ('0-2','6-8','9-11'):
 e=dict(os.environ,TMPDIR=str(O),VJ_Q4_MAX_ROWS='96',VJ_Q4_SCAN_SPLIT='47',VJ_Q4_CACHE_PACKED='1',VJ_Q4_KV_SPLIT='1',VJ_Q4_GTT_VERIFY='1',VJ_Q4_GTT_INPUTS='1',VJ_Q4_RAW_INPUTS='1',VJ_Q4_AR_SPLIT='1',VJ_Q4_AR_STRIPE='1')
 print('affinity',affinity,flush=True)
 sp.run(['nice','-n','19','taskset','-c',affinity,O/'record19'],env=e,check=True)
limited=O/'constant/tools/q4';limited.mkdir(parents=True,exist_ok=True)
for src in (h/'tools/q4').glob('*.hpp'):
 s=src.read_text()
 # Cache each literal at first use, except switches deliberately toggled in the probe.
 s=re.sub(r'std::getenv\("(VJ_Q4_(?!PAR_RECORD)[A-Z_0-9]+)"\)',r'([](){static const auto* v=std::getenv("\1");return v;})()',s)
 (limited/src.name).write_text(s)
sp.run(['nice','-n','19','g++','-std=c++20','-O2','-I'+str(O/'constant'),'-I'+str(h),'-Isrc','-I'+str(R/'include'),O/'record19.cpp',*O.parents[1].glob('*.o'),'-L'+str(R/'lib'),'-lhsa-runtime64','-pthread','-Wl,-rpath,'+str(R/'lib'),'-o',O/'constant19'],env=e,check=True)
print('cached',flush=True)
sp.run(['nice','-n','19','taskset','-c','6-8',O/'constant19'],env=e,check=True)
