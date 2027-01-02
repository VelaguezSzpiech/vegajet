# Use lanes/ab.sh with a prebuilt coordinator header overlay and lane-local scoreboard.
import os,pathlib,subprocess,sys
p=pathlib.Path('../ab.sh').read_text()
for a,b in [('$B/hbuild.sh $L ab_$L','test -x $X/ab_$L'),('$B/SCORES.tsv','$B/$L/work/SCORES.tsv'),('$B/bin/gpuq run','gpuq run'),('-- $X/ab_$L --kdir', '''-- bash -c 'gpuq verify && exec nice -n 19 taskset -c 6-8 "$@"' verify-and-run $X/ab_$L --kdir''')]:
    assert p.count(a)==1
    p=p.replace(a,b)
os.environ['START']='VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=0 VJ_Q4_MOE8=1 VJ_Q4_HOST_THREADS=2'
sys.exit(subprocess.run(['bash','-c',p,'ab.sh','xchg','VJ_Q4_AR_STRIPE=1','Can each stream start mixing its own results as they arrive, making 30 and 16 chats faster with exactly the same output?']).returncode)
