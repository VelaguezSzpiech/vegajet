# Use lanes/ab.sh long, with a prebuilt coordinator header overlay and lane-local scoreboard.
# Exactly the same eight timed arms; append profiles for both layouts. Lossy token
# differences are expected and will cause the standard score program to return 1.
import os,pathlib,subprocess,sys
p=pathlib.Path('../ab.sh').read_text()
for a,b in [('$B/hbuild.sh $L ab_$L','test -x $X/ab_$L'),('$B/SCORES.tsv','$B/$L/work/SCORES.tsv'),('$B/bin/gpuq run','gpuq run'),('-- $X/ab_$L --kdir', '''-- bash -c 'gpuq verify && exec nice -n 19 taskset -c 6-8 "$@"' verify-and-run $X/ab_$L --kdir'''),('16:0$on 30:0 16:0" >','16:0$on 30:0 16:0 30:0prof 16:0prof $off 30:0prof 16:0prof" >')]:
    assert p.count(a)==1
    p=p.replace(a,b)
os.environ['START']='VJ_Q4_AR_INT8=0 VJ_Q4_HOST_THREADS=2'
sys.exit(subprocess.run(['bash','-c',p,'ab.sh','xchg','VJ_Q4_AR_INT8=1','Is the lossy eight-bit exchange preserving the largest channels faster than split sums at 118000 tokens for 30 and 16 chats?', 'long']).returncode)
