# Use lanes/ab.sh long against one draft per chat: K0 never verifies any rows.
# Identical eight scored arms, switches and score parser. Force verifier use
# rather than allowing immediate plain retirement at 30 chats.
import os,pathlib,subprocess,sys
p=pathlib.Path('../ab.sh').read_text()
for a,b in [('$B/hbuild.sh $L ab_$L','test -x $X/ab_$L'),('$B/SCORES.tsv','$B/$L/work/SCORES.tsv'),('$B/bin/gpuq run','gpuq run'),('-- $X/ab_$L --kdir', '''-- bash -c 'gpuq verify && exec nice -n 19 taskset -c 6-8 "$@"' verify-and-run $X/ab_$L --kdir'''),('"$A 30:0 16:0$on 30:0 16:0$off 30:0 16:0$on 30:0 16:0"','"$A 30:1 16:1$on 30:1 16:1$off 30:1 16:1$on 30:1 16:1"')]:
    assert p.count(a)==1
    p=p.replace(a,b)
os.environ['START']='VJ_Q4_GTT_MTP=0 VJ_Q4_GTT_VERIFY=1 VJ_Q4_HOST_THREADS=2 VJ_Q4_MAX_ROWS=64 VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1 VJ_Q4_MTP_HEAD60=1 VJ_Q4_MTP_QUERY_PREFIX=1 VJ_Q4_DRAFT_WARM=1 VJ_Q4_VERIFY_WARM=1'
sys.exit(subprocess.run(['bash','-c',p,'ab.sh','xchg','VJ_Q4_GTT_MTP=1 VJ_Q4_PEND_ONCE=1','Does sharing one copy of draft token inputs and reading accepted draft counts once improve 30 and 16 chats at 118000 tokens while preserving all answers?', 'long']).returncode)
