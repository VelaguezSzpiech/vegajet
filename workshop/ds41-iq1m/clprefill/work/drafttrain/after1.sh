#!/bin/bash
# after1.sh N: waits for the recording run draftrecN (a look every 20 s on processor 0), then the align check on its training texts and texts for settings.
N=$1; cd /srv/dev/projects/ds41-iq1m/clprefill/work/drafttrain; C=../cards/draftrec$N.log; PY=/srv/dev/opt/venvs/ds41-ref/bin/python; taskset -pc 0 $$ >/dev/null
until [ -s draftrec$N.out ] && grep -qa "phase close_s" $C 2>/dev/null; do sleep 20; [ $((++i)) -lt 360 ] || { echo "no end of draftrec$N seen in 2 h"; exit 1; }; done
while pgrep -f "fit.py train dry" >/dev/null; do sleep 10; done
echo "== log"; grep -aE "RECORD (no time|FAILED|repeats)|MEASURED RECORD" $C | cut -c1-130; grep -aE "MEASURED SPEC recorded-with-chances" $C | sed -E 's/ ms\/token.*//' | cut -c1-140; grep -aE "phase (load_weights|work|close)|peak memory|refused|FAIL" $C | cut -c1-160 | tail -8; du -sm /srv/dev-bulk/datasets/draft-texts/rec; df -BM --output=avail /srv/dev-bulk | tail -1
names=$(python3 -I -c "import json,os;print(*[o['name'] for o in json.load(open('texts.json')) if o['load']==$N and o['part']!='unseen' and os.path.exists('/srv/dev-bulk/datasets/draft-texts/rec/'+o['name']+'.drec')])")
echo "== align"; OMP_NUM_THREADS=6 $PY -W ignore fit.py align $names; echo ALIGN DONE
