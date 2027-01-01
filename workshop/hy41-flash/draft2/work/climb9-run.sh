#!/bin/bash
# climb9-run.sh NAME [CARD.SH TYPE]   whole stack of climb81 | without @walk8 | backwards, four texts, one load, build eng31 (1e9e7784). ONLY the coordinator starts it.
# --spec-conf 0.80 and at most 3 drafts (@k4) as in climb81. About 54 s of loading, 25 s of work, 4 s of rest before each of the 16 texts (16 s an arm; the program allows at most 10 s a rest).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng31; n=$1; [ -n "$n" ] || exit 2; cd $R/draft2/work; . ./climb9-vars.sh
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
echo "56b60d26d9626ed99c291f997201e5a93bd02442299cc0ae1e9698572415b803  $O/hy41_engine" | sha256sum -c --quiet || { echo "not the program that was checked"; exit 3; }
python3 -B climb9-verdict.py cards/climb81.log --climb81 | tail -1 | grep -q '^READS climb81 AS NOTED$' || { echo "the verdict script does not read climb81"; exit 3; }
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 50 C or less within 15 minutes: not started"; exit 6; }
setsid ./pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
$R/card.sh -d "Decoding with drafts on code, English, German and tool calls: does one small speedup really help, and does the newest build keep its speed; the text must stay the same" ${2:--m exact} ${3:+$3} -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/draft2/work/warm50.sh $R/memguard.sh 20 $O/hy41_engine "${ENG[@]}"
r=$?; [ $r = 0 ] || { echo "run ended with $r: no verdict"; exit $r; }
python3 -B climb9-verdict.py cards/$n.log | tee cards/$n.verdict; exit ${PIPESTATUS[0]}
