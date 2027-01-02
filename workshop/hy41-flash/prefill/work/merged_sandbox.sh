#!/bin/bash
# merged_sandbox.sh DIR   refusals and command lines of run_merged.sh, from a COPY in which card.sh is a stub, the ledgers are in DIR and temperatures come from a file. Never calls the real script.
set -u; D=$1; W=/srv/dev/projects/hy41-flash/prefill/work; [ -n "$D" ] && mkdir -p $D || exit 9; w=$(mktemp -d $D/w.XXXXXX); mkdir -p $w/cards; cp $W/merged_arm.sh $w/
printf '#!/bin/bash\nprintf "STUB"; printf " [%%s]" "$@"; echo\n' > $D/card.sh; chmod +x $D/card.sh
sed -e "s|^R=/srv.*W=\$R/prefill/work;|R=/srv/dev/projects/hy41-flash; W=$w;|" -e "s|CARD=\$R/card.sh|CARD=$D/card.sh|" -e "s|^hot() .*|hot() { cat $D/temp; }|" -e 's|seq 90|seq 2|; s|sleep 10|sleep 0|' $W/run_merged.sh > $D/run.sh
grep -q "CARD=$D/card.sh" $D/run.sh && grep -q "W=$w;" $D/run.sh && ! grep -q 'R/card.sh' $D/run.sh && grep -q "^hot() { cat" $D/run.sh || { echo "copy is not safe"; exit 9; }
bad=0; t() { local want=$1 rc=$2; shift 2; out=$(bash $D/run.sh "$@" 2>&1); r=$?; if [ $r = $rc ] && grep -qE "$want" <<<"$out"; then echo "ok   rc=$r: $(tail -1 <<<"$out" | cut -c1-110)"; else echo "WRONG rc=$r: $(tail -2 <<<"$out" | cut -c1-300)"; bad=1; fi; }
U='run_merged.sh merged-NAME'; echo 45 > $D/temp; t "$U" 2; t "$U" 2 other-a long -p prefill-merged; t "$U" 2 merged-a read -p prefill-merged
for k in ref long short; do t 'STUB' 0 merged-$k $k -p prefill-merged; grep -q '\[-c\] \[0,1,2\] \[-t\] \[180\] \[-p\] \[prefill-merged\]' <<<"$out" || { echo "WRONG card.sh line"; bad=1; }; bash $D/run.sh merged-$k-x $k -p prefill-merged 2>/dev/null | grep STUB | grep -oE '\[(sw-|gr-|--prompt-[a-z]+|--bundle|--pause|--cache-hash|Hy4)[^]]*\]( \[[0-9]+\])?' | tr '\n' ' '; echo; done
echo 'MemAvailable: 30000000 kB' > $D/mem; export MEMINFO=$D/mem; t 'only 28 GiB' 5 merged-mem long -p prefill-merged; unset MEMINFO; echo 51 > $D/temp; t 'not at 50 C' 6 merged-hot long -p prefill-merged; echo 45 > $D/temp; touch $w/cards/merged-old.log; t 'exists already' 2 merged-old long -p prefill-merged; echo stopped > $w/NO-CARDS; t stopped 4 merged-b long -p prefill-merged
echo "SANDBOX $([ $bad = 0 ] && echo PASS || echo WRONG)"
