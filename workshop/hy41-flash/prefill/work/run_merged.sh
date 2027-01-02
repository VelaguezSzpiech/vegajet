#!/bin/bash
# run_merged.sh NAME long|short|ref -p SLUG|-m LABEL   ONLY THE COORDINATOR starts this. Whole model, three cards.
# long: one load of the merged program, long.i32 cut to 1000 and 1900 tokens, each read in groups of 4 (gr-) and with switch + way 26 + switch (sw-), 16 drafted tokens after each, numbers of all caches: about 20 s of work, 14 s of rest between the cases. short: the same with 256 and 512, about 5 s of work.
# ref: the release engine with way 26 on the four texts, only for its cache numbers, about 9 s of work, 14 s of rest between them. Start at 50 C or less (coordinator, after ends26a: 81 C).
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/merged/real; X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; n=${1:-}; k=${2:-}; L=$W/cards/$n.log; CARD=$R/card.sh
[[ $n =~ ^merged-[a-z0-9-]+$ && $k =~ ^(long|short|ref)$ && ${3:-} =~ ^-[pm]$ && -n ${4:-} ]] || { echo "run_merged.sh merged-NAME long|short|ref -p SLUG|-m LABEL"; exit 2; }; [ ! -e $W/NO-CARDS ] || { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$n exists already"; exit 2; }
(cd $O && sha256sum -c --quiet SHA256SUMS.all) || { echo "program, modules or texts changed"; exit 3; }; grep -q "^MERGED CPU PASS $(sha256sum < $O/hy41_merged | cut -c1-64)$" $O/cpu.log || { echo "no passed CPU checks for this build"; exit 3; }
ras() { local f; for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b-$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }; a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
m=$(awk '/^MemAvailable/{print int($2/1048576)}' ${MEMINFO:-/proc/meminfo}); [ "${m:-0}" -ge 30 ] || { echo "only ${m:-?} GiB of main memory available, 30 needed (memguard stops under 20): not started"; exit 5; }
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null || true; }
t=; for i in $(seq 90); do t=$(hot); [ -n "$t" ] && [ "$t" -le 50 ] && break; t=; sleep 10; done; [ -n "$t" ] || { echo "cards not at 50 C or less within 15 minutes: not started"; exit 6; }
. $W/merged_arm.sh; E=(env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1); cs=()
if [ $k != ref ]; then t2="1000 1900"; [ $k = long ] || t2="256 512"; for t in $t2; do cs+=(--case gr-$t:$O/long$t.i32:16: --case sw-$t:$O/long$t.i32:16:); done; [ $k = short ] || cs+=(--case gr-1000b:$O/long1000.i32:16:)      # after all switches: must be gr-1000 again, bit by bit
  P=("${E[@]}" VJ_HY41_LOAD=fast $R/memguard.sh 20 $O/hy41_merged --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${DRAFT[@]}" --prompt-mod $O/pmod --prompt-way 26 --prompt-hash --prompt-rest 14000 --arm $ARM "${cs[@]}")
  D="Hy4.1: read prompts of ${t2/ / and } words with the fast reader inside the writing program, against reading them four words at a time, then write 16 words; memory of the text must be right"
else for t in 256 512 1000 1900; do cs+=(--case sw-$t:$O/long$t.i32); done
  P=("${E[@]}" $R/memguard.sh 20 $O/hy41_prefill_engine --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf --mod $O/rmod --context 2048 --batch 64 --allow-large-batch --bundle --cache-hash --pause 14 --decode-after 1 "${cs[@]}")
  D="Hy4.1: read the same four prompts with the approved reading program alone, to compare the stored memory of the text bit by bit with the merged program"; fi
rc=0; EXPECT=; VJ_LANE=prefill $CARD -c 0,1,2 -t 180 "$3" "$4" -d "$D" $n -- "${P[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcards=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv; [ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged, rc=$rc"; exit $rc
