#!/bin/bash
# bounds.sh NAME [CUT]   tile12, lane8 and down for k = 1..4: accesses outside of memory. First the shared simulator, then the private one that knows every buffer to the byte
# (RANGES_FILE) and has the page cache. CUT=4: control, every buffer one word too short, both runs must end with rc 70.
cd "$(dirname "$(readlink -f "$0")")"; B=/srv/dev-bulk/builds/hy41/ffn; n=$1; export ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$B/rows
run() { timeout 900 ../../../sim.sh nice -n 15 python3 -B $1/record.py --summary $PWD/$2.json --out $PWD/$2.jsonl -- "${@:3}" > $2.log 2>&1; echo "$2 rc $? $(grep -hE 'PASS|FAIL|outside|past a buffer' $2.log | tail -2 | tr '\n' ' ' | cut -c1-260)"; }
T=(env ONLY="ffn_in/t ffn_out" KS=1234 $B/rows/probe $B/join/mod-next $B/rows/tile/mod $B/rows/real14.bin); D=($B/rows/down_probe $B/join/mod-next $B/rows/down $B/rows/down24.bin $B/rows/down12.bin)
S=/srv/dev/projects/irongate/sim; P=$B/simset/tlb
if [ -z "$2" ]; then run $S $n-tile-std "${T[@]}"; run $S $n-down-std "${D[@]}"; fi
export RANGES_FILE=$B/rows/ranges-$n.txt RANGES_CUT=${2:-0} TLB_ENTRIES=48 TLB_MISS=3
run $P $n-tile-exact "${T[@]}"; run $P $n-down-exact "${D[@]}"; echo done
