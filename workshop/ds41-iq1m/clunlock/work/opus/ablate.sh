#!/bin/bash
# simulator: current kernel with one cost removed at a time; then bit check of the variants on more layers
cd "$(dirname "$0")"; K=vj_ds41_iq1m_down_m6_f32_iq1s; export SIM_WORKERS=6; R="nice -n15 python3 $PWD/simtool/record.py"
while read n p; do echo -n "$n "; ADD0=1 SIM_PAR="$p" $R --out sim/ab.jsonl -- $PWD/down_probe $PWD/sim/mod 1 $PWD/fix/L4.bin -- x0@$K:320:256 >/dev/null; python3 -c "import json;print('%.1f'%json.loads(open('sim/ab.jsonl').readline())['us'])"; done <<'X'
as_is {}
card_memory_free {"dram":1e9,"lat_dram":230}
card_and_l2_rate_free {"dram":1e9,"l2":1e9}
l1_rate_free {"l1":1e9}
all_load_latency_zero {"lat_l1":0,"lat_l2":0,"lat_dram":0}
all_memory_free {"dram":1e9,"l2":1e9,"l1":1e9,"ta":0,"lat_l1":0,"lat_l2":0,"lat_dram":0}
lds_latency_zero {"lat_lds":0}
vector_free {"valu_cost":0.01,"valu_gap":0}
l2_half_rate {"l2":520}
address_16_cycles {"ta":16}
valu_gap_8 {"valu_gap":8}
X
$R --out sim/layers.jsonl -- $PWD/down_probe $PWD/sim/mod 1 $PWD/fix/L4.bin $PWD/fix/L7.bin $PWD/fix/L20.bin $PWD/fix/L30.bin -- x0@$K:320:256 x2@down_x2:320:256 vj_ds41_iq1m_down_even_f32_iq1s:360:256
for x in v9 noact_v9 diag_noblock diag_empty v11 v12 v13; do case $x in v12) g=240;; v13) g=360;; *) g=320;; esac; ADD0=1 $R --out sim/h_$x.jsonl -- $PWD/down_probe $PWD/sim/hist 1 $PWD/fix/L7.bin -- $x@$K:$g:256 >/dev/null; echo -n "$x "; python3 show.py sim/h_$x.jsonl; done
ADD0=1 $R --out sim/fit.jsonl -- $PWD/down_probe $PWD/sim/fit 1 $PWD/fix/L4.bin -- x0@$K:320:256 x2@down_x2:320:256; ADD0=1 $R --out sim/x1.jsonl -- $PWD/down_probe $PWD/sim/mod 1 $PWD/fix/L4.bin -- x0@$K:320:256 x1@down_x1:320:256
ADD0=1 SIM_WORKERS=4 $R --out sim/again.jsonl -- $PWD/down_probe $PWD/sim/mod 1 $PWD/fix/L4.bin -- x0@$K:320:256
for f in layers fit x1 again; do echo "== $f"; python3 show.py sim/$f.jsonl; done
cat simtool/{emu.cpp,emu.so,card.py,record.py,isa.py} | sha256sum | cut -c1-16
