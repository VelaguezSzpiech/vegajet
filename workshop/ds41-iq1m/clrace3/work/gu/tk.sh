#!/bin/bash
# tk.sh DIR SRC: compile SRC for all three formats as down_row1 symbols into DIR
cd "$(dirname "$0")"; mkdir -p $1; for t in 19:iq1s 29:iq1m 17:iq2xs; do n=vj_ds41_iq1m_down_row1_f32_${t#*:}; ./hc.sh $2 $1 $n -DVJ_IQ_TYPE=${t%:*} -DVJ_NAME=$n 2>&1 | tail -1; ln -f ../mod/m19gd/vj_ds41_iq1m_down_m6_f32_${t#*:}.hsaco $1/; done
