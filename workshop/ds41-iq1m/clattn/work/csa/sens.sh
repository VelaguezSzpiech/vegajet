#!/bin/bash
# sens.sh NEW: published simulator, one cost made cheap at a time; shows what the kernel really waits for (diagnosis, not a forecast)
for p in '{}' '{"lat_dram":245}' '{"lat_dram":60,"lat_l2":60,"lat_l1":60}' '{"lat_l1":60}' '{"lat_lds":8}' '{"lat_sm":8,"lat_sm_miss":8}' '{"branch":4}' '{"valu_gap":4}' '{"valu_cost":0.1}' '{"first":0,"group_wave":0}' '{"ta":0.1,"l1":6400}' '{"dram":56000,"l2":120000}'; do
 printf "%-50s" "$p"; SIM_PAR="$p" ./simq.sh $1 ${2:-24,512,1200,0.05} | awk '/^vj/{printf "%s %s  ",$1,$4} END{print ""}' | sed 's/vj_ds41_iq1m_csa_//g;s/_f32//g'; done
