#!/bin/bash
# stall_vars.sh   ceilings: scalar loads free (up IQ4_XS, up IQ3_S, down IQ4_XS), down with 240 and 300 groups. SIMULATED, one after the other
W=$(cd "$(dirname "$0")" && pwd); X=/srv/dev-bulk/builds/hy41/decode3/simcount/probe/probe
SIM_PAR='{"lat_sm":4,"lat_sm_miss":4}' TAG=free $W/stall_var.sh 30:eu3 20:eu3 30:ed3
for g in 240 300; do DNGX=$g PROBE=$X TAG=g$g $W/stall_var.sh 30:ed3 10:ed3; done; DNGX=360 PROBE=$X TAG=g360 $W/stall_var.sh 10:ed3
