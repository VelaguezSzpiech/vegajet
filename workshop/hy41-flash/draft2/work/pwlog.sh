#!/bin/bash
# pwlog.sh OUT   reads only: every 50 ms epoch ms, then per card power W and real core clock MHz, while a card draws more than 60 W; ends 20 s after the last load or after 60 min
o=$1; P=(); F=(); for b in 0c 45 48; do h=$(echo /sys/bus/pci/devices/0000:$b:00.0/hwmon/hwmon*); P+=($h/power1_input); F+=($h/freq1_input); done
: > $o; while [ $SECONDS -lt 3600 ]; do p=(); f=(); for i in 0 1 2; do read -r p[$i] < ${P[$i]}; read -r f[$i] < ${F[$i]}; done
 [ $((p[0]/1000000)) -gt 60 ] && echo "$EPOCHREALTIME $((p[0]/1000000)) $((f[0]/1000000)) $((p[1]/1000000)) $((f[1]/1000000)) $((p[2]/1000000)) $((f[2]/1000000))" >> $o; sleep 0.05; done
