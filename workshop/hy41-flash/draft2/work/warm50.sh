#!/bin/bash
# warm50.sh COMMAND...   inside the card lease: starts COMMAND only if the memory of all three cards is at 50 C or less; waits at most 12 s for it, else exit 6 without touching a card
t(){ m=0; for b in 0c 45 48; do read -r v < $(echo /sys/bus/pci/devices/0000:$b:00.0/hwmon/hwmon*/temp3_input) || return 1; [[ $v =~ ^[0-9]+$ ]] || return 1; [ $v -gt $m ] && m=$v; done; echo $m; }
for i in $(seq 7); do v=$(t) || { echo "warm50: temperature not readable, not started"; exit 6; }; [ "$v" -le 50000 ] && { echo "warm50: hottest memory $((v/1000)) C, start"; exec "$@"; }; [ $i -lt 7 ] && sleep 2; done
echo "warm50: hottest memory $((v/1000)) C, above 50: not started"; exit 6
