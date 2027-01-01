#!/bin/bash
# hwlog.sh   Reads only: every 10 s epoch, then per card sclk MHz, mclk MHz, power cap W, TMem C. Changes no setting. Ends after 12 hours.
o=/srv/dev/projects/hy41-flash/hwlog.tsv; D=(); for b in 0c 45 48; do D+=(/sys/bus/pci/devices/0000:$b:00.0); done
while [ $SECONDS -lt 43200 ]; do l=$(date +%s); for d in "${D[@]}"; do h=$(echo $d/hwmon/hwmon*)
  s=$(sed -nE 's/^[0-9]+: ([0-9]+)Mhz \*.*/\1/p' $d/pp_dpm_sclk 2>/dev/null); m=$(sed -nE 's/^[0-9]+: ([0-9]+)Mhz \*.*/\1/p' $d/pp_dpm_mclk 2>/dev/null)
  w=$(cat $h/power1_cap 2>/dev/null); t=; for x in $h/temp*_label; do [ "$(cat $x 2>/dev/null)" = mem ] && t=$(cat ${x%_label}_input 2>/dev/null); done
  l+=$'\t'"${s:--}"$'\t'"${m:--}"$'\t'"$((${w:-0}/1000000))"$'\t'"$((${t:-0}/1000))"; done; echo "$l" >> $o; sleep 10; done
