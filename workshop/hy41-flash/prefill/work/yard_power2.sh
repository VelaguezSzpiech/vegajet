#!/bin/bash
# yard_power.sh PROGRAM   100 made-up engines with every kind of error, then 300 more sound ones. Finished engines are kept: a block that is stopped runs again with only what is missing.
W=/srv/dev/projects/hy41-flash/prefill/work; L=$W/yard_power2.log; touch $L
for s in $(seq 1 10 91); do k=$(grep -c "^RUN [0-9]* | head off by 10" $L); for try in 1 2; do miss=; for e in $(seq $s $((s + 9))); do grep -q "^RUN $e | head off by 10" $L || miss+=" $e"; done; [ -n "$miss" ] || break
  if [ $(echo $miss | wc -w) = 10 ]; then $W/../../heavy.sh timeout 6000 $1 power 15 10 $s 4 2>> $L > /dev/null || echo "rc $? at $s"; else for e in $miss; do $W/../../heavy.sh timeout 6000 $1 power 15 1 $e 2 2>> $L > /dev/null || echo "rc $? at $e"; done; fi; done; done
echo "power done $(date +%T)"; for s in $(seq 101 25 376); do $W/../../heavy.sh timeout 6000 $1 sound 15 25 $s 4 2>> $L > /dev/null || echo "rc $? at $s"; done; echo "sound done $(date +%T)"; python3 -I $W/yard_power2.py $L
