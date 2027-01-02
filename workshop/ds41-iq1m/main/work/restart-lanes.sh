#!/bin/bash
# starts every stopped lane once the provider limit has reset (argument: clock time)
cd /srv/dev/projects/ds41-iq1m; T=$(date -d "$1" +%s); while [ $(date +%s) -lt $T ]; do sleep 20; done
for l in flow attn csa experts xdown astra dspark dshead dsdense dsmoe; do
  systemctl --user is-active -q ds41-lane-$l.service && continue; systemctl --user is-active -q ds41-lane-$l.scope && continue
  systemctl --user reset-failed ds41-lane-$l 2>/dev/null
  systemd-run --user --collect --unit=ds41-lane-$l -p MemoryMax=6G -p MemorySwapMax=0 -p Nice=19 -p StandardOutput=append:$PWD/$l/work/lane.out -p StandardError=append:$PWD/$l/work/lane.out $PWD/pi-lane.sh $l work >/dev/null 2>&1; sleep 3
done
sleep 40; for l in flow attn csa experts xdown astra dspark dshead dsdense dsmoe; do echo "$l $(systemctl --user is-active ds41-lane-$l.service ds41-lane-$l.scope | tr "\n" " ")"; done
