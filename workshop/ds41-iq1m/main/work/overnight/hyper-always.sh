#!/bin/bash
# Order of the user, 2026-12-25: full MI50 cooling all the time. "on" ends by itself after 480 minutes at most, so it is renewed here every 7 hours, or within 10 minutes when it is no longer on.
last=$(date +%s)
while sleep 600; do s=$(gpuq hyper status 2>/dev/null) || continue; n=$(date +%s)
  if [ $((n-last)) -gt 25200 ] || ! grep -q '^mode on' <<<"$s"; then gpuq hyper on --minutes 480 --reason "The user wants full MI50 cooling all the time (his order in chat, 2026-12-25)" && last=$n; echo "$(date '+%m-%d %T') renewed, before: $(head -1 <<<"$s")"; fi; done
