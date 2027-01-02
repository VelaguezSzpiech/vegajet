#!/bin/sh
# Starts Astra's rounds again when no test or build of its lane is left (paused ones count as left).
busy() { for p in $(pgrep -u $(id -u)); do [ $p = $$ ] && continue; c=$(readlink /proc/$p/cwd); a=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  case "$a" in *resume.sh*) continue;; *check17*|*check.sh*pi/work*|*/pi/work/*test_q4*) return 0;; esac; done 2>/dev/null; return 1; }
while busy; do sleep 10; done
rm -f /srv/dev/projects/qwen4-race/pi/work/STATUS; echo "restart $(date +%T)"; exec /srv/dev/projects/qwen4-race/pi/run.sh
