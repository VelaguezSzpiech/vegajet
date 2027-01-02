#!/bin/bash
# keeps agents, compilers and simulations of the DeepSeek engine on cores 0-8, so that cores 9-11 (own cache block) stay free for the engine on the cards
C=0-8,12-20; B=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice
for g in $B/ds41-lane-*; do for p in $(cat $g/cgroup.procs 2>/dev/null); do taskset -a -c -p $C $p >/dev/null 2>&1; done; done
for p in "$@"; do for q in $p $(pgrep -P $p) ; do taskset -a -c -p $C $q >/dev/null 2>&1; done; done
