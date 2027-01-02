#!/bin/bash
cd "$(dirname "$0")"; for m in ${@:-1 0 2}; do ../lim.sh env SIM_WORKERS=3 SUMMARY=$PWD/c$m.json /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/conv.hsaco $m 2>&1 | cut -c1-200 > c$m.txt; done; cat c*.txt
