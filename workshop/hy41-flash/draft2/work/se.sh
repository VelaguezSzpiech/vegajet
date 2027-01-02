#!/bin/bash
cd /srv/dev/projects/hy41-flash/draft2/work; for t in tool en code; do timeout 900 ../../sim.sh /srv/dev/opt/faster-whisper/bin/python3 -B screen_eval.py $t; done > screen_eval.log 2>&1
