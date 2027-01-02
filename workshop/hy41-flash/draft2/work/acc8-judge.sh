#!/bin/bash
# acc8-judge.sh NAME   rule of proofs/synth-gu64/RULE.md on the dumps of acc8 (the column is called gu64, it is the new arm against the base before gu64)
D=/srv/dev-bulk/builds/hy41
python3 /srv/dev/projects/hy41-flash/synth/work/slide/verdict.py $D/synth/dumps/real29nudge $D/draft2/dumps/$1 | tee /srv/dev/projects/hy41-flash/draft2/work/$1-verdict.log
