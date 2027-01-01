#!/bin/bash
# Before/after runs of the sum tables: the pair at 16 first, then the pair at 1200.
S=/srv/dev/projects/ds41-iq1m/main/work/overnight/submit.sh
$S clunlock st16-off q.sh pl2 16 0 st16-off "Comparison run: time of one decode step at 16 tokens of context with today's expert weight layout" & sleep 5
$S clunlock st16-on q.sh pl2 16 1 st16-on "Checks whether precomputed sums for the expert weights make a decode step at 16 tokens of context faster with exact results" & wait
grep -q 'prefill comparison PASS' /srv/dev/projects/ds41-iq1m/clunlock/work/cards/st16-on.log || { echo "sum tables at 16 did not pass: 1200 not submitted"; exit 1; }
$S clunlock st1200-off q.sh pl2 1200 0 st1200-off "Comparison run: time of one decode step at 1,200 tokens of context with today's expert weight layout" & sleep 5
$S clunlock st1200-on q.sh pl2 1200 1 st1200-on "Checks whether precomputed sums for the expert weights make a decode step at 1,200 tokens of context faster with exact results" & wait
