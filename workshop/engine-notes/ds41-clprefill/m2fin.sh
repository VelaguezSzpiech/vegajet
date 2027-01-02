#!/bin/bash
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/m2; S=$T/merge
eval "$(sed -n '14,$p' $T/build_m2.sh)"
$T/check_m2.sh > $D/check.log 2>&1
