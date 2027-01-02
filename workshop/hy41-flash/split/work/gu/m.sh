#!/bin/bash
cd /srv/dev/projects/hy41-flash/split/work/gu; ks=$1; shift; for n in "$@"; do timeout 900 python3 -B gu.py /srv/dev-bulk/builds/hy41/split9/gu/$n.hsaco vj_hy41_gu_s64_rows_${F:-23}_o $ks; done
