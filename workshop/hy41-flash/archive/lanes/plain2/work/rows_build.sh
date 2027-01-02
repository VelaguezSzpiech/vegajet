#!/bin/bash
# modules of the k-row router and choice, same tools and flags as split_first2 and split_pick2
set -e; cd /srv/dev/projects/hy41-flash/plain2/src; O=/srv/dev-bulk/builds/hy41/plain2/rows; mkdir -p $O/mod $O/isa; export TMPDIR=$O
eval "$(sed -n '/^OLD=/p;/^one() {/,/^    echo .*}$/p' tools/hy41_split_build.sh)"
CONTRACT=fast one vj_hy41_split_first2_rows $OLD -DVJ_HY_VGPR=48
one vj_hy41_split_pick2_rows $OLD
# the one-row modules must not change through the new macros
CONTRACT=fast one vj_hy41_split_first2 $OLD -DVJ_HY_VGPR=48; one vj_hy41_split_pick2 $OLD
