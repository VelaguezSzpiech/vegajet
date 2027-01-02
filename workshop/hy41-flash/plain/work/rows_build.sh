#!/bin/bash
# rows_build.sh   the k-row builds of the mixing site: today's, duo, relay
cd /srv/dev-bulk/builds/hy41/plain/w-rows; export OUT=/srv/dev-bulk/builds/hy41/plain/rows; mkdir -p $OUT/mod
for n in ${@:-site4_rows64_duo site4_rows64_relay}; do ONLY=$n tools/hy41_ffn_build.sh kernels 2>&1 | grep -vE "^$" | cut -c1-300; done
