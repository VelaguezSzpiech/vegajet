#!/bin/bash
# modsame.sh A B   are all kernel modules of build folders A and B byte-equal? Prints every hash.
B=/srv/dev-bulk/builds/hy41/prefill; h() { (cd $B/$1/mod && find . -type f -name '*.hsaco' -print0 | sort -z | xargs -0 sha256sum); }
[ "$(h $1 | wc -l)" -gt 0 ] || { echo "no modules in $1"; exit 3; }
if diff <(h $1) <(h $2); then h $1 | cut -c1-16,65-; echo "MODULES of $1 and $2: $(h $1 | wc -l) files, byte-equal"; else echo "MODULES DIFFER"; exit 5; fi
