#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
[ "$b/checkshared" -nt tests/test_hy41_draft_shared.cpp ]
[ "$b/checkshared" -nt ops/kernels/vj_hy41_draft_shared.hip ]
[ "$b/shared_probe" -nt tools/hy41_draft_shared_probe.cpp ]
[ "$b/shared.hsaco" -nt ops/kernels/vj_hy41_draft_shared.hip ]
file=(/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of*.gguf)
[ ${#file[@]} = 1 ]
offset=$(OPENBLAS_NUM_THREADS=1 nice -n19 ionice -c3 python3 -B -c 'import sys;sys.path.insert(0,"tools");import hy41_dfly_ref as r;print(r.Target(sys.argv[1])._tensor("output.weight",30)[1])' "${file[0]}")
nice -n19 ionice -c3 "$b/checkshared" "${file[0]}" "$offset"
sha256sum "$b/shared.hsaco" "$b/shared_probe"
