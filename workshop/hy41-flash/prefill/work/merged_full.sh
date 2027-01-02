#!/bin/bash
# merged_full.sh   CPU only: stand-in builds, real build, all checks
cd /srv/dev/projects/hy41-flash/prefill/work; ./merged_release.sh build && ./merged_build.sh prompt merged prompt_p merged_p && ./merged_real.sh && ./merged_checks.sh; echo "FULL rc=$?"
