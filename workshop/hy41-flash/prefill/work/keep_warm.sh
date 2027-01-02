#!/bin/bash
# keep_warm.sh   reads the kept decodings of engine_v13 every 20 s while a chain runs, so that they stay in memory. In memory it costs nothing. Without it the parts h, i, j of 2026-12-26 read them for 16 to 54 s and got nowhere.
while pgrep -f '^/bin/bash (/srv/dev/projects/hy41-flash/prefill/work/|\./)chain1[35]b?\.sh' > /dev/null; do find /srv/dev-bulk/builds/hy41/prefill/state13 /srv/dev-bulk/builds/hy41/prefill/state15 -xdev -type f -print0 2>/dev/null | xargs -0r cat > /dev/null 2>&1; sleep 20; done; echo "chain gone $(date +%T)"
