#!/bin/bash
# ci.sh MESSAGE: commit everything staged
cd /srv/dev/projects/ds41-iq1m/cldense/src && git -c user.name="VegaJet Coordinator" -c user.email=vegajet@local commit -q -m "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: <session-link> && git log --oneline -1
