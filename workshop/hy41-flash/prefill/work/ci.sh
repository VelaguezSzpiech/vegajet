#!/bin/bash
# ci.sh "message": commit all of the lane's source as the project identity
cd /srv/dev/projects/hy41-flash/prefill/src && git add -A && git -c user.name="VegaJet Coordinator" -c user.email=vegajet@local commit -qm "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" && git log --oneline | head -1
