#!/bin/sh
# c.sh "message": commit what is staged
cd /srv/dev-bulk/builds/m5n/mtpfast/src
GIT_AUTHOR_NAME="VegaJet Coordinator" GIT_COMMITTER_NAME="VegaJet Coordinator" GIT_AUTHOR_EMAIL=vegajet@local GIT_COMMITTER_EMAIL=vegajet@local git commit -q -m "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" && git log --oneline -1
