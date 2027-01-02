#!/bin/bash
# j.sh NAME 'SETS' : judge in the background with 3 workers
cd /srv/dev/projects/irongate/simdev; CAP=${CAP:-45000000} /srv/dev-bulk/irongate/scripts/run.sh python3 -B judge_model.py "$2" > /srv/dev-bulk/irongate/judge/$1.log 2>&1; echo done >> /srv/dev-bulk/irongate/judge/$1.log
