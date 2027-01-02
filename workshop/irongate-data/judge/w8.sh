cd /srv/dev/projects/irongate/simdev; export CAP=30000000; J=/srv/dev-bulk/irongate/judge
/srv/dev-bulk/irongate/scripts/run.sh python3 -B judge_model.py "[{},{'sm_port':4,'sm_map':1,'sm_miss':4},{'sm_port':4,'sm_map':1,'sm_miss':10},{'sm_port':16,'sm_map':1,'sm_miss':4,'sm_bytes':4}]" > $J/w8.log 2>&1; echo done >> $J/w8.log
