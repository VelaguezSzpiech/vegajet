cd /srv/dev/projects/irongate/simdev; export CAP=30000000; J=/srv/dev-bulk/irongate/judge; B="sm_map=1,sm_port=2,sm_ret=.25,sm_miss=6"
SIM_WORKERS=2 /srv/dev-bulk/irongate/scripts/run.sh python3 -B judge_model.py "[dict($B,lat_sm=60),dict($B,lat_sm=45),dict(sm_map=1,sm_port=2,sm_miss=6)]" > $J/s3.log 2>&1; echo done >> $J/s3.log
