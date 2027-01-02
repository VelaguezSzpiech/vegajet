cd /srv/dev/projects/irongate/simdev; export CAP=30000000; J=/srv/dev-bulk/irongate/judge; B="sm_map=1,sm_port=2,sm_ret=.25,sm_miss=6"
/srv/dev-bulk/irongate/scripts/run.sh python3 -B judge_model.py "[dict($B,lat_sm=60),dict($B,lat_sm=45),dict($B,lat_sm=60,fair=1)]" > $J/s4.log 2>&1; echo done >> $J/s4.log
