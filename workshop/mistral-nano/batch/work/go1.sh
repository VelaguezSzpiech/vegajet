W=/srv/dev-bulk/builds/m5n; Q="sh $W/wins/work/gq.sh"
cd $W/mtpfast/work; $Q m5n-live-B 298 sh liveB.sh; tail -1 liveB.log | cut -c1-120
cd $W/batch/work; $Q m5n-prof-rows 260 sh prof.sh; tail -1 prof.log | cut -c1-120
