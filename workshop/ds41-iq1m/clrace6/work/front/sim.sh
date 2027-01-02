#!/bin/bash
# sim.sh LOG PROGRAM ARGS: forecast, output to LOG
. /srv/dev/projects/ds41-iq1m/clrace6/work/front/env.sh; cd $FD; l=$1; shift
timeout ${SIM_WAIT:-3600} $R $F "$@" > $l 2>&1; echo "rc=$?" >> $l; grep -vE "^forecast" $l | tail -${T:-14}
