#!/bin/bash
# repeat of mega14-p1200 with 81 repetitions, then the traces of the new selection
cd "$(dirname "$0")"
VJ_DESC="Repeat with double the repetitions: the first run of the reworked single-token expert output step was undecided because the machine was busy" ./mega14r.sh mega14r-p1200 1200; echo "rcR=$?"
VJ_DESC="Launch times of the new best selection for one and six rows, to refresh the critical path used by all forecasts" ./mega14t.sh mega14-trace-p1200 1200 trace; echo "rcT1200=$?"
VJ_DESC="Launch times of the new best selection at a short prompt, to refresh the critical path used by all forecasts" ./mega14t.sh mega14-trace-p16 16 trace; echo "rcT16=$?"
