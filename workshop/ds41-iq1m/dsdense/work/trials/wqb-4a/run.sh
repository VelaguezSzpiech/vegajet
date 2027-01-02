#!/bin/bash
D=/srv/dev/projects/ds41-iq1m/dsdense/work/trials/wqb-4a
exec "$D/bench_wqb4" "$D/base.hsaco" "$D/s64s.hsaco" "$D/s64h.hsaco" "$D/s64w.hsaco"
