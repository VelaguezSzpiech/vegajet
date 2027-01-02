#!/bin/bash
D=/srv/dev/projects/ds41-iq1m/dsdense/work/trials/bfp24-v2
exec "$D/bench_multi" "$D/base.hsaco" "$D/v2c2.hsaco" "$D/v2c4.hsaco"
