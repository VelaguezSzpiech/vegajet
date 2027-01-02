#!/bin/bash
D=/srv/dev/projects/ds41-iq1m/dsdense/work/trials/q5waves
exec "$D/probe_b5" "$D/w0.hsaco:256" "$D/w1280.hsaco:256" "$D/w3840.hsaco:256" "$D/w6912.hsaco:256"
