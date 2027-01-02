#!/bin/bash
# go.sh LOG CMD...   one run inside a slot that the caller holds (sim.sh all.sh)
L=$1; shift; timeout 1200 "$@" > $L 2>&1; echo "rc=$?" >> $L
