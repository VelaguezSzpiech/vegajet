#!/bin/bash
set -u
for v; do
 ./score.sh "$v" >"$v.log" 2>&1; rc=$?; echo "$(date +%T) $v $rc $(tail -1 "$v.log")"
done
