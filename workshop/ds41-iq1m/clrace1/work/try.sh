#!/bin/bash
# waits until no combined run waits, then one submission
cd "$(dirname "$0")"
for i in $(seq 60); do
  if ! gpuq status 2>/dev/null | grep -qE '"purpose": "lane-(clmega|clint)-'; then "$@"; rc=$?; [ $rc = 5 ] || exit $rc; fi; sleep 30; done; exit 5
