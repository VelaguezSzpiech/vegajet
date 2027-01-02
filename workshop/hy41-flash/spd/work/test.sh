#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spd/src
b=$DEV_BULK/builds/hy41/s1227b/spd
export TMPDIR=$b/tmp PYTHONPATH=$b/py PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
n=${1:-offline}; shift || :
args=(); if [[ $n != offline ]]; then args=(-m certify --hy41-live --candidate-manifest "../work/$n.json"); fi
exec python3 -B -m pytest -p no:cacheprovider -q -s tests/hy41_sprint --junitxml="../work/$n.junit.xml" --hy41-timings="../work/$n.timings.json" "${args[@]}" "$@"
