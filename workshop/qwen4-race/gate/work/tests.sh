#!/bin/bash
cd /srv/dev/projects/qwen4-race/gate/math_engine
for t in tests/test_*.py; do echo "$t $(../work/p.sh python3 -B -m unittest $t 2>&1 | grep -E '^Ran|^OK|FAILED|^ERROR|^FAIL|Error' | tr '\n' ' ')"; done
