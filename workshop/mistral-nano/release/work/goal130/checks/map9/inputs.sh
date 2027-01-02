#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
sha256sum ../../{budget,budget.cpp,conf.hpp,gen9.py,bbudget,budget-check,budget-launch,budget-measure.py,budget-wave,lex/choice.inc,lex/family.py,lex/english.ids,lex/mixed.ids,lex/ascii.ids,sparse7/teacher1.f32,sparse7/teacher3.f32} ../../../wave/freq64.ids ../../../ten100.xSt4H2/{truth.i32,stock.f32} /usr/share/dict/american-english /srv/dev-bulk/builds/m5n/engine/work/tekken.json > source.sha256
sha256sum ../../fullset/*.co >modules.sha256
test "$(wc -l <modules.sha256)" = 121
