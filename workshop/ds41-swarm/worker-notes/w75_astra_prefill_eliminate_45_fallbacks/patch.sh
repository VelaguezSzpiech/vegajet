#!/bin/bash
set -eu
for f in core/ds41_prefill_trunk.hpp core/vm_engine.cpp core/vm_lower_ds41.cpp models/ds41_pack_binder.cpp tests/test_ds41_prefill_safety.cpp; do
 cmp "orig/$f" "../repo/$f"
 diff -u --label "a/$f" --label "b/$f" "orig/$f" "snap/$f" || test $? -eq 1
done >prefill_zero_fallbacks.patch
(cd orig && git apply --check ../prefill_zero_fallbacks.patch)
(cd snap && git apply --check --reverse ../prefill_zero_fallbacks.patch)
