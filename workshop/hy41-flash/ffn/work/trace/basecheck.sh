#!/bin/bash
# basecheck.sh [REF]   way 26 of the trace engine is still split's newest: neither split's branch nor the head of split's worktree (or REF, for the test) differs from the base in code, kernels, engine. Reads only.
T=/srv/dev-bulk/builds/hy41/ffn/trace; P=/srv/dev-bulk/builds/hy41/split9/pw; BASE=caad854347981ef202e8f21217e0fa2efd3de920
git -C $T merge-base --is-ancestor $BASE HEAD || { echo "the trace engine does not stand on $BASE"; exit 1; }
for r in ${1:-hy41/split-bundle30 $(git -C $P rev-parse HEAD)}; do h=$(git -C $P rev-parse --verify -q "$r^{commit}") || { echo "split's commit $r not found"; exit 1; }
  git -C $P merge-base --is-ancestor $BASE $h || { echo "split's $r (${h:0:8}) no longer contains ${BASE:0:8}"; exit 1; }
  git -C $P diff --quiet $BASE $h -- core ops tools include tests || { echo "way 26 has changed since ${BASE:0:8}: $r is ${h:0:8}, changed: $(git -C $P diff --name-only $BASE $h -- core ops tools include tests | tr '\n' ' ')"; exit 1; }
  echo "base ${BASE:0:8} = split's $r (${h:0:8}) in core, ops, tools, include, tests"; done
