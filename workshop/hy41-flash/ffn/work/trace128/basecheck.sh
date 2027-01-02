#!/bin/bash
# basecheck.sh [REF]   way 31 of the trace engine is still plain's newest: neither plain's branch nor the head of plain's worktree (or REF, for the test) differs from the base in code, kernels, engine. Reads only.
T=/srv/dev-bulk/builds/hy41/ffn/trace128; P=/srv/dev-bulk/builds/hy41/plain/way31; BASE=8c01a7298f53cd8ec159ea18b16e3d68d24b5434
git -C $T merge-base --is-ancestor $BASE HEAD || { echo "the trace engine does not stand on $BASE"; exit 1; }
for r in ${1:-hy41/plain-way31 $(git -C $P rev-parse HEAD)}; do h=$(git -C $P rev-parse --verify -q "$r^{commit}") || { echo "plain's commit $r not found"; exit 1; }
  git -C $P merge-base --is-ancestor $BASE $h || { echo "plain's $r (${h:0:8}) no longer contains ${BASE:0:8}"; exit 1; }
  git -C $P diff --quiet $BASE $h -- core ops tools include tests || { echo "way 31 has changed since ${BASE:0:8}: $r is ${h:0:8}, changed: $(git -C $P diff --name-only $BASE $h -- core ops tools include tests | tr '\n' ' ')"; exit 1; }
  echo "base ${BASE:0:8} = plain's $r (${h:0:8}) in core, ops, tools, include, tests"; done
