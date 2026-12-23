#!/usr/bin/env bash
# Run from the npm project root. Never remove a pre-existing marker.
set -euo pipefail
if (( $# != 2 )) || [[ -z $1 || -z $2 ]]; then
  echo "Usage: $0 MARKER 'src/**/*.test.ts'" >&2
  exit 2
fi
marker=$1
if [[ -e $marker || -L $marker ]]; then
  echo "Marker already exists: $marker" >&2
  exit 2
fi

shopt -s globstar nullglob
# Expand only the caller's glob, without word splitting or eval.
IFS=
pattern=$2
files=( $pattern )
echo "Found ${#files[@]} test files"
for file in "${files[@]}"; do
  status=0
  npm test -- "$file" || status=$?
  if [[ -e $marker || -L $marker ]]; then
    echo "FOUND POLLUTER: $file"
    exit "$status"
  fi
  if (( status )); then
    echo "Test failed before creating the marker: $file" >&2
    exit "$status"
  fi
done
echo 'No polluter found'
