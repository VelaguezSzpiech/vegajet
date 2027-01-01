#!/bin/bash
# queue.sh GO-ARGS...: tries go.sh again while the combined run goes first or RAM is short; VJ_DESC must be set
cd $(dirname $0)
for i in $(seq 1 400); do ./go.sh "$@" > cards/$2.go 2>&1; grep -q 'goes first\|has .* waiting\|GiB of RAM free' cards/$2.go || break; sleep 15; done; cat cards/$2.go
