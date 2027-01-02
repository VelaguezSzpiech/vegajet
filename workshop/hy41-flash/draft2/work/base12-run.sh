#!/bin/bash
# base12-run.sh NAME   reference of the release build eng31 (1e9e7784) on code, en, de, tool and the copy-edit text, one arm, no speed claim. Coordinator only.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng31; n=$1; [ -n "$n" ] || exit 2; cd $R/draft2/work; . ./climb9-vars.sh
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
echo "56b60d26d9626ed99c291f997201e5a93bd02442299cc0ae1e9698572415b803  $O/hy41_engine" | sha256sum -c --quiet || { echo "not the program that was checked"; exit 3; }
for i in "${!ENG[@]}"; do [ "${ENG[$i]}" = "$A9" ] && ENG[$i]=$O8; done
exec $R/card.sh -d "Records the reference output and speed of today's build on five texts, including a copy edit, so new versions can be compared with it" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/draft2/work/warm50.sh $R/memguard.sh 20 $O/hy41_engine "${ENG[@]}" --case edits:$R/draft2/work/edits.i32:300:
