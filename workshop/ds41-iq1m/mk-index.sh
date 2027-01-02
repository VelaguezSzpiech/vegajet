#!/bin/bash
# Writes TOOLS-AND-LOGS.md: every diagnostic log and tool of this project, newest first. Run by pi-lane.sh before each round.
R=/srv/dev/projects/ds41-iq1m; V=/srv/dev-bulk/vj-ds41-swarm; cd $R; o=$(mktemp -p $R .idx.XXXX)
{ echo "# Tools and logs. All readable. mri.tsv = per-tag card times of a real decode run; *.log in main/work/tNN = card runs of kernels."
echo; echo "## MRI and X-Ray: how to use"; echo "main/src/tools/{vj_mri_diagnose.py,vj_mri_kernel.py,vj_xray.py,vj_xray_shapes.py,ram_t1_mri.py,mri/}, docs main/src/docs/VJ_XRAY.md, skill vegajet-workflow-and-mri (references/mri/playbook.md)"
echo; echo "## MRI logs"; find main/work iq1s/work flow/work attn/work experts/work astra/work -maxdepth 4 \( -name 'mri*.tsv' -o -name '*mri*.log' -o -name '*xray*.json' -o -name '*xray*.log' \) -printf '%T@ %TY-%Tm-%Td %TH:%TM %9s %p\n' 2>/dev/null | sort -rn | cut -d' ' -f2-
echo; echo "## Card and scoring logs"; find main/work iq1s/work */work/cards -maxdepth 3 -name '*.log' -size +0 -not -path '*/gen/*' -not -path '*/CMakeFiles/*' -printf '%T@ %TY-%Tm-%Td %TH:%TM %9s %p\n' 2>/dev/null | sort -rn | cut -d' ' -f2- | head -150
echo; echo "## Earlier work on the DSpark draft and the swarm (read only)"; find $V -maxdepth 2 \( -iname '*mri*' -o -iname '*xray*' -o -iname '*dspark*' -o -iname '*lesson*' \) 2>/dev/null | head -80
echo; echo "## Iron Rule tools"; ls -d $PWD/gate/*.py $PWD/gate/math_engine/iron-rule $PWD/gate/math_engine/tools/*.py
echo; echo "## Engine tools (main/src/tools)"; ls main/src/tools | tr '\n' ' '
echo; echo; echo "## Notes and proofs of all lanes"; ls -d */work/NOTES.md */work/TRIALS.md CARD-LOG.tsv */src/proofs 2>/dev/null; } > $o; chmod 644 $o; mv $o TOOLS-AND-LOGS.md
