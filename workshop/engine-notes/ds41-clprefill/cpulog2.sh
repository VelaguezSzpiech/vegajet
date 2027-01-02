#!/bin/bash
# collects the CPU checks of draft2; verdicts as the programs give them
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; W=/srv/dev/projects/ds41-iq1m/clprefill/work
echo "CPU checks of iq1m/clprefill-prose2 $(cut -c1-8 $T/draft2/commit), uncommitted bytes $(wc -c < $T/draft2/diff), $(date '+%F %H:%M')"; cat $T/draft2/tests.log
echo "Launch lists, 1 to 6 rows at 12,480 / 262,200 / 1,047,920, today's arm against build draft1 (the one of prose1)."
echo "The whole-file comparison in $T/draft2/lists.log says NOT identical in all 18 cases: 3 header lines, one buffer per card is 151,552 bytes larger (partial sums of down_toks for six rows instead of one: 153,600 bytes, in whole pages). Compared here: all launch lines, and the headers apart."
cat $T/draft2/lists2cmp.log
echo "Both arms, order / lost data / bounds, and arms taking turns:"; sed -E "s/^([0-9.]+) strict today = draft1: .*, launches PASS/\1 computing launches PASS/" $T/draft2/lists.log
cd $W; echo "reader: $(python3 prose2_read.py test)"; ./prose2.sh --cpu
