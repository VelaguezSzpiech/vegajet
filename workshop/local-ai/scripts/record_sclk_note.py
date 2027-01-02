#!/usr/bin/env python3
"""Record that 990 mV caps decode SCLK (~-7 %) without throughput effect."""
V = '$MNT/coding/projects/vegajet-v011-integration/tp-x16/bench/tp2-x16/README.md'
old = 'pp tok/s unchanged, so prefill at 150 W is not limited by that SCLK. Raw decode is memory-bound (no change).'
new = ('pp tok/s unchanged, so prefill at 150 W is not limited by that SCLK. Raw decode mean SCLK 0c/48 fell from '
       '1555/1519 to 1446/1400 MHz (about -7 %): the 990 mV V/F limit caps decode clocks, with no throughput effect '
       'because decode is memory-bound. A 975 mV step would only deepen that cap; not recommended.')
s = open(V).read(); assert old in s; open(V, 'w').write(s.replace(old, new))
add = (' Decode SCLK is capped by the 990 mV V/F limit (mean 1446/1400 vs 1555/1519 MHz, about -7 %) with no tok/s effect '
       '(memory-bound); 975 mV would deepen the cap and is not recommended.')
for p in ['$HOME/Downloads/mi50-changelog-and-findings-2026-11-26.md', '$HOME/local-ai/docs/system/mi50-changelog-and-findings-2026-11-26.md']:
    s = open(p).read()
    key = 'per-card truth is the pp_table readback.'
    if add not in s:
        assert key in s; s = s.replace(key, key + add, 1)
    open(p, 'w').write(s)
print('ok')
