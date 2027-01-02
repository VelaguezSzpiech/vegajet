#!/usr/bin/env python3
"""per_launch.py RUN.jsonl   every launch of the k-row down probe with the simulator's own time (no host clock) and where the time goes"""
import json, struct, sys
print(f"{'kernel':32s} k {'us':>7s}  arithm local loads memory(MB)  stall/wave: memory local us   last start")
for x in open(sys.argv[1]):
    r = json.loads(x); n = r.get('name', '?')
    if 'memcpy' in n: continue
    if 'error' in r: print(n, r['error']); continue
    k = struct.unpack_from('<I', bytes.fromhex(r['args']), 64)[0] if 'down_rows' in n else struct.unpack_from('<I', bytes.fromhex(r['args']), 56)[0] if 'gu_rows' in n else 1; w = r['groups'] * r['block'][0] // 64; c = r['us'] * 1725
    print(f"{n:32s} {k} {r['us']:7.2f}  {100*r['alu']*4.24/240/c:5.0f}% {100*r['lds']/60/c:4.0f}% {100*r['ta']/60/c:4.0f}% {100*r['dram_b']/560/c:4.0f}% {r['dram_b']/1e6:5.1f}   {r['stall_mem']/w/1725:5.1f} {r['stall_lds']/w/1725:5.1f}   {r['start_us']:.1f}")
