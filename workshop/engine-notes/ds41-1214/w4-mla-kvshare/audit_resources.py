"""Parse hipcc -Rpass-analysis=kernel-resource-usage output into a table + JSON; exit 1 if any scratch/spill."""
import json, re, subprocess, sys
src, dst = sys.argv[1], sys.argv[2]
rows, cur = [], None
for l in open(src).read().splitlines():
    m = re.search(r'Function Name: (\S+)', l)
    if m:
        cur = {'fn': subprocess.run(['c++filt', m.group(1)], capture_output=True, text=True).stdout.strip()}
        rows.append(cur); continue
    if cur is not None and 'remark:' in l and 'Rpass' in l:
        body = l.split('remark:', 1)[1].rsplit(' [-Rpass', 1)[0].strip()
        k, _, v = body.rpartition(': ')
        if v.isdigit(): cur[k] = int(v)
        elif v in ('True', 'False'): cur[k] = v == 'True'
bad = 0
for r in rows:
    name = re.sub(r'\(.*', '', r['fn'])
    print(f"{name:42s} VGPR={r['VGPRs']:>3} SGPR={r['SGPRs']:>3} AGPR={r.get('AGPRs')} scratch={r['ScratchSize [bytes/lane]']} "
          f"LDS={r['LDS Size [bytes/block]']} occ={r['Occupancy [waves/SIMD]']} "
          f"spillV={r.get('VGPRs Spill')} spillS={r.get('SGPRs Spill')}")
    if r['ScratchSize [bytes/lane]'] or r.get('VGPRs Spill') or r.get('SGPRs Spill'): bad += 1
json.dump(rows, open(dst, 'w'), indent=1)
print("keys:", sorted(rows[0]))
sys.exit(1 if bad else 0)
