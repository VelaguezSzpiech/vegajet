# known.py FILE.s: opcodes the simulator's fast core does not list (names compared without _e32/_e64/_dpp/_sdwa)
import re, sys
emu = open('/srv/dev/projects/irongate/sim/emu.cpp').read()
have = {re.sub(r'_(e32|e64|sdwa|dpp)$', '', x) for x in re.findall(r'X\((\w+)\)', emu)}
seen = {}
for l in open(sys.argv[1]):
    m = re.match(r'\s+([a-z]\w+)', l)
    if m and '//' in l: seen.setdefault(m.group(1), []).append(l.split('//')[1].strip()[:12])
for op, at in sorted(seen.items()):
    b = re.sub(r'_(e32|e64|sdwa|dpp)$', '', op)
    if b not in have and not re.match(r'(ds_(read|write)|global_|s_load|buffer_|v_cmpx?_\w+_[fiu](16|32|64)$|s_waitcnt)', b): print(op, len(at), at[:3])
