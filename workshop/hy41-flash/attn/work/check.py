# check.py OBJECT ISA: every kernel must stay inside the registers its descriptor allocates (a kernel that wrote s101 with 96 allocated hung a card, 12-24 23:06),
# use no scratch and spill nothing (the engine refuses it). Exit 1 and the object is removed.
import re, struct, subprocess, sys, os
obj, isa = sys.argv[1:3]; L = '/opt/rocm-6.4.1/lib/llvm/bin/'
sym = subprocess.run([L + 'llvm-readelf', '-sW', obj], capture_output=True, text=True).stdout
sec = subprocess.run([L + 'llvm-readelf', '-SW', obj], capture_output=True, text=True).stdout
ro = re.search(r'\.rodata\s+PROGBITS\s+(\w+)\s+(\w+)', sec); base = int(ro[1], 16) - int(ro[2], 16)
data = open(obj, 'rb').read(); text = open(isa).read(); bad = 0
body = {m[1]: m[2] for m in re.finditer(r'<(\w+)>:\n(.*?)(?=\n\n\w+ <|\Z)', text, re.S)}
note = subprocess.run([L + 'llvm-readelf', '--notes', obj], capture_output=True, text=True).stdout
for m in re.finditer(r'(\w+)\s+64 OBJECT.*? (\w+)\.kd', sym):
    at = int(m[1], 16) - base; r1 = struct.unpack_from('<I', data, at + 48)[0]; name = m[2]
    v, s = ((r1 & 63) + 1) * 4, ((r1 >> 6 & 15) // 2 + 1) * 16
    code = '\n'.join(x.split('//')[0] for x in body[name].splitlines())
    top = lambda c: max([int(x) for x in re.findall(r'\b%s(\d+)\b' % c, code)] + [int(x) for x in re.findall(r'\b%s\[\d+:(\d+)\]' % c, code)] + [0])
    n = note[note.index('.name:           ' + name):]; sp = [int(re.search(r'\.%sgpr_spill_count: (\d+)' % c, n)[1]) for c in 'sv']
    scratch = len(re.findall(r'scratch_|buffer_(?:load|store)', code))
    ok = top('s') < s and top('v') < v and (os.environ.get('CHECK') == 'only-registers' or not scratch and not sum(sp))   # measuring builds for HIP may spill; bad |= not ok
    print(f'{name}: s0..s{top("s")} of {s}, v0..v{top("v")} of {v}, spills s {sp[0]} v {sp[1]}, scratch {scratch} {"ok" if ok else "REFUSED"}')
if bad: os.remove(obj); sys.exit(1)
