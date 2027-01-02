#!/usr/bin/env python3
"""decode_stamp.py SRC   16 hex digits over everything in the sources that makes a decoding: core/hy41_step.hpp and core/hy41_rows.hpp with all files they include,
and the parts of the engine between DECODE CODE BEGIN and DECODE CODE END. The decode module and the weights are hashed by the engine itself (--decodings)."""
import hashlib, os, re, sys
S = sys.argv[1]; todo = ['core/hy41_step.hpp', 'core/hy41_rows.hpp']; seen = {}
while todo:
    f = os.path.normpath(todo.pop())
    if f in seen: continue
    b = open(os.path.join(S, f), 'rb').read(); seen[f] = hashlib.sha256(b).hexdigest()
    for i in re.findall(rb'^\s*#\s*include\s*"([^"]+)"', b, re.M):
        i = i.decode(); c = [x for x in (i, os.path.join(os.path.dirname(f), i), 'include/' + i) if os.path.exists(os.path.join(S, x))]
        if not c: sys.exit('decode_stamp: %s includes %s, not found' % (f, i))
        todo.append(c[0])
e = open(os.path.join(S, 'tools/hy41_prefill_engine.cpp')).read(); parts = re.findall(r'// DECODE CODE BEGIN[^\n]*\n(.*?)// DECODE CODE END', e, re.S)
if len(parts) != 3 or e.count('DECODE CODE BEGIN') != 3 or e.count('DECODE CODE END') != 3 or 'decode_logits = [&]' not in parts[2] or 'reset_caches = [&]' not in parts[0] or 'read_caches = [&]' not in parts[1]: sys.exit('decode_stamp: marks in the engine are not as expected')
if '-v' in sys.argv: print('\n'.join(sorted(seen)), file=sys.stderr)
print(hashlib.sha256((''.join('%s %s\n' % x for x in sorted(seen.items())) + '\0'.join(parts)).encode()).hexdigest()[:16])
