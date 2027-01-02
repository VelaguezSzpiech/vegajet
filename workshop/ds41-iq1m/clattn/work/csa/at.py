# at.py FILE.s OFFSET: instructions around a byte offset from the start of the text
import re, sys
off = int(sys.argv[2]); base = None
for l in open(sys.argv[1]):
    m = re.search(r'// ([0-9A-F]{12}):', l)
    if not m: continue
    a = int(m.group(1), 16)
    if base is None: base = a
    if abs(a - base - off) <= 24: print(a - base, l.strip())
