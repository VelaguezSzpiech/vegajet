# poll1-count.py BASE.s NEW.s: line requests of a round, from the disassembly: every read of 16 bytes past the caches, with the lanes that are on (exec) and its loop
import re, sys
for p in sys.argv[1:]:
    L = [l for l in open(p).read().splitlines() if '\t' in l]; print(p)
    for i, l in enumerate(L):
        if 'global_load_dwordx4' in l and 'glc slc' in l: print(i, l.split('//')[0].strip(), '| before:', L[i-1].split('//')[0].strip(), '| after:', L[i+1].split('//')[0].strip())
