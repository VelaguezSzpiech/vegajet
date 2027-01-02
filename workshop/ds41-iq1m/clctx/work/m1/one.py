"""one.py : floors of the one-row pass with the rules of draft.py (matrices at the limit; other launches halved; other launches at 3.1 us), base with p8 rates."""
import re
s=open('m1/draft.py').read()
s=s.replace("MIX={2:9,3:20,4:12,5:8,6:4}","MIX={1:1}").replace("if m==6 else (R2+","if m==1 else (R2+").replace(".tsv','6','1')",".tsv','1','1')").replace("/53","/1")
s=s.replace("GU={2:","GU={1:1.,2:").replace("IDX={2:","IDX={1:1056,2:").replace("return min(v,TOK[q][m]+GAP[q])","return v").replace("at 2 / 3 / 4 / 5 / 6 rows, then the mix","at one row, twice")
s=s.replace("mix6=lambda k:m==6 and","mix6=lambda k:False and")
assert ".tsv','1','1')" in s
open('m1/_one.py','w').write(s)
