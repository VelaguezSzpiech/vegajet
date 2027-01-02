# Focused gfx906 check for the lane's straight-line DPP math, not a general ISA verifier.
# DPP src0 must have two intervening wait states after a VALU producer.
import re,sys
bad=seen=0; last={}; tick=0
for n,line in enumerate(open(sys.argv[1]),1):
 if re.match(r'^\w+ <',line):
  kernel=line.split('<')[1].split('>')[0]; last={};tick=0;continue
 op=line.split('//')[0].strip()
 if not op:continue
 if op.startswith('s_nop '):tick+=1+int(op.split()[1],0);continue
 d=re.match(r'v_\w+_dpp\s+v(\d+),\s*v(\d+)\b',op)
 if d:
  seen+=1;src=d[2]
  if src in last and tick-last[src][0]<3:
   print('FAIL',kernel,'producer',last[src][1],'DPP',n,'src0 v'+src,'gap',tick-last[src][0]-1)
   bad+=1
 w=re.match(r'v_\w+\s+v(\d+),',op)
 if w:last[w[1]]=(tick,n)
 tick+=1
assert seen
print(('FAIL' if bad else 'PASS'),seen,'DPP reads checked;',bad,'unsafe')
sys.exit(int(bad>0))
