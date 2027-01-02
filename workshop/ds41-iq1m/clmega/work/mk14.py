s=open('mega14.sh').read()
t=s.replace('m1=0x1f597ffe,0x5f597ffe,0xdf597ffe\nm6=0x5f5b5ffe,0x5f5b5ffe,0x5f5b5ffe','m1=0xdf597ffe\nm6=0x5f5b5ffe').replace('VJ_FLOW_ARMS=3','VJ_FLOW_ARMS=1').replace('VJ_IQ_SWEEP_REPS=3 VJ_STEP','VJ_IQ_SWEEP_REPS=9 VJ_STEP').replace('VJ_IQ_SWEEP_M=1 ','VJ_IQ_SWEEP_M=1,6 ')
t=t.replace(t.split('\n')[1],'# mega14t.sh --cpu|NAME 16|1200 trace   one arm: best selection of mega14 (one row 0xdf597ffe, six rows 0x5f5b5ffe), 9 untraced steps and the traced ones.')
assert t.count('m1=0xdf597ffe\n')==1 and 'SWEEP_M=1,6' in t and 'ARMS=1' in t and 'REPS=9' in t
open('mega14t.sh','w').write(t)
r=s.replace('VJ_IQ_SWEEP_REPS=41','VJ_IQ_SWEEP_REPS=81'); r=r.replace(r.split('\n')[1],'# mega14r.sh: mega14 at 1,200 again with 81 repetitions: the first run had CPU load 25 and left one-row Down undecided (-189 [-379,+103] us)')
open('mega14r.sh','w').write(r)
