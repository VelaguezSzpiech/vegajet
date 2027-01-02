# read_windows.py LOG : reads a run of windows.sh. RULES, written before the run:
#  windows   at each of the four later messages both rules of tools/iq_chat_run.hpp PASS: same first draft from the rows given again, no block of eight rows at another place.
#  use       all six messages were read and answered, program PASS. The distance to the fresh rows is only reported.
import re,sys
t=open(sys.argv[1],errors='replace').read(); ok=True
def rule(n,good,x=''):
    global ok; ok&=bool(good); print(('PASS ' if good else 'FAIL ')+n,x)
w=re.findall(r'CHECK windows of chat (\d+) message (\d+) at word (\d+):.*?apart: (PASS|FAIL) \| rows against fresh ones relL2 ([\d.]+), median ([\d.]+), neighbour before/after ([\d.]+)/([\d.]+), blocks of eight at another place (\d+): (PASS|FAIL)',t)
rule('four later messages',[x[:2] for x in w]==[('1','2'),('1','3'),('2','2'),('2','3')],len(w))
rule('same first draft from the rows given again',w and all(x[3]=='PASS' for x in w)); rule('rows at their place',w and all(x[9]=='PASS' for x in w),[x[8] for x in w])
rule('all messages',re.findall(r'TABLE chat (\d+) message (\d+) ',t)==[(a,b) for a in '12' for b in '123']); rule('program ended well','prefill comparison PASS' in t)
for x in w: print(f'MEASURED chat {x[0]} message {x[1]} at word {x[2]}: relL2 {x[4]}, median row {x[5]}, neighbours {x[6]}/{x[7]}')
print('RESULT','PASS' if ok else 'FAIL'); sys.exit(not ok)
