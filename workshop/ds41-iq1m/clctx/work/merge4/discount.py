"""discount.py: what an entry for chat-auto-1m in gate/math_engine/catalogs/STEP_HISTORY.json would do to the credit of chat-slots92-1m. Reads only; the entry exists in memory."""
import sys,json,copy
from pathlib import Path
G=Path('/srv/dev/projects/ds41-iq1m'); sys.dont_write_bytecode=True; sys.path[:0]=[str(G),str(G/'gate'),str(G/'gate/math_engine')]
from engine import step_model as s, lessons
p=json.loads((G/'clctx/src/proofs/chat-slots92-1m/proof.json').read_text()); h=s.load(); real=s.load
def show(name,hist):
    s.load=lambda *a,**k: hist; f=s.factors(hist['whole_step'],hist['probe'])['kernel']; print(f'{name}: class factor kernel {f["forecast"][0]:.4f} (step {f["probe"][0]:.4f} of {f["probe"][3]}), credit {lessons.credit(p,slug="chat-slots92-1m",root=G)[0]:.0f} us'); s.load=real
show('as it is',h)
def entry(fc): return {"id":"chat-auto-1m","time":"d26 18:30","kind":"kernel","op":"ram_expert_slots_chat","rows":3,"pos":1047552,"forecast_us":fc,"probe_us":None,"whole_us":1916,"noise_us":124,"source":"clctx/work/cards/cs1_s36, cs2_auto, cs3_auto, cs4_s36.log; pairs 1,792 and 2,039 us less wait for RAM experts per draft step"}
for n,fc in (('with the own forecast 3,435',3435),('with the number claimed at the gate 2,040',2040)):
    x=copy.deepcopy(h); x['whole_step'].append(entry(fc)); show(n,x)
print(json.dumps(entry(3435)))
