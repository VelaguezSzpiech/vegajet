"""Generate the numerical decision and evidence trail from the single completed replay."""
from pathlib import Path
import statistics as st, json, os, re, hashlib, collections as co
os.chdir(Path(__file__).absolute().parent)
def load(p):return json.loads(Path(p).read_text())
d=load('decision.json');tt=load('turns.json');tr=load('training.json')
h=d['hardware']
q=[json.loads(line) for line in open('qat.jsonl')]
assert tr['nonfinite']==0 and tr['steps']==606 and tr['dtype']=='torch.float16'
assert max(x[1] for x in q)<1.8 and max(x[4] for x in q)==0
trial_s=float(re.search('training subprocess seconds (.*)',Path('qat.log').read_text()).group(1))
assert trial_s<=1800
out=['# Track 5 • '+d['decision'],'',
'MEASURED on Card 0. Native MTP output rows only. 18 train / 9 eval captures from three distinct English prompt groups, plus eight matched adapter traces. Context and formatting variants repeat questions. This split measures a narrow workload.',
f"FP16 warm-start took {trial_s:.2f} seconds including startup for {tr['steps']} updates. Physical peak {max(x[1] for x in q):.3f} GiB. Zero nonfinite values. Updated {tr['updated_rows']} frequent rows, {tr['changed']} after Q8 rounding. No production weights changed.",'',
'| Held-out depth | Original matches | Trained matches |',
'|---|---:|---:|']
for k in '123':
 x,n=tr['heldout_full_screen_before'][k];y,m=tr['heldout_full_screen_after'][k];assert n==m
 out.append(f'|{k}|{x}/{n}|{y}/{n}|')
out+=['','## Single resident base → trained → base replay','',
'MEASURED on one Q8 ten-slot process with one or ten active chats at 249,984 positions. C1 here uses the shared ten-slot engine. Production Fast has its own scalar path. The scale was zero for direct prompts, 0.85 for the coding and edit answer checks and both settings for facts.',
'',
'All speed columns give median visible tokens/s per chat followed by the slowest. The first token is excluded. Percentage change is DERIVED against the arithmetic mean of both controls. The 5% gate requires output equivalence first. Rates on different outputs are diagnostic only.','',
'| Prompt | Control | Trained | Control repeat | Median change | Slowest change | Exact raw IDs in each arm |',
'|---|---:|---:|---:|---:|---:|---|']
def seq(t):return [r['ids'] for r in t['responses']]
def key(t):return (t['op'],t['label'],t['c'],t['scale'])
raw={key(t):t for t in tt if t['op']!='teacher'and not t['k']}
assert len(raw)==10
for name,r in d['performance'].items():
 arms=[t for t in tt if t['label']==name and t['k']]
 assert [t['trial'] for t in arms]==['first','test','last']
 ok=[seq(t)==seq(raw[key(t)])for t in arms]
 med=[f"{t['vtps']:.1f} / {t['min']:.1f}"for t in arms]
 out.append('| '+name+' | '+' | '.join(med)+f" | {r['vtps_pct']:+.2f}% | {r['min_pct']:+.2f}% | "+' / '.join('yes'if x else 'no'for x in ok)+' |')
out+=['','| Run | C | Whole responses matching raw | Exact raw token positions in those responses | Facts off / on |','|---|---:|---:|---:|---:|']
for arm in ['first','test','last']:
 for c in [1,10]:
  turns=[t for t in tt if t['op']!='teacher' and t['trial']==arm and t['k'] and t['c']==c]
  assert len(turns)==5
  pairs=[(x,y)for t in turns for x,y in zip(seq(t),seq(raw[key(t)]),strict=True)]
  facts=[d['facts'][f'{arm}-2-{c}-{sc}']for sc in (0.,.85)]
  out.append(f"| {arm} | {c} | {sum(x==y for x,y in pairs)}/{len(pairs)} | {sum(len(y) for x,y in pairs if x==y)}/{sum(len(y) for x,y in pairs)} | "+' / '.join(f'{a} of {b}'for a,b in facts)+' |')
out+=['',f"All three full-vocabulary comparisons against the frozen Q8 M10 trace (640 positions) recorded {list(d['ordered'].values())} byte-identical rows. Forced logits are a different check from live greedy replay.",
"Single-lane raw used M1 throughout. The original draft control mixed M1, M2 and M3. Original draft IDs first differed at offsets 10 and 36 on prose and code. Raw C1 with adapter disabled hit 844 tokens with no visible answer. No specific kernel cause can be proved by this run.",
f"Raw control facts C1 off/on {d['facts']['first-0-1-0.0']} / {d['facts']['first-0-1-0.85']}, C10 off/on {d['facts']['first-0-10-0.0']} / {d['facts']['first-0-10-0.85']}. TTA cases capped or empty across all arms including raw: {len(d['answer_caps'])}.",
f"All direct cases 256 visible tokens = {d['full256']}. Eligible for speed comparison = {d['eligible']}. Clears throughput gate alone = {d['speed_ok']}. One pass only. Use the original local MTP draft weights.",
'',f"MEASURED peak {max(x[0]for x in h['cards']):.3f} GiB/card, {max(x[1]for x in h['cards']):g} °C junction, {max(x[2]for x in h['cards']):g} °C HBM, VrMem1 {h['vr']}. Timed pauses {h['paused_ms']} ms. Pre-turn cooling {h['cool_ms']/1000:.2f} s. RAS zero = {h['ras']}. Hardware checks = {h['ok']}. Queue release {h['release'][0][0]} ms.",
'','See training.json, qat.log, readout-test.log, decision.json, turns.json, suite.jsonl and health.json for all match counts and complete per-chat evidence.']
Path('Scoreboard.md').write_text('\n'.join(out)+'\n')
print('\n'.join(l for l in out if l.startswith('| ')and l.split(' ')[1][:1] in 'cfplt'))
