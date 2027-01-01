import csv,collections
from pathlib import Path
out=Path('results')
states={}
def tag(ids,status,evidence,verdict):
    for i in ids.split():
        assert i not in states
        states[i]=(status,evidence,verdict)
tag('B01','GPU_PARTIAL','summary.log + unified-golden.log','Installed raw and drafted vs unified text fixtures only. Unified build stages adapter assets.')
tag('B02','GPU_FAIL','summary.log','Cache-off raw hash drift. Block exact promotion.')
tag('B03','GPU_BASELINE','summary.log','Serialized queue confirmed.')
tag('C01','GPU_PARTIAL','stock.log','Control on installed build. G itself requires instrumented replay.')
tag('C02 C07','CPU_PARTIAL','session.log','State and corruption tests only. No deep device restoration.')
tag('C03','NEEDS_CODE','none','Implement explicit tap readiness and single-step fallback.')
tag('C04','GPU_PARTIAL','stock.log + replay.log','Legacy cache and CPU session opportunity only.')
tag('C05','CPU_PARTIAL','replay.log','Capacity 4 dominates LRU capacity 2 on alternating trace.')
tag('C06 M05','NEEDS_CODE','none','Need asynchronous transfer lifetime and activation accounting.')
tag('M01 M03','CPU_PARTIAL','shards.log + shards.csv','Synthetic record mapping only. Need on-card allocation and peer gather.')
tag('M02','CPU_PARTIAL','replay.log','Whole-prefix identity counts only. Fork/cancel path absent.')
tag('M04','DESIGN_REVIEW','memory/REPORT.md','Native rings already bounded. No further shortening.')
tag('M06','CPU_PARTIAL','memory/screen.csv','Per-rank calculator. Runtime admission and churn unimplemented.')
tag('M07','NEEDS_CODE','none','Active row streaming only after peer-resident test.')
tag('D01','CPU_PARTIAL','decode/REPORT.md','Advance to guarded A/B after deterministic baseline.')
tag('D02','CPU_PARTIAL','decode/d02_cpu.log + sim-deep.log','Require paired deep hardware validation.')
tag('D03','DESIGN_REVIEW','../../sprint-1227b/patches/B-04-dispatch-offline.md','Prior narrow prefix reuse under screening threshold. Width replay remains unbuilt.')
tag('D04 D10','CPU_PARTIAL','width.log','Keep four rows and 0.80. No live eight-row verifier.')
tag('D05','CPU_PARTIAL','code-suffix.log + tool-suffix.log','Drop tested map-based SAM. Same accepts with higher build cost.')
tag('D06 D07 D08 D09','NEEDS_CODE','none','Require distinct drafter or verifier kernel and CPU parity proof.')
tag('R01','GPU_BASELINE','1048576-overlay.server','Existing Engram overlap measured. No new prefetch comparison.')
tag('R02 R03 R04 R05','NEEDS_CODE','none','Stage prefill changes individually after resolving baseline drift.')
tag('R06','CPU_PARTIAL','fan.log','Within-pass Q5 scatter only. Cross-slot coalescing unbuilt.')
tag('P01 P02 P03 P04','NEEDS_CODE','summary.log','Single execution slot. Need independent positions, stop, rollback and cancellation.')
tag('P05 P06 P07 P08 P09 P10','DEPENDENCY','none','Requires real multi-slot execution and memory fit.')
tag('T01','GPU_PARTIAL','summary.log','Six arithmetic prompts only. Do not globalize routing.')
tag('T02','CPU_PARTIAL','replay.log','Observed template preservation. Task efficacy untested.')
tag('T03','CPU_FAIL','replay.log','Reject malformed delimiters before exposing tool calls.')
tag('T04','CPU_PARTIAL','replay.log','Exact prefix IDs on 32 turns. Repeat timings before adoption.')
tag('Q01 Q02 Q03 Q04 Q05 Q06','ASSETS_BLOCKED','inventory.log','No compatible alternative packs locally. Insufficient staging for full conversion plus tables.')
tag('Q07','DATA_BLOCKED','spec.log','HY41 English replay dataset absent.')
tag('Q08','GPU_PARTIAL','main.jsonl + stock.log','Different workloads and cache modes. No causal comparison.')
with open('experiments.csv') as f:
 reader=csv.DictReader(f); rows=list(reader)
assert set(states)=={r['id'] for r in rows} and len(rows)==55
with (out/'status.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=reader.fieldnames); w.writeheader()
 for r in rows:
    r['status'],r['evidence'],r['verdict']=states[r['id']]
    w.writerow(r)
print(collections.Counter(s[0] for s in states.values()))
