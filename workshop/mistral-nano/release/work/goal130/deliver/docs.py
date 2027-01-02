from pathlib import Path
import os,subprocess
t=Path(os.environ['T']); b=Path(os.environ['B']);d=Path(os.environ['W'])/'deliver'
p=t/'HANDOFF.md';l=t/'LEARNED.tsv';top=b.parents[2]/'HANDOFF.md'
old=p.read_text();orig=top.read_text()
a=old.index('## Promoted build, 2026-12-28')
z=old.index('## Defaults')
end=old.index('## Earlier Pi verification on 2026-12-28')
intro=old[:a]
historical=old[a:z].replace('## Promoted build, 2026-12-28','## Previous release at 60b8abcc, 2026-12-28',1).replace('The zero-flag launcher uses','That launcher used',1)
config=old[z:end]
config=config.replace('At nine or ten active lanes the second draft requires predicted reach above 0.80.', 'At nine or ten active lanes the second batch requires at least eight lanes with predicted reach above 0.80. Only eligible lanes join it.')
config=config.replace('Keep test jobs under 300 seconds with one full model load.', 'Use one model load per wave and follow the current GPUQ limits. The batched 256-token sweeps include several cohorts per load. See the recorded durations in `goal130/deliver/rails.txt`.')
st=config.index('Use `M5N_PACKED=1 JOBS=2')
stop=config.index('Paths below are relative to release/work.')
config=config[:st]+(d/'build.md').read_text()+'\n'+config[stop:]
p.write_text(intro+(d/'release.md').read_text()+(d/'pi.md').read_text()+config+historical+old[end:])
tsv=l.read_text().rstrip()+'\n'+(d/'facts.tsv').read_text()
assert all(len(row.split('\t'))==6 for row in tsv.splitlines())
assert len(tsv.splitlines())==41
l.write_text(tsv)
idx=orig.index('## Promoted build, 2026-12-28')
(d/'top-before.md').write_text(orig)
header=orig[:idx].replace('Run `nano-swarm` to serve', 'Run `nano-swarm` for Q8 or `nano-swarm-turbo` for row-scaled INT8 exchange to serve')
top.write_text(header+'''## Current release, 2026-12-28

The production launchers at `a281a743` select `release/work/n32sparse` and `release/work/n32sparse-i8`, built from `9dc55695`. Keep the separate manifests and engine session directories. Both profiles use the original 65K draft map, 128-token draft window, gated K2 and 32-row prefill. The Pi adapter at `c5cefe5c` preserves confirmed empty assistant turns and labels capped output. Keep 175 W and 1140 MHz. Do not raise the prefill limit.

Across six 256-token repeats with ten active 250K sessions, Q8 reached **89.05 median / 87.61 slowest / 14.84 visible** tokens/s per chat. Turbo reached **93.30 / 92.25 / 16.84**. Q8 scored 638/640 at mean KL .000800194, Turbo 634/640 at .001746869. Both retrieved all 30 facts. The 100 and 130 targets remain unmet. Two consecutive follow-up waves fell short of .5 ms/step. The selective W4 screen missed its 1 ms bar.

The one-load live Pi test used the Q8 engine with a restored 249,984-token prefix in ten private slots. Turn 1 was 89.64 / 88.40 / 14.93. Pi omitted two reasoning-only assistant messages on the first follow-up attempt. The original controller failed. After repair a full ten-client Turn 2 retry on the same server reached 85.02 / 81.68 / 0.00. All ten replies were still thinking at token 256. Median cached read was 91.55 ms. All 30 facts were retrieved in the separate recall check. A 32,857-token uncached read interleaved with nine chats took 30.62 s prefill. Peak 28.351 GiB, 78/67 °C, no pauses or UE/DE. See the [production handoff](release/src/tools/m5n/HANDOFF.md) for reproduction and `release/work/goal130` for private evidence.

'''+orig[idx:].replace('## Promoted build, 2026-12-28','## Previous release at 60b8abcc, 2026-12-28',1).replace('The zero-flag launcher uses','That launcher used',1))
