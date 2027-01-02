from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
score=(w/'Scoreboard.md').read_text().split('## Additional Fast measurements')[0]
def select(line):
 if not line.startswith('| ') or ' → ' not in line:return False
 r=line[1:-1].split('|')
 return r[2].strip()in ('Fast Q8','Fast Turbo','Fast Max','Staged Max')
rows=[]
for line in score.splitlines():
 if not select(line):continue
 c,n,p,med,low,first,wall,pairs=[i.strip() for i in line[1:-1].split('|')]
 rows.append(f'|{c}|{n}|{p}|{med}|{wall}|{pairs}|')
assert len(rows)==12
head="""# Nano morning report • 29 December 2026

Fast Q8 is the default for 1–4 chats. The measured choices for two and four are opt-in Fast Turbo and Fast Turbo-Max respectively. The original 5–10 chat launchers stayed on the protected golden release. No draft training patch shipped.

MEASURED median visible tok/s per chat in prose / code / edit order. Greedy 256 visible tokens with the first excluded. Time to a complete answer in seconds is a separate coding and edit test, scale 0 → 0.85, complete pairs only.

| C | Context | Service | Visible tok/s | Complete s | Pairs |
|---:|---|---|---|---|---:|"""
tail="""
C4/8/10 cannot host 1M per chat. At 1M both edit baselines capped. Concise finished them in 1.678 and 2.495 s. For all 15 complete Fast pairs, answers took 3.06 → 1.74 s on average. Five pairs had caps. The active adapter exceeded 1% overhead at M4/8/12.

At 10×250K, golden Q8 gave 79.7 / 85.1 / 95.6 and golden Turbo 83.6 / 88.4 / 100.6. Both staged replacements lost on aggregate. Staged Max gave 90.18 harmonic tok/s/chat and matched raw on 53,846 IDs. All staged tiers got 30/30 facts with and without Concise. Experimental aliases only.

Fast Q8 640/640 KL 0 against frozen 16K. Turbo 632/640 KL 0.003078. Max 623/640 KL 0.008914. Original speed and 5% context goals missed. Q8 M4 grew 8.30%. Verify cost and acceptance remain limiting. Track 5 ran for 31.23 s. Ten-chat prose/code changed −0.29% / −1.04%. One active chat in the ten-slot engine differed from raw even in the control. Dropped once.

Installed Q8 recalled 21/21 plus growth 3/3. Fourteen real Pi turns at the 256-token test cap, eight thought-only. Q8 C4 read medians 990 and 105 ms, slowest 2,302 and 385 ms. The uncached growth read included 246 s cooling. No timed decode pause observed. A stale heartbeat stopped Q8 after the delegate checks. The auditor cleared transient HOLD.cleared-1798516230 once. No trip, UE or DE. The Pi SDK then passed 1/2/4 on Turbo and 10 on golden Q8.

Both agy profiles found the canonical skill. 13/13 routes and 1,737/1,737 hashes checked. See [full results](final/FAST_RESULTS.md), [guide](../SWARM.md), [waves](WAVES.md) and [evidence](final/proof/). Local checkpoints 4d173047, 8191a94f, 459d1be0, d824f4f1, ad8dc7ff. No push. No new tuning.
"""
body=head+'\n'+'\n'.join(rows)+'\n'+tail
assert len(body.split())<545
print(len(body.split()),'words')
(w/'morning.md').write_text(body)
