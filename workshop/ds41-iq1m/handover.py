#!/usr/bin/env python3
"""handover.py LANE: writes LANE/work/HANDOVER.md, what Neon did in this lane: rounds, commits, uncommitted code, its last conversations."""
import glob, json, os, subprocess, sys
R = "/srv/dev/projects/ds41-iq1m"; L = sys.argv[1]; W = f"{R}/{L}/work"; S = f"{R}/{L}/src"
B = "$HOME/.agui/agui1$HOME/antigravity-cli/brain"
def sh(*c): return subprocess.run(c, capture_output=True, text=True, errors="replace").stdout
def read(p, n): 
    try: return open(p, errors="replace").read()[-n:]
    except OSError: return ""
out = [f"# HANDOVER of lane {L}: Neon's work up to now\nYou continue this work; do not start over and do not repeat measured trials.",
       "## Rounds\n" + read(f"{W}/rounds.log", 2500), "## Commits of this lane\n" + sh("git", "-C", S, "log", "--oneline", "--stat", "-12", "iq1m/main..HEAD")[:9000],
       "## Uncommitted files (Neon's unfinished work, keep it)\n" + sh("git", "-C", S, "status", "--short")[:3000],
       "## Uncommitted changes\n" + sh("git", "-C", S, "diff", "HEAD")[:60000]]
mine = []
for f in glob.glob(f"{B}/*/.system_generated/logs/transcript.jsonl"):
    head = open(f, errors="replace").read(60000)
    if f"You work in {W};" in head: mine.append((os.path.getmtime(f), f))
found = 0
for t, f in sorted(mine, reverse=True):
    if os.path.getsize(f) < 20000: continue
    parts = []
    for line in open(f, errors="replace"):
        try: d = json.loads(line)
        except ValueError: continue
        if d.get("type") in ("USER_INPUT", "CONVERSATION_HISTORY"): continue
        c = d.get("content") or ""; k = d.get("tool_calls")
        s = (c if isinstance(c, str) else json.dumps(c))[:1500] + ("\n  CALL " + json.dumps(k)[:900] if k else "")
        if s.strip(): parts.append(f"[{d.get('type')}] {s}")
    out.append(f"## Neon conversation {f}\n(last part; the file holds everything)\n" + "\n".join(parts)[-70000:]); found += 1
    if found == 2: break
open(f"{W}/HANDOVER.md", "w").write("\n\n".join(out) + "\n")
print(L, os.path.getsize(f"{W}/HANDOVER.md") // 1024, "KB,", found, "conversations of", len(mine))
