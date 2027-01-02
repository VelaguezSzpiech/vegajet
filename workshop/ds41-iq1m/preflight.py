#!/usr/bin/env python3
"""preflight.py COMMAND...: seconds of CPU checks before a card run is queued; exit 1 with the reason.
Program exists, every absolute path in the command exists, kernel folders match their SHA256SUMS, no kernel file is empty."""
import hashlib, os, re, sys
bad, seen = [], set()
def folder(d):
    if d in seen: return
    seen.add(d); m = os.path.join(d, "SHA256SUMS")
    hs = [f for f in os.listdir(d) if f.endswith(".hsaco")]
    bad.extend(f"{d}/{f} is empty" for f in hs if not os.path.getsize(os.path.join(d, f)))
    if not os.path.exists(m):
        return
    listed = set()
    for line in open(m):
        p = line.split()
        if len(p) < 2: continue
        if len(p) != 3 or not p[1].isdigit(): bad.append(f"{m}: wrong format, the engine needs '<sha256> <bytes> <path>' per line"); break
        n = p[-1].lstrip("*"); listed.add(os.path.basename(n)); q = n if os.path.isabs(n) else os.path.join(d, n)
        if not os.path.exists(q): bad.append(f"{q} is in SHA256SUMS but missing"); continue
        if hashlib.sha256(open(q, "rb").read()).hexdigest() != p[0]: bad.append(f"{q} differs from SHA256SUMS")
    for f in hs:
        if f not in listed: print(f"preflight note: {d}/{f} is not in SHA256SUMS, the engine will refuse it if used")
a = sys.argv[1:]; i = 0
if a and os.path.basename(a[0]) == "env":
    i = 1
    while i < len(a) and re.match(r"-|[A-Za-z_]\w*=", a[i]): i += 1
if i < len(a) and "/" in a[i] and not os.access(a[i], os.X_OK): bad.append(f"program {a[i]} is missing or not executable")
joined = [q for x in a[i:] if re.fullmatch(r"/[^*,:;\s]+\.in(\+/[^*,:;\s]+\.in)+", x) for q in x.split("+")]   # several texts joined by '+': every part must exist
bad += [f"{q}: input text is missing" for q in joined if not os.path.isfile(q)]
for x in [y for y in a[i:] if not (joined and "+/" in y)]:                       # arguments only: variables may name outputs
    if x.startswith("/") and not x.startswith(("/dev/", "/proc/")) and not re.search(r"[*,:;]|\s", x):
        if os.path.isdir(x): folder(x)
        elif not os.path.exists(x) and not os.path.isdir(os.path.dirname(x)): bad.append(f"{x}: folder does not exist")
        elif not os.path.exists(x) and re.search(r"\.(gguf|place|in|hsaco|bin|json)$", x): print(f"preflight note: {x} does not exist yet")
# Kernel folders named by variables (VJ_SPEC_BODY_MODS=...): draft-order1-a and rr_skip_mega6 (2026-12-25) each loaded the model before the refusal.
mv = {k: v for k, v in os.environ.items() if re.fullmatch(r"VJ_\w*MODS?(_DIR)?", k)}; mv.update(x.split("=", 1) for x in a[:i] if re.match(r"VJ_\w*MODS?(_DIR)?=", x))
for k, v in mv.items():
    if not v.startswith("/"): continue
    if os.path.isdir(v): folder(v)
    else: bad.append(f"{k}: folder {v} does not exist")
# The gate table is compiled into the engine; an unlisted kernel is refused at load. The object it was linked from lies in obj/ beside
# or above the program; it is used only if it is not newer than the program (otherwise it says nothing about it).
if not bad and i < len(a) and os.path.isfile(a[i]):
    import glob
    d0, objs = os.path.dirname(os.path.realpath(a[i])), []
    for up in (d0, os.path.dirname(d0), os.path.dirname(os.path.dirname(d0))):
        objs = glob.glob(up + "/obj/hsaco_gate.*o") + glob.glob(up + "/hsaco_gate.o")
        if objs: break
    prog = open(a[i], "rb").read() if a[i].startswith("/") and seen else b""
    fresh = objs and os.path.getmtime(objs[0]) <= os.path.getmtime(a[i])
    if not fresh and b"code-object gate" in prog and os.path.getmtime(a[i]) > 1798154400:   # programs built after 2026-12-25 00:20
        bad.append(f"cannot tell which kernels {a[i]} accepts: keep the hsaco_gate object it was linked with in obj/ beside the program (regenerate hsaco_gates.inc on every build)")
    if fresh:
        blob = open(objs[0], "rb").read()
        for d in seen:
            for f in sorted(os.listdir(d)):
                if not f.endswith(".hsaco"): continue
                for k in sorted(set(re.findall(rb"\0([A-Za-z_]\w+)\.kd(?=\0)", open(os.path.join(d, f), "rb").read()))):
                    if b"\0" + k + b"\0" not in blob: bad.append(f"kernel {k.decode()} ({f}) is not in the compiled gate table {objs[0]}: list it in ops/kernels/hsaco_gates.txt, regenerate hsaco_gates.inc and rebuild")
# Start faults on card 0 before any kernel (10 on 2026-12-25, none so far with the slide): programs without it are not started any more.
if i < len(a) and os.path.isfile(a[i]):
    pb = open(a[i], "rb").read()
    if b"vegajet::kfd" in pb and b"address slide" not in pb: bad.append(f"{a[i]} has no address slide (start faults on card 0, COMMON.md UPDATE 158): merge staging 7976ef30 or newer and rebuild")
# Folder older than the program (adapt1_1, 2026-12-25 14:36): every main kernel file that the program names must be there.
if i < len(a) and os.path.isfile(a[i]) and os.path.basename(a[i]) == "iq":
    named = {m.decode() for m in re.findall(rb"vj_ds41_iq1m_[a-z0-9_]+\.hsaco", open(a[i], "rb").read())} - {f"vj_ds41_iq1m_prefill_{k}.hsaco" for k in ("hc8", "q5x4", "pair", "idx")}
    for d in [x for x in a[i+1:] if os.path.isdir(x) and any(f.startswith("vj_ds41_iq1m_") for f in os.listdir(x))]:
        gone = sorted(f for f in named if not os.path.exists(os.path.join(d, f)))
        if gone: bad.append(f"kernel folder {d} is older than {a[i]}: missing {', '.join(gone[:4])}{' and more' if len(gone) > 4 else ''}. Use the folder that belongs to this build")
# Draft runs: rep-prose1 (2026-12-25 00:52) loaded the model for a minute and ended with "no prompt". Same reading rule as read_prompts().
if "--spec" in a:
    ev = dict(os.environ); ev.update(x.split("=", 1) for x in a[:i] if "=" in x)
    pf = [x for x in a[i:] if x.endswith(".txt")]
    w = open(pf[0]).read().split() if pf and os.path.isfile(pf[0]) else []; have, k = set(), 0
    while k+1 < len(w) and w[k+1].isdigit():
        n = int(w[k+1]); ids = w[k+2:k+2+n]
        if len(ids) < n or not all(re.fullmatch(r"-?\d+", t) for t in ids): break
        if n: have.add(w[k])
        k += 2+n
    need = (ev.get("VJ_SPEC_PROMPTS") or "code1,prose1").split(",") + (ev.get("VJ_SPEC_REPEAT") or "").split(",")
    miss = sorted({x for x in need if x and x not in have})
    if miss: bad.append(f"prompt(s) {', '.join(miss)} cannot be read from {pf[0] if pf else 'no prompt file'} (readable: {', '.join(sorted(have)) or 'none'})")
# Register, spill and size limits with the engine's own tool; its table may be older than the lane's, so "not listed" is left to the check above
tool = os.path.join(os.path.dirname(os.path.realpath(__file__)), "gate/bin/vj_hsaco_gate")
if os.access(tool, os.X_OK):
    import subprocess
    for d in seen:
        for f in sorted(os.listdir(d)):
            if not f.endswith(".hsaco"): continue
            r = subprocess.run([tool, os.path.realpath(os.path.join(d, f))], capture_output=True, text=True, timeout=30)
            if r.returncode: bad += [l[:220] for l in (r.stdout + r.stderr).splitlines() if l.startswith("FATAL") and "not listed" not in l][:3]
# Whole --spec command without cards (long_m12k, 2026-12-25 19:10: arm 44 lacked a kernel on card 2 after 40 s of work): every arm, one to six rows, all cards.
if "--spec" in a and not bad:
    import subprocess
    if b"VJ_SPEC_DRY" not in open(a[i], "rb").read(): bad.append(f"{a[i]} cannot check its arms without cards: merge clrace3 (VJ_SPEC_DRY) and rebuild")
    else:
        e = {k: v for k, v in os.environ.items() if k != "VJ_ALLOW_GPU"}; e["VJ_SPEC_DRY"] = "1"
        r = subprocess.run(a, env=e, capture_output=True, text=True, timeout=120)
        if r.returncode or "SPEC ARMS: plain and" not in r.stderr:
            bad += [l[:220] for l in r.stderr.splitlines() if re.match(r"SPEC ARMS|KERNEL FILES|refused|.*Refused", l)][-10:] or [f"dry run of the --spec command failed, rc={r.returncode}"]
if bad: print("PREFLIGHT FAILED, not queued:\n  " + "\n  ".join(bad[:12])); sys.exit(1)
