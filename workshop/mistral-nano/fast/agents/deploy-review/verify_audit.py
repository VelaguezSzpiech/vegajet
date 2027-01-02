"""Strictly offline, read-only preinstall audit checks for B/final."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

B = Path("/srv/dev-bulk/builds/m5n/fast")
W = B / "final"
M = B.parent
R = M / "release"
P = Path("/srv/dev/projects/m5n-fast")
H = Path("$HOME")
LINKS = H / ".local/bin"
SKILL = H / ".agents/skills/nano-swarm"
PROD = B / "production"
WIDE = B / "swarm4/staged"
STAGE = W / "t4"

passed = 0
failed = 0


def check(cond, label, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {label}" + (f" ({detail})" if detail else ""))
    else:
        failed += 1
        print(f"[FAIL] {label}" + (f" ({detail})" if detail else ""))


def sha(f):
    with Path(f).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def verify_sha256sums(sums_path):
    base = sums_path.parent
    lines = sums_path.read_text().splitlines()
    bad = []
    for line in lines:
        dig, rel = line.split(None, 1)
        f = base / rel
        if not f.is_file() or sha(f) != dig:
            bad.append(rel)
    return len(lines), bad


# 1. approved.sha256
for line in (W / "approved.sha256").read_text().splitlines():
    dig, rel = line.split(None, 1)
    p = Path(rel) if rel.startswith("/") else (W / rel)
    check(p.is_file() and sha(p) == dig, f"approved.sha256: {rel}")

# 2. docs/inputs.json
for k, dig in json.loads((W / "docs/inputs.json").read_text()).items():
    p = Path(k) if k.startswith("/") else (W / k)
    check(p.is_file() and sha(p) == dig, f"inputs.json: {k}")

# 3. Receipt & stage integrity
receipt = json.loads((STAGE / "receipt.json").read_text())
actual_files = {
    str(f.relative_to(STAGE))
    for f in STAGE.rglob("*")
    if f.is_file() and not f.is_symlink() and f != STAGE / "receipt.json"
}
check(len(receipt) > 900 and set(receipt) == actual_files, "t4/receipt.json exact file set", f"{len(receipt)} files")
bad_receipt = [
    rel for rel, dig in receipt.items()
    if not (
        (STAGE / rel).resolve().is_relative_to(STAGE)
        and (STAGE / rel).is_file()
        and not (STAGE / rel).is_symlink()
        and sha(STAGE / rel) == dig
    )
]
check(not bad_receipt, "t4/receipt.json all digests match", f"bad={len(bad_receipt)}")

links = sorted(str(f.relative_to(STAGE)) for f in STAGE.rglob("*") if f.is_symlink())
want_links = sorted(
    f"swarm/bin/nano-swarm-{a}"
    for a in ("stage", "stage-turbo", "turbo-max", "concise", "turbo-concise", "turbo-max-concise")
)
check(links == want_links, "t4 symlink set matches verify-stage.py", f"{len(links)} symlinks")
check(all(os.readlink(STAGE / l) == "../nano-fast" and (STAGE / l).exists() for l in links),
      "t4 symlinks point to existing ../nano-fast")

# 4. Source parity (t4 vs P/tools/m5n)
for f in ("nano-delegate", "pi-nano", "pi-swarm", "nano-swarm.ts", "nano-budget.js", "nano-fast-settings.json"):
    src = P / "tools/m5n" / ("nano_delegate.py" if f == "nano-delegate" else f)
    check(sha(STAGE / "client" / f) == sha(src), f"t4/client/{f} == P/tools/m5n/{src.name}")

for family in ("fast", "swarm"):
    dest = STAGE / family
    for src in (
        P / "tools/m5n/nano.py",
        P / "tools/m5n/m5n_tok.py",
        P / "tools/m5n/nano-fast",
        P / "tools/m5n/fast_ops/monitor.py",
        P / "tools/m5n/fast_ops/early-vrmem",
        B / "freq64.ids",
    ):
        check(sha(dest / src.name) == sha(src), f"t4/{family}/{src.name} matches source")
    n, bad = verify_sha256sums(dest / "SHA256SUMS")
    check(not bad, f"t4/{family}/SHA256SUMS valid", f"{n} entries")
    for tier in ("q8", "turbo", "turbo-max"):
        impl = dest / (("swarm-" + tier) if family == "swarm" else tier)
        src_bank = B / "swarm4" / ((("prod-" if family == "swarm" else "fast-") + tier))
        check(sha(impl / "SHA256SUMS") == sha(src_bank / "SHA256SUMS"),
              f"t4/{family}/{impl.name}/SHA256SUMS == swarm4/{src_bank.name}/SHA256SUMS")
        check(os.access(impl / "vj_m5n_engine", os.X_OK), f"t4/{family}/{impl.name}/vj_m5n_engine executable")
        tn, tbad = verify_sha256sums(impl / "SHA256SUMS")
        check(not tbad, f"t4/{family}/{impl.name}/SHA256SUMS valid", f"{tn} entries")

# 5. Live pre-state & immutable golden routes & PROTECTED.sha256
protected = {line[66:] for line in (B / "PROTECTED.sha256").read_text().splitlines()}
check(len(protected) == 1737, "PROTECTED.sha256 has 1737 entries")
check(PROD.resolve() == PROD and not WIDE.exists(), "prod non-symlink and swarm4/staged absent")
for sub in ("", "q8", "turbo"):
    n, bad = verify_sha256sums(PROD / sub / "SHA256SUMS")
    check(not bad, f"live prod/{sub or '.'}/SHA256SUMS valid", f"{n} entries")

for n in ("nano-delegate", "pi-swarm", "pi-nano", "nano-swarm.ts", "nano-budget.js", "SWARM.md"):
    x = M / n
    src = "nano_delegate.py" if n == "nano-delegate" else n
    old_bytes = subprocess.check_output(["git", "-C", str(P), "show", f"9e386d40:tools/m5n/{src}"])
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    check(x.is_file() and not x.is_symlink() and sha(x) == old_sha, f"live {n} matches 9e386d40")
    if n in ("nano-delegate", "pi-swarm", "pi-nano"):
        check((LINKS / n).resolve() == x, f"~/.local/bin/{n} resolves to {x}")

for fn in ("nano-swarm", "nano-swarm-turbo"):
    lk = LINKS / fn
    check(lk.is_symlink() and os.readlink(lk) == str(M / fn), f"golden route {lk} -> {M / fn}")
    check(str(lk) in protected, f"golden route {lk} in PROTECTED.sha256")
    check((M / fn).resolve() == R / "src/tools/m5n/nano-swarm", f"golden {M / fn} resolves to R/src/tools/m5n/nano-swarm")

# 6. Exact target list & zero protected overlap & homes
targets = []
for n in ("nano-delegate", "pi-swarm", "pi-nano", "nano-swarm.ts", "nano-budget.js", "SWARM.md"):
    x = M / n
    y = (W / "docs" if n == "SWARM.md" else STAGE / "client") / n
    if sha(y) != sha(x):
        targets.append((x, y, x.stat().st_mode & 0o777))
targets.append((SKILL / "SKILL.md", W / "docs/nano-skill.md", 0o644))
targets.append((SKILL / "references/profiles.md", W / "docs/profiles.md", 0o644))
check((SKILL / "SKILL.md").is_file() and not (SKILL / "references/profiles.md").exists(),
      "SKILL.md present and references/profiles.md absent")
check(len((W / "docs/nano-skill.md").read_text().splitlines()) <= 45, "nano-skill.md <= 45 lines")

settings = STAGE / "client/nano-fast-settings.json"
for u in (H, H / ".agui/agui1/home", H / ".agui/agui2/home"):
    check((u / ".pi").is_dir(), f"{u}/.pi exists")
    check((u / ".gemini/config/skills").resolve() == Path("$HOME/.agents/skills"),
          f"{u}/.gemini/config/skills links to shared skills")
    for mode in ("fast", "fast-turbo", "fast-turbo-max", "swarm-stage", "swarm-stage-turbo", "swarm-turbo-max"):
        for model in ("", "-heretic"):
            x = u / ".pi" / f"nano-{mode}{model}" / "settings.json"
            check(x.resolve() == x, f"no symlink escape: {x}")
            if x.exists():
                check(x.is_file() and sha(x) == sha(settings), f"existing {x} matches staged settings")
            else:
                targets.append((x, settings, 0o600))

for family in ("fast", "swarm-stage"):
    for tier in ("", "-turbo", "-turbo-max"):
        for suffix in ("", "-concise"):
            x = LINKS / f"nano-{family}{tier}{suffix}"
            y = (PROD if family == "fast" else WIDE) / "nano-fast"
            if x.name in ("nano-fast", "nano-fast-turbo"):
                check(x.is_symlink() and os.readlink(x) == str(y), f"existing link {x} -> {y}")
            else:
                check(not x.exists() and not x.is_symlink(), f"new link absent: {x}")
                targets.append((x, y, "link"))
for n in ("concise", "turbo-concise", "turbo-max", "turbo-max-concise"):
    f = LINKS / f"nano-swarm-{n}"
    check(not f.exists() and not f.is_symlink(), f"new link absent: {f}")
    targets.append((f, WIDE / "nano-fast", "link"))
check(not (LINKS / "nano-swarm-golden").exists() and not (LINKS / "nano-swarm-golden").is_symlink(),
      "new link absent: nano-swarm-golden")
targets.append((LINKS / "nano-swarm-golden", M / "nano-swarm", "link"))

check(len({str(x) for x, _, _ in targets}) == len(targets), "all deploy targets unique", f"{len(targets)} targets")
check(all(str(f) not in protected and str(f.resolve()) not in protected for f, _, _ in targets),
      "zero deploy targets in PROTECTED.sha256")
check(all(not any(Path(p).is_relative_to(base) for p in protected) for base in (PROD, WIDE)),
      "zero PROTECTED.sha256 entries under prod or wide")
check(all(f.parent.parent.exists() for f, _, _ in targets if not f.parent.exists()),
      "all missing target parents have existing parent directory")

# 7. Git pin & disk space
golden_tag = subprocess.check_output(["git", "-C", str(P), "rev-parse", "nano-swarm-golden^{commit}"]).strip()
pin_commit = subprocess.check_output(["git", "-C", str(P), "rev-parse", "3254e2a4^{commit}"]).strip()
check(golden_tag == pin_commit, "nano-swarm-golden tag == 3254e2a4")
check(shutil.disk_usage(B).free > 6 * 2**30, "disk free on B > 6 GiB", f"{shutil.disk_usage(B).free / 2**30:.2f} GiB")
check(shutil.disk_usage("/").free > 11 * 2**30, "disk free on / > 11 GiB", f"{shutil.disk_usage('/').free / 2**30:.2f} GiB")

# 8. golden.py static checks
for mode in ("q8", "turbo"):
    lk = LINKS / ("nano-swarm-turbo" if mode == "turbo" else "nano-swarm")
    ref = lk.read_text()
    bank = "n32sparse-i8" if mode == "turbo" else "n32sparse"
    session = "sessions-turbo" if mode == "turbo" else "sessions"
    start = ref.index("exec gpuq run ")
    args = shlex.split(ref[start:].replace("\\\n", " "))[1:]
    pos = args.index("--") + 1
    check(
        f"bank={bank};" in ref
        and session in ref
        and f"profile={mode}" in ref
        and (M / lk.name).read_bytes() == lk.read_bytes()
        and args[0:2] == ["gpuq", "run"]
        and args[-4:] == ["--", "$bank", "$sessions", "$profile"]
        and args[args.index("--cards") + 1] == "0,1,2"
        and args[args.index("--power-cap") + 1] == "175"
        and args[args.index("--max-sec") + 1] == "1800"
        and "--stop-on-disconnect" in args
        and args[pos:pos + 2] == ["bash", "-ec"]
        and "gpuq verify" in args[pos + 2]
        and "../../src/tools/m5n/nano.py" in args[pos + 2]
        and (R / "work/production" / session).is_dir()
        and (R / "work" / bank / "SHA256SUMS").is_file()
        and not (W / "proof" / f"golden-{mode}.jsonl").exists(),
        f"golden.py static preconditions for {mode}",
    )

# 9. Syntax checks (no execution)
for p in (
    W / "deploy.py", W / "stage.py", W / "verify-stage.py", W / "golden.py", W / "regress.py",
    STAGE / "fast/nano.py", STAGE / "fast/m5n_tok.py", STAGE / "fast/monitor.py",
    STAGE / "fast/early-vrmem", STAGE / "client/nano-delegate",
):
    ast.parse(p.read_text(), str(p))
check(True, "ast.parse passed for all 10 Python files")

# 10. Pending live-only gates (expected absent pre-install)
print(f"[INFO] spec5/decision.json exists: {(B / 'spec5/decision.json').exists()} (required before install)")
print(f"[INFO] legacy/runs/guardedt4/report.json exists: {(W / 'legacy/runs/guardedt4/report.json').exists()} (required before install)")
print(f"[INFO] legacy/runs/offlinet4/batches count: {len(list((W / 'legacy/runs/offlinet4/batches').glob('*.json')))}")

# 11. Prior review verdicts
for name in ("s4clientfinal", "afinal"):
    body = (B / "agents" / name / "RESULT.md").read_text().replace("*", "").replace("`", "")
    check("VERDICT: PASS" in body and "VERDICT: FAIL" not in body, f"prior review {name} passes deploy.py guard")

print(f"\nSUMMARY: {passed} PASS, {failed} FAIL")
raise SystemExit(1 if failed else 0)
