"""Strictly offline, read-only delta verification for B/final preinstall delta."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

B = Path("/srv/dev-bulk/builds/m5n/fast")
W = B / "final"
BASE = W / "baseline-audit"
M = B.parent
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


def parse_sums(path):
    entries = {}
    for line in path.read_text().splitlines():
        dig, rel = line.split(None, 1)
        entries[rel] = dig
    return entries


# 1. Exact delta scope vs baseline-audit
base_sums = parse_sums(BASE / "approved.sha256")
cur_sums = parse_sums(W / "approved.sha256")
check(set(base_sums) == set(cur_sums), "approved.sha256 exact key set unchanged", f"{len(cur_sums)} entries")

changed_sums = sorted(k for k in cur_sums if base_sums[k] != cur_sums[k])
check(
    changed_sums == ["deploy.py", "docs/SWARM.md", "docs/inputs.json"],
    "only expected 3 approved.sha256 entries changed",
    str(changed_sums),
)

for rel, dig in cur_sums.items():
    p = Path(rel) if rel.startswith("/") else (W / rel)
    check(p.is_file() and sha(p) == dig, f"current approved.sha256 valid: {rel}")

for rel, base_name in [("deploy.py", "deploy.py"), ("docs/SWARM.md", "SWARM.md"), ("docs/inputs.json", "inputs.json")]:
    p = BASE / base_name
    check(p.is_file() and sha(p) == base_sums[rel], f"baseline-audit/{base_name} matches baseline approved.sha256")

# 2. docs/inputs.json delta
base_inputs = json.loads((BASE / "inputs.json").read_text())
cur_inputs = json.loads((W / "docs/inputs.json").read_text())
check(set(base_inputs) == set(cur_inputs), "docs/inputs.json exact key set unchanged", f"{len(cur_inputs)} entries")
changed_inputs = sorted(k for k in cur_inputs if base_inputs[k] != cur_inputs[k])
check(changed_inputs == ["docs/SWARM.md"], "only docs/SWARM.md changed in docs/inputs.json", str(changed_inputs))
for k, dig in cur_inputs.items():
    p = Path(k) if k.startswith("/") else (W / k)
    check(p.is_file() and sha(p) == dig, f"current docs/inputs.json valid: {k}")

# 3. delta.diff matches actual diff(baseline-audit/deploy.py, deploy.py)
old_lines = (BASE / "deploy.py").read_text().splitlines(keepends=True)
new_lines = (W / "deploy.py").read_text().splitlines(keepends=True)
gen_diff = list(difflib.unified_diff(old_lines, new_lines, fromfile="a", tofile="b"))
file_diff = (W / "delta.diff").read_text().splitlines(keepends=True)
check(
    gen_diff[2:] == file_diff[2:],
    "delta.diff hunks match baseline-audit/deploy.py vs deploy.py byte-for-byte",
    f"{len(file_diff)} lines",
)

# 4. Syntax and AST checks on deploy.py
tree = ast.parse((W / "deploy.py").read_text(), str(W / "deploy.py"))
check(isinstance(tree, ast.Module), "deploy.py ast.parse OK")

deploy_src = (W / "deploy.py").read_text()
check("dict(path=str(f),sha256=sha(f))" in deploy_src, "digest binding checks both path and sha256")
check("'deploy-review','deploy-delta','s4clientfinal','afinal'" in deploy_src, "reviewer gate includes deploy-delta")
check("ast.literal_eval(" in deploy_src, "GRANT line parsed with ast.literal_eval")
check("status['jobs'][0]['id']==lease['id']" in deploy_src, "active job ID bound to golden GRANT lease")
check(
    "lease['cards']==[0,1,2] and lease['power_cap']==175 and lease['mclk_mhz']==1140" in deploy_src,
    "golden lease enforces cards/power_cap/mclk_mhz",
)
check(
    "signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGINT,signal.SIGTERM,signal.SIGHUP})" in deploy_src
    and "finally:signal.pthread_sigmask(signal.SIG_SETMASK,blocked)" in deploy_src,
    "signal mask blocks and restores SIGINT/SIGTERM/SIGHUP around do_install",
)

# 5. SWARM.md delta scope and parity with client code
old_swarm = (BASE / "SWARM.md").read_text().splitlines()
new_swarm = (W / "docs/SWARM.md").read_text().splitlines()
swarm_diffs = [
    (i + 1, a, b)
    for i, (a, b) in enumerate(zip(old_swarm, new_swarm))
    if a != b
]
check(len(old_swarm) == len(new_swarm) and len(swarm_diffs) == 1 and swarm_diffs[0][0] == 39,
      "docs/SWARM.md changes only line 39", f"changed lines={[x[0] for x in swarm_diffs]}")
pi_nano_src = (STAGE / "client/pi-nano").read_text()
ts_src = (STAGE / "client/nano-swarm.ts").read_text()
check('actual not in ("q8", "turbo")' in pi_nano_src, "pi-nano matches SWARM.md unpinned golden rule")
check('selected !== "q8" && selected !== "turbo"' in ts_src, "nano-swarm.ts matches SWARM.md unpinned golden rule")

# 6. Golden GRANT log format check (read-only)
grant_lines = [l for l in (W / "logs/golden-q8.log").read_text().splitlines() if l.startswith("GRANT ")]
check(len(grant_lines) == 1, "logs/golden-q8.log has exactly 1 GRANT line", f"count={len(grant_lines)}")
if grant_lines:
    lease = ast.literal_eval(grant_lines[0].split(" ", 1)[1])
    check(
        isinstance(lease, dict)
        and isinstance(lease.get("id"), str)
        and len(lease["id"]) == 32
        and lease.get("cards") == [0, 1, 2]
        and lease.get("power_cap") == 175
        and lease.get("mclk_mhz") == 1140
        and lease.get("state") == "reserved",
        "golden-q8.log GRANT dict matches deploy.py assertions",
        f"id={lease.get('id')}",
    )

# 7. Old report schema check (wave-3 protected3254e2a4)
old_rep_path = B / "wave-3/legacy/runs/protected3254e2a4/report.json"
old_rep = json.loads(old_rep_path.read_text())
check(
    old_rep.get("verdict") == "PASS"
    and old_rep.get("sizes") == [8, 9, 10]
    and old_rep.get("profile") == "q8"
    and set(old_rep.get("results", {})) == {"batches", "slot_isolation", "failures", "lease", "status"}
    and all(isinstance(v, dict) and v.get("ok") is True for v in old_rep["results"].values())
    and set(old_rep.get("clients", {})) == {"unchanged", "staged"}
    and all(
        set(old_rep["clients"][k]) == {"path", "sha256"}
        and isinstance(old_rep["clients"][k]["path"], str)
        and len(old_rep["clients"][k]["sha256"]) == 64
        for k in ("unchanged", "staged")
    ),
    "protected3254e2a4/report.json schema matches deploy.py guard() expectations",
)
# Also verify live client files exist and unchanged matches old report digest
unchanged_f = M / "release/src/tools/m5n/nano_delegate.py"
staged_f = STAGE / "client/nano-delegate"
check(
    unchanged_f.is_file() and sha(unchanged_f) == old_rep["clients"]["unchanged"]["sha256"],
    "release unchanged nano_delegate.py digest matches protected3254e2a4",
)
check(staged_f.is_file(), "staged t4/client/nano-delegate exists", sha(staged_f)[:12])

# 8. Pending guardedt4 report (expected absent by design)
guarded_path = W / "legacy/runs/guardedt4/report.json"
print(f"[INFO] guardedt4/report.json exists: {guarded_path.exists()} (pending by design pre-run)")

# 9. Simulate guard() logic on synthetic valid + tampered dicts (pure CPU, no deploy.py execution)
def check_clients_binding(reg, unchanged_p, staged_p):
    for name, f in [("unchanged", unchanged_p), ("staged", staged_p)]:
        if reg["clients"][name] != dict(path=str(f), sha256=sha(f)):
            return False
    return True

good_reg = {
    "clients": {
        "unchanged": {"path": str(unchanged_f), "sha256": sha(unchanged_f)},
        "staged": {"path": str(staged_f), "sha256": sha(staged_f)},
    }
}
bad_sha = {
    "clients": {
        "unchanged": dict(good_reg["clients"]["unchanged"]),
        "staged": {"path": str(staged_f), "sha256": "0" * 64},
    }
}
bad_path = {
    "clients": {
        "unchanged": dict(good_reg["clients"]["unchanged"]),
        "staged": {"path": str(old_rep["clients"]["staged"]["path"]), "sha256": sha(staged_f)},
    }
}
extra_key = {
    "clients": {
        "unchanged": dict(good_reg["clients"]["unchanged"]),
        "staged": {"path": str(staged_f), "sha256": sha(staged_f), "extra": 1},
    }
}
check(check_clients_binding(good_reg, unchanged_f, staged_f), "binding accepts exact path+sha256")
check(not check_clients_binding(bad_sha, unchanged_f, staged_f), "binding rejects tampered sha256")
check(not check_clients_binding(bad_path, unchanged_f, staged_f), "binding rejects wrong path")
check(not check_clients_binding(extra_key, unchanged_f, staged_f), "binding rejects extra key")

# 10. Prior PASS reviews + spec5 decision
check(json.loads((B / "spec5/decision.json").read_text())["decision"] == "DROP", "spec5/decision.json == DROP")
for name in ("deploy-review", "s4clientfinal", "afinal"):
    body = (B / "agents" / name / "RESULT.md").read_text().replace("*", "").replace("`", "")
    check("VERDICT: PASS" in body and "VERDICT: FAIL" not in body, f"prior review {name} passes guard")

# 11. gpuq broker status schema check (read-only source inspection)
broker_src = Path("/srv/dev/projects/gpuq-coordinator/broker.py").read_text()
check(
    "return self.reply(jobs=rows,mode=mode,**info)" in broker_src
    and "r['cards'] = cards(r['mask'])" in broker_src
    and "dict(zip(('id','uid','mask','state','created','changed'), row))" in broker_src,
    "gpuq broker.py status returns mode + jobs list with id/uid/mask/state/cards",
)

print(f"\nSUMMARY: {passed} PASS, {failed} FAIL")
raise SystemExit(1 if failed else 0)
