#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Minimal local swarm primitives: fanout, clean-artifact relay, and batch-deferred escalate.

Less harness, more model:
- Code tasks run in ephemeral git worktrees with shared sccache (zero cloned CMake dirs), auto-pruned.
- Non-code tasks run in isolated temp workspaces under /srv/dev-bulk/swarm-work/.
- Relay wipes context, scratch scripts, and failed transcripts between legs.
- Escalate passes only minimal failing reproducers to the next model wave (qwen4 -> nano -> hy41).
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sqlite3
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workload
import swarm_plan
from swarm_delegate import detect_model
from effort import VALID_EFFORTS, normalize_effort

def bin_path(name):
    return shutil.which(name) or str(Path(os.environ.get("VEGAJET_BIN") or (Path.home() / ".local" / "bin")) / name)
WORKTREE_ROOT = Path(os.environ.get("SWARM_WORKTREE_ROOT", "/srv/dev-bulk/swarm-worktrees"))
WORK_ROOT = Path(os.environ.get("SWARM_WORK_ROOT", "/srv/dev-bulk/swarm-work"))
SCCACHE_DIR = Path(os.environ.get("SCCACHE_DIR", "/srv/dev-bulk/cache/sccache"))


class IsolatedWorkspace:
    """Ephemeral git worktree (for code) or isolated temp directory (for non-code)."""

    def __init__(self, run_id, worker_id, repo=None):
        self.repo = Path(repo).resolve() if repo else None
        self.run_id = run_id
        self.worker_id = worker_id
        self.path = None

    def __enter__(self):
        if self.repo:
            WORKTREE_ROOT.mkdir(parents=True, exist_ok=True)
            self.path = WORKTREE_ROOT / f"{self.run_id}-{self.worker_id}"
            subprocess.run(
                ["git", "-C", str(self.repo), "worktree", "add", "--detach", str(self.path), "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            self.path = WORK_ROOT / f"{self.run_id}-{self.worker_id}"
            self.path.mkdir(parents=True, exist_ok=True)
        return self.path

    def env(self):
        e = dict(os.environ)
        SCCACHE_DIR.mkdir(parents=True, exist_ok=True)
        e["SCCACHE_DIR"] = str(SCCACHE_DIR)
        e["SCCACHE_BASEDIRS"] = str(self.path)
        if shutil.which("sccache"):
            e.setdefault("CMAKE_C_COMPILER_LAUNCHER", "sccache")
            e.setdefault("CMAKE_CXX_COMPILER_LAUNCHER", "sccache")
        return e

    def __exit__(self, *_):
        if not self.path:
            return
        if self.repo:
            subprocess.run(
                ["git", "-C", str(self.repo), "worktree", "remove", "--force", str(self.path)],
                capture_output=True,
            )
            subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)
        shutil.rmtree(self.path, ignore_errors=True)


def run_verify(verify_cmd, artifact_path, cwd, env):
    if not verify_cmd:
        return {"ok": True, "score": 1.0, "notes": "no verify cmd"}
    cmd = verify_cmd.replace("{}", shlex.quote(str(artifact_path)))
    r = subprocess.run(["bash", "-c", cmd], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=180)
    last = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        parsed = json.loads(last)
        if isinstance(parsed, dict) and "score" in parsed:
            return {
                "ok": r.returncode == 0 and float(parsed["score"]) > 0,
                "score": float(parsed["score"]),
                "notes": str(parsed.get("notes", ""))[:400],
            }
    except ValueError:
        pass
    return {
        "ok": r.returncode == 0,
        "score": 1.0 if r.returncode == 0 else 0.0,
        "notes": (r.stderr or r.stdout).strip()[-400:],
    }


def call_delegate(model, prompt, effort, max_tokens, context_file=None, lane=1, repeat_guard=False):
    if model=="auto":
        model=detect_model()
        if not model:
            return {"error":"No eligible local model is running"}
    # Stateless fanout IDs are logical workers. Session clients retain explicit lanes.
    if model=="nano":
        lane = (lane-1)%10+1
    cmd = [
        bin_path("swarm-delegate"),
        "--model", model,
        "--effort", effort,
        "--max-tokens", str(max_tokens),
        "--lane", str(lane),
        "--json",
    ]
    if model=="nano":
        cmd.append("--stateless-worker")
    if repeat_guard and model in ("hy41", "auto"):
        cmd.append("--repeat-guard")
    if context_file:
        cmd += ["--context", str(context_file)]
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=3700)
    except subprocess.TimeoutExpired:
        return {"error":"delegate deadline exceeded"}
    if r.returncode not in (0, 1):
        return {"error": (r.stderr or r.stdout).strip()[:400]}
    try:
        data = json.loads(r.stdout)
        reply = data["replies"][0]
        if reply.get("finish_reason") != "stop" or not (reply.get("text") or "").strip():
            reply.setdefault("error", "incomplete or empty response")
        return reply
    except Exception as exc:
        return {"error": f"bad delegate JSON: {exc}"}


def call_pi_rpc(prompt, cwd, env, model_spec=None, effort="max", timeout=600):
    """Spawn an isolated Pi child worker using `pi --mode rpc` and collect its final reply."""
    cmd = [bin_path("pi"), "--mode", "rpc", "--no-session"]
    if model_spec:
        cmd += ["--model", model_spec]
    e = dict(env)
    e["SWARM_EFFORT"] = effort
    e["NANO_EFFORT"] = effort
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=e, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    req = json.dumps({"type": "prompt", "message": prompt}) + "\n"
    try:
        out, err = proc.communicate(input=req, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return {"error": "pi --mode rpc timed out"}
    text_parts = []
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "message_end" and isinstance(ev.get("message"), dict):
            for blk in ev["message"].get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    text_parts.append(blk.get("text", ""))
    reply = {"text": "\n".join(text_parts).strip(), "rc": proc.returncode, "stderr": err[-300:]}
    if proc.returncode:
        reply["error"] = err[-300:].strip() or f"pi exit {proc.returncode}"
    return reply


def cmd_fanout(a):
    plan = getattr(a, "handoff_plan", None)
    if plan is not None:
        try:
            swarm_plan.check_existing(plan)
        except (ValueError, OSError, sqlite3.Error):
            print("handoff plan unavailable; init it before starting workers", file=sys.stderr)
            return 2
    run_id = f"fanout-{uuid.uuid4().hex[:8]}"
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    goal = Path(a.task).read_text(encoding="utf-8") if Path(a.task).is_file() else a.task
    eff = normalize_effort(a.effort, default="max") if a.effort!="auto" else "max"

    if a.effort=="auto" and a.verify:
        eff = "high"

    def run_one(idx):
        with IsolatedWorkspace(run_id, f"w{idx}", repo=a.repo) as ws:
            env = {**os.environ, "SCCACHE_DIR": str(SCCACHE_DIR), "SCCACHE_BASEDIRS": str(ws)}
            for capability in ("VJ_SWARM_PLAN", "VJ_SWARM_WORKER", "VJ_SWARM_PLAN_CLI"):
                env.pop(capability, None)  # a nested fanout must opt in afresh
            if plan is not None:
                # Explicit capability for local shell/Pi workers and verification gates.
                # Do not place scratchpad text in any prompt, request, or telemetry.
                env.update(VJ_SWARM_PLAN=plan, VJ_SWARM_WORKER=str(idx),
                           VJ_SWARM_PLAN_CLI=str(Path(__file__).resolve().parents[2] / "vegajet-run"))
            if a.runner == "cmd":
                r = subprocess.run(
                    ["bash", "-c", a.worker_cmd.replace("{}", str(idx))],
                    cwd=str(ws), env=env, capture_output=True, text=True, timeout=300,
                )
                reply = {"text": r.stdout, "error": (r.stderr or f"exit {r.returncode}") if r.returncode else None}
            elif a.runner == "pi-rpc":
                reply = call_pi_rpc(goal, ws, env, model_spec=a.pi_model, effort=eff)
            else:
                # Default repeat_loop_guard=True for unattended HY4.1 swarm workers.
                reply = call_delegate(
                    a.model, goal, eff, a.max_tokens, context_file=a.context, lane=idx,
                    repeat_guard=not a.no_repeat_guard,
                )
            art = ws / "artifact.txt"
            art.write_text(reply.get("text") or "", encoding="utf-8")
            ver = run_verify(a.verify, art, ws, env) if not reply.get("error") else {"ok": False, "score": 0.0, "notes": reply["error"]}
            # Save only clean artifact & verification receipt; scratch files die with ws.
            saved = out_dir / f"worker_{idx}.artifact.txt"
            saved.write_text(art.read_text(encoding="utf-8"), encoding="utf-8")
            return {"worker": idx, "usage": reply.get("usage"), "metrics": reply.get("swarm_metrics"), "ok": ver["ok"], "score": ver["score"], "notes": ver["notes"], "artifact": str(saved)}

    monitor = workload.Monitor()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run_one, range(1, a.workers + 1)))
    results.sort(key=lambda r: (r["ok"], r["score"]), reverse=True)
    winner = results[0] if results and results[0]["ok"] else None
    if winner:
        shutil.copyfile(winner["artifact"], out_dir / "winner.artifact.txt")
    perf = monitor.finish(sum(r["ok"] for r in results) if a.verify else None)
    perf["failed_output_tokens"] = sum((r["usage"] or {}).get("completion_tokens",0) for r in results if not r["ok"])
    failures = [dict(id=r["worker"],task=goal,reproducer=r["notes"]) for r in results if not r["ok"]]
    (out_dir/"failures.jsonl").write_text("".join(json.dumps(r)+"\n" for r in failures))
    summary = {"performance": perf, "run_id": run_id, "model": a.model, "effort": eff, "winner": winner, "results": results}
    plan_ok = True
    if plan is not None:
        ok = sum(r["ok"] for r in results)
        status = "passed verification" if a.verify else "completed (no verification requested)"
        try:
            summary["plan_receipt"] = swarm_plan.append_receipt(plan, f"{run_id}: {ok}/{len(results)} workers {status}.")
        except (ValueError, OSError, sqlite3.Error):
            plan_ok = False
            summary["plan_error"] = "receipt not saved; worker artifacts are retained"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if winner and plan_ok else 1


def cmd_relay(a):
    """Iterative clean-room relay: keep ONLY winning verified artifact + gate summary between legs."""
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    goal = Path(a.task).read_text(encoding="utf-8") if Path(a.task).is_file() else a.task
    eff = normalize_effort(a.effort, default="max") if a.effort!="auto" else "max"
    best_artifact = Path(a.start).read_text(encoding="utf-8") if a.start else ""
    best_score = -1.0
    best_notes = "initial"
    history = []

    monitor = workload.Monitor()
    failures = []
    for leg in range(1, a.legs + 1):
        run_id = f"relay-l{leg}-{uuid.uuid4().hex[:6]}"
        if a.effort=="auto":
            eff = "max" if failures else "high"
        leg_prompt = goal
        if best_artifact:
            leg_prompt += f"\n\nCURRENT VERIFIED ARTIFACT (score={best_score}):\n{best_artifact}\n\nOBJECTIVE GATE FEEDBACK:\n{best_notes}\n\nProduce an improved complete artifact."
        if failures:
            leg_prompt += "\nPrevious verification failure to correct:\n"+failures[-1]
        with IsolatedWorkspace(run_id, "leg", repo=a.repo) as ws:
            env = {**os.environ, "SCCACHE_DIR": str(SCCACHE_DIR), "SCCACHE_BASEDIRS": str(ws)}
            if a.runner == "cmd":
                env["RELAY_LEG"] = str(leg)
                env["RELAY_BEST_FILE"] = str(out_dir / "best.artifact.txt") if best_artifact else ""
                r = subprocess.run(["bash", "-c", a.worker_cmd], cwd=str(ws), env=env, capture_output=True, text=True, timeout=300)
                reply = {"text": r.stdout, "error": (r.stderr or f"exit {r.returncode}") if r.returncode else None}
            else:
                reply = call_delegate(
                    a.model, leg_prompt, eff, a.max_tokens, context_file=a.context, lane=1,
                    repeat_guard=not a.no_repeat_guard,
                )
            art = ws / "artifact.txt"
            art.write_text(reply.get("text") or "", encoding="utf-8")
            # Intentionally verify in this isolated workspace; any scratch files in ws are wiped on __exit__.
            ver = run_verify(a.verify, art, ws, env) if not reply.get("error") else {"ok": False, "score": 0.0, "notes": reply["error"]}
            kept = ver["ok"] and ver["score"] > best_score
            if kept:
                best_score = ver["score"]
                best_artifact = art.read_text(encoding="utf-8")
                best_notes = ver["notes"]
                (out_dir / "best.artifact.txt").write_text(best_artifact, encoding="utf-8")
            history.append({"leg": leg,"effort":eff,"metrics":reply.get("swarm_metrics"), "ok": ver["ok"], "score": ver["score"], "kept": kept, "notes": ver["notes"]})
            if ver["ok"]:
                failures.clear()
            else:
                failures.append(str(ver["notes"])[:400])
                if len(failures)>=3:
                    break
    (out_dir/"failures.jsonl").write_text(json.dumps(dict(task=goal,reproducer=failures[-1]))+"\n" if failures else "")
    summary = {"performance":monitor.finish(sum(r["ok"] for r in history) if a.verify else None),"best_score": best_score, "best_artifact": str(out_dir / "best.artifact.txt") if best_score >= 0 else None, "legs": history}
    (out_dir / "relay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if best_score > 0 else 1


def cmd_escalate(a):
    """Batch-deferred escalation: pass only minimal failing reproducers to the next model wave."""
    items = [json.loads(line) for line in Path(a.failures).read_text(encoding="utf-8").splitlines() if line.strip()]
    eff = normalize_effort(a.effort, default="max") if a.effort!="auto" else "max"
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    def process(entry):
        idx,item = entry
        # Strip bloated logs: pass only spec + minimal reproducer.
        prompt = (
            f"TASK:\n{item.get('task', '')}\n\n"
            f"MINIMAL FAILING REPRODUCER / ORACLE:\n{item.get('reproducer', '')}\n\n"
            "Return the complete minimal fix."
        )
        reply = call_delegate(a.to_model, prompt, eff, a.max_tokens, lane=((idx - 1) % a.workers) + 1)
        return {"id": item.get("id", idx), "to_model": a.to_model, "effort": eff, "reply": reply}
    # Cluster shared task prefixes while retaining output order by input position.
    ordered = sorted(enumerate(items,1),key=lambda entry:str(entry[1].get("task",""))[:512])
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs = {idx:pool.submit(process,(idx,item)) for idx,item in ordered}
        results = [jobs[i].result() for i in range(1,len(items)+1)]
    (out_dir / "escalated.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"escalated": len(results), "to_model": a.to_model, "out": str(out_dir / "escalated.json")}, indent=2))
    return int(any(r["reply"].get("error") for r in results))


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarm", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    swarm_plan.register(sub)

    metrics = sub.add_parser("metrics",help="local aggregate timing and usage counters")
    metrics.add_argument("--seconds",type=int,default=300)
    metrics.set_defaults(func=lambda a: print(json.dumps(workload.report(a.seconds),indent=2)))
    f = sub.add_parser("fanout", help="launch N parallel workers in isolated workspaces against a verification gate")
    f.add_argument("--task", required=True, help="task prompt string or file path")
    f.add_argument("--out", required=True, help="output directory for verified artifacts")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--model", choices=("auto", "hy41", "nano", "qwen4", "ds41"), default="auto")
    f.add_argument("--profile", choices=("nano-fast", "nano-swarm", "qwen4-250k", "qwen4-118k"), default=None)
    f.add_argument("--effort", choices=(*VALID_EFFORTS,"auto"), default=os.environ.get("SWARM_EFFORT", "max"))
    f.add_argument("--no-repeat-guard", action="store_true", help="disable unattended HY4.1 repeat-loop guard")
    f.add_argument("--max-tokens", type=int, default=16384)
    f.add_argument("--context", help="shared static context file")
    f.add_argument("--repo", help="git repo path for ephemeral worktree isolation")
    f.add_argument("--verify", help="executable verification command ({} replaced by artifact path)")
    f.add_argument("--runner", choices=("delegate", "pi-rpc", "cmd"), default="delegate")
    f.add_argument("--pi-model", help="model id for --runner pi-rpc")
    f.add_argument("--worker-cmd", help="shell command for --runner cmd (testing/custom)")
    f.add_argument("--handoff-plan", metavar="NAME", help="private existing plan for local workers + count-only completion receipt")
    f.set_defaults(func=cmd_fanout)

    r = sub.add_parser("relay", help="clean-room iterative loop wiping scratch/context between legs")
    r.add_argument("--task", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--legs", type=int, default=3)
    r.add_argument("--start", help="optional starting artifact file")
    r.add_argument("--model", choices=("auto", "hy41", "nano", "qwen4", "ds41"), default="auto")
    r.add_argument("--effort", choices=(*VALID_EFFORTS,"auto"), default=os.environ.get("SWARM_EFFORT", "max"))
    r.add_argument("--no-repeat-guard", action="store_true", help="disable unattended HY4.1 repeat-loop guard")
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--context")
    r.add_argument("--repo")
    r.add_argument("--verify", required=True)
    r.add_argument("--runner", choices=("delegate", "cmd"), default="delegate")
    r.add_argument("--worker-cmd")
    r.set_defaults(func=cmd_relay)

    e = sub.add_parser("escalate", help="batch-deferred handoff of failing reproducers to the next model wave")
    e.add_argument("--failures", required=True, help="JSONL file with {id, task, reproducer}")
    e.add_argument("--to-model", choices=("qwen4", "nano", "hy41", "ds41"), required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--effort", choices=(*VALID_EFFORTS,"auto"), default=os.environ.get("SWARM_EFFORT", "max"))
    e.add_argument("--max-tokens", type=int, default=16384)
    e.set_defaults(func=cmd_escalate)

    a = p.parse_args(argv)
    if not 1<=getattr(a,"workers",1) or not 1<=getattr(a,"seconds",1)<=86400:
        p.error("workers must be positive and seconds 1..86400")
    if getattr(a,"profile",None):
        pinned = a.profile.split("-",1)[0]
        if a.model not in ("auto",pinned):
            p.error("profile and model disagree")
        a.model=pinned
        os.environ["SWARM_PROFILE"]=a.profile
    if getattr(a,"runner",None)=="delegate" and a.model=="auto":
        a.model=detect_model()
        if not a.model:
            p.error("No eligible local model is running")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
