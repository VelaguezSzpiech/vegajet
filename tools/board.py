#!/usr/bin/env python3
"""
board.py — git-backed task board so any number of AI sessions (Claude Code, Codex,
Gemini CLI, OpenCode) can pull work in parallel without a human dispatcher.

How it stays race-free: the board is an orphan branch `board` with one JSON file per
task. Every mutation is: fetch -> reset to origin/board -> check -> write -> commit ->
push. A push that loses the race is rejected by git, and we retry from fresh state.
That way two agents can never both claim the same task.

Setup (once, by the conductor):
  git worktree add --orphan -b board ../vj-board      # or: python3 tools/board.py init ...
  python3 tools/board.py init --csv backlog/ISSUES_v3_SPRINT.csv

Agents:
  export VJ_BOARD_DIR=../vj-board AGENT_ID=codex-1 AGENT_VENDOR=codex AGENT_CAPS=systems,cpp,kernels
  python3 tools/board.py next --claim          # claim the best ready task for me (prints JSON)
  python3 tools/board.py heartbeat VJ-203      # extend my lease (every <= 60 min)
  python3 tools/board.py review VJ-203 --pr https://github.com/.../pull/42
  python3 tools/board.py done VJ-203           # after merge (conductor usually does this)
  python3 tools/board.py release VJ-203 --note "hit usage window; handoff in PR"
  python3 tools/board.py block VJ-203 --reason "contract gap: Plan lacks offload ids"
  python3 tools/board.py status                # board summary
"""
import argparse, csv, datetime as dt, json, os, subprocess, sys, time
from pathlib import Path

BOARD = Path(os.environ.get("VJ_BOARD_DIR", "../vj-board"))
REMOTE = os.environ.get("VJ_BOARD_REMOTE", "origin")
BRANCH = "board"
LEASE_MIN = int(os.environ.get("VJ_LEASE_MIN", "90"))
WIP_PER_AGENT = 1

def now(): return dt.datetime.now(dt.timezone.utc)
def iso(t): return t.strftime("%Y-%m-%dT%H:%M:%SZ")
def parse(s): return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)

def git(*a, check=True):
    r = subprocess.run(["git", "-C", str(BOARD), *a], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r

def sync():
    git("fetch", "-q", REMOTE, BRANCH)
    git("reset", "-q", "--hard", f"{REMOTE}/{BRANCH}")

def load():
    d = BOARD / "tasks"
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}

def save(t):
    t["updated"] = iso(now())
    (BOARD / "tasks" / f"{t['id']}.json").write_text(json.dumps(t, indent=1, sort_keys=True) + "\n")

def transact(fn, msg, tries=8):
    """fn(tasks) -> (changed_task_or_list|None, result). Retries on push race."""
    for i in range(tries):
        sync()
        tasks = load()
        changed, result = fn(tasks)
        if not changed:
            return result
        for t in (changed if isinstance(changed, list) else [changed]):
            save(t)
        git("add", "-A", "tasks")
        git("commit", "-q", "-m", msg)
        if git("push", "-q", REMOTE, f"HEAD:{BRANCH}", check=False).returncode == 0:
            return result
        time.sleep(0.3 + i * 0.4)          # lost the race: refetch and re-decide
    raise SystemExit("board busy: gave up after retries")

def lease_expired(t):
    return t.get("lease_until") and parse(t["lease_until"]) < now()

def deps_done(t, tasks):
    return all(tasks.get(d, {}).get("status") == "done" for d in t.get("deps", []))

def claimable(t, tasks, caps):
    if t["status"] not in ("ready", "claimed"):
        return False
    if t["status"] == "claimed" and not lease_expired(t):
        return False
    if t.get("rig", "").startswith("hw:") and not t.get("hw_present"):
        return False                       # waits for hardware arrival
    if caps and not set(t.get("caps", [])) & set(caps):
        return False
    return deps_done(t, tasks)

def rank(t, vendor):
    return (t.get("priority", 9), 0 if t.get("preferred", "").lower() == (vendor or "").lower() else 1,
            t.get("start_day", 99), t["id"])

def me():
    return os.environ.get("AGENT_ID") or sys.exit("set AGENT_ID")

# ---------------------------------------------------------------- commands
def cmd_init(a):
    BOARD.mkdir(parents=True, exist_ok=True)
    (BOARD / "tasks").mkdir(exist_ok=True)
    for row in csv.DictReader(open(a.csv)):
        t = {k: v for k, v in row.items()}
        t["priority"] = int(t.get("priority") or 5)
        t["start_day"] = int(t.get("start_day") or 1)
        t["due_day"] = int(t.get("due_day") or t["start_day"])
        t["est_h"] = float(t.get("est_h") or 4)
        t["caps"] = [c for c in (t.get("caps") or "").split(";") if c]
        t["deps"] = [d for d in (t.get("deps") or "").split(";") if d]
        t.update(status="ready", owner="", lease_until="", pr="", notes=[])
        if t.get("lead_agent", "").lower() == "owner":
            t["caps"] = ["owner"]
        save(t)
    print(f"wrote {len(list((BOARD/'tasks').glob('*.json')))} tasks to {BOARD/'tasks'}; commit + push branch '{BRANCH}'")

def cmd_next(a):
    agent, vendor = me(), os.environ.get("AGENT_VENDOR", "")
    caps = [c for c in (a.caps or os.environ.get("AGENT_CAPS", "")).split(",") if c]
    def fn(tasks):
        mine = [t for t in tasks.values() if t.get("owner") == agent and t["status"] == "claimed" and not lease_expired(t)]
        if len(mine) >= WIP_PER_AGENT:
            return None, {"already_working_on": mine[0]}
        cands = sorted((t for t in tasks.values() if claimable(t, tasks, caps)), key=lambda t: rank(t, vendor))
        if not cands:
            return None, {"idle": True, "reason": "no ready task matches caps; check `status`"}
        t = cands[0]
        if not a.claim:
            return None, {"suggest": t}
        if t["status"] == "claimed":
            t["notes"].append(f"{iso(now())} lease of {t['owner']} expired; reclaimed by {agent}")
        t.update(status="claimed", owner=agent, lease_until=iso(now() + dt.timedelta(minutes=LEASE_MIN)))
        return t, {"claimed": t}
    print(json.dumps(transact(fn, f"claim by {agent}"), indent=1))

def _mutate(task_id, agent_check, **upd):
    def fn(tasks):
        t = tasks.get(task_id)
        if not t:
            return None, {"error": f"no task {task_id}"}
        if agent_check and t.get("owner") not in (me(), ""):
            return None, {"error": f"{task_id} is owned by {t['owner']}"}
        note = upd.pop("_note", None)
        if note:
            t["notes"].append(f"{iso(now())} {os.environ.get('AGENT_ID','?')}: {note}")
        t.update(upd)
        return t, {"ok": t["id"], "status": t["status"]}
    return fn

def cmd_simple(a):
    agent = os.environ.get("AGENT_ID", "conductor")
    lease = iso(now() + dt.timedelta(minutes=LEASE_MIN))
    m = {
      "heartbeat": dict(lease_until=lease),
      "review":    dict(status="review", pr=getattr(a, "pr", "") or "", lease_until="", _note="PR opened"),
      "done":      dict(status="done", lease_until="", _note="merged"),
      "release":   dict(status="ready", owner="", lease_until="", _note=getattr(a, "note", None) or "released"),
      "block":     dict(status="blocked", lease_until="", _note=getattr(a, "reason", None)),
      "unblock":   dict(status="ready", owner="", _note="unblocked"),
      "hw":        dict(hw_present=True, _note="hardware detected"),
    }[a.cmd]
    own = a.cmd in ("heartbeat", "review", "release")
    print(json.dumps(transact(_mutate(a.id, own, **m), f"{a.cmd} {a.id} by {agent}")))

def cmd_note(a):
    print(json.dumps(transact(_mutate(a.id, False, _note=a.text), f"note {a.id}")))

def cmd_status(a):
    sync(); tasks = load()
    order = ["claimed", "review", "ready", "blocked", "done"]
    by = {s: [t for t in tasks.values() if t["status"] == s] for s in order}
    ready_now = [t for t in by["ready"] if deps_done(t, tasks)]
    print(f"done {len(by['done'])}/{len(tasks)} · in progress {len(by['claimed'])} · review {len(by['review'])} "
          f"· ready now {len(ready_now)} · waiting on deps {len(by['ready'])-len(ready_now)} · blocked {len(by['blocked'])}")
    for s in ["claimed", "review", "blocked"]:
        for t in sorted(by[s], key=lambda t: t["id"]):
            flag = "  LEASE EXPIRED" if s == "claimed" and lease_expired(t) else ""
            print(f"  {s:8} {t['id']:7} {t['owner'] or '-':12} {t['title'][:60]}{flag}")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("init"); p.add_argument("--csv", required=True); p.set_defaults(f=cmd_init)
    p = sp.add_parser("next"); p.add_argument("--caps"); p.add_argument("--claim", action="store_true"); p.set_defaults(f=cmd_next)
    for c in ("heartbeat", "done", "unblock", "hw"):
        p = sp.add_parser(c); p.add_argument("id"); p.set_defaults(f=cmd_simple)
    p = sp.add_parser("review"); p.add_argument("id"); p.add_argument("--pr", required=True); p.set_defaults(f=cmd_simple)
    p = sp.add_parser("release"); p.add_argument("id"); p.add_argument("--note"); p.set_defaults(f=cmd_simple)
    p = sp.add_parser("block"); p.add_argument("id"); p.add_argument("--reason", required=True); p.set_defaults(f=cmd_simple)
    p = sp.add_parser("note"); p.add_argument("id"); p.add_argument("--text", required=True); p.set_defaults(f=cmd_note)
    p = sp.add_parser("status"); p.set_defaults(f=cmd_status)
    a = ap.parse_args(); a.f(a)

if __name__ == "__main__":
    main()
