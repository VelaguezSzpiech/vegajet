"""Wake a timed Desktop goal after a missed continuation, using only the live owner's RPC."""
import asyncio
import os
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from hermes_cli.gateway_client import GatewayClientError, connect_gateway
from hermes_cli.goals import GoalState, _pid_alive
from hermes_cli.sessions_owner import live_owner


def candidate(db, sid, created, now):
    row = db.execute("SELECT value FROM state_meta WHERE key=?", ("goal:" + sid,)).fetchone()
    if not row:
        return "finished"
    goal = GoalState.from_json(row[0])
    if (goal.created_at != created or goal.status != "active" or now >= goal.campaign_deadline
            or goal.turns_used >= goal.max_turns):
        return "finished"
    if goal.waiting_until > now or (goal.waiting_on_pid and _pid_alive(goal.waiting_on_pid)):
        return None
    if goal.last_verdict not in ("wait", "waiting", "continue", "gate_failed"):
        return None
    if db.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status!='terminal'",
                  (sid,)).fetchone():
        return None
    if db.execute("SELECT 1 FROM async_delegations WHERE parent_session_id=? "
                  "AND (state IN ('running','stalling','finalizing') OR delivery_state='pending')",
                  (sid,)).fetchone():
        return None
    last = db.execute("SELECT seq,request_id,outcome FROM session_admissions "
                      "WHERE target_session_id=? ORDER BY seq DESC LIMIT 1", (sid,)).fetchone()
    if not last or last[2] != "completed" or last[1].startswith("goal-watch-"):
        return None
    return last[0]


async def wake(db, sid, created, seq):
    endpoint = live_owner()
    if endpoint is None:
        return
    async with connect_gateway(endpoint) as client:
        session = await client.rpc("session.resume", session_id=sid)
        if session["running"] or session["pending"] or session["info"].get("archived"):
            return
        jobs = await client.rpc("process.list", session_id=sid)
        if any(job["status"] == "running" for job in jobs["processes"]):
            return
        control = await client.rpc("session.control.read", session_id=sid)
        goal = control["control"]["goal"]
        if not goal or goal["status"] != "active" or goal["created_at"] != created:
            return
        if candidate(db, sid, created, time.time()) != seq:
            return
        receipt = await client.rpc(
            "prompt.submit", session_id=sid, input_id=f"goal-watch-{seq}",
            text="Campaign idle check. Continue only the existing active goal within its original "
                 "scope, deadline and limits. Reconcile the checkpoint, evidence, worker results "
                 "and live tasks before acting. Reassign failed independent tasks with a changed "
                 "approach. Preserve ownership and review gates. Respect every stop or pause.")
        print("Recovery admission", seq, receipt["status"], flush=True)


async def watch(sid, created):
    database = Path(os.environ["HERMES_HOME"]) / "state.db"
    previous = None
    since = time.monotonic()
    print("Watching timed campaign", sid[:16], flush=True)
    while True:
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                seq = candidate(db, sid, created, time.time())
                if seq == "finished":
                    return
                if seq != previous:
                    previous, since = seq, time.monotonic()
                elif seq and time.monotonic() - since >= 120:
                    await wake(db, sid, created, seq)
                    since = time.monotonic()
        except (OSError, sqlite3.Error, GatewayClientError, TimeoutError) as error:
            print("Will recheck", type(error).__name__, flush=True)
        await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(watch(sys.argv[1], float(sys.argv[2])))
