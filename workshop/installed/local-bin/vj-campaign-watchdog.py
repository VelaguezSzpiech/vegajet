"""Self-healing watchdog for the VegaJet Native 15 Hermes campaign goal (run by vj-campaign-watchdog.timer).

Each run: make sure the gateway is up, make sure the campaign session carries an idle-wake heartbeat, resume
the goal when it paused (with backoff when it keeps re-blocking), renew it when its time/turn budget ran out
before completion. Never touches GPUs, guards or hardware; hardware hazards are handled by the campaign
itself under Build-and-closeout.md §C (GPU submissions pause, CPU work continues).
"""
import asyncio, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "$HOME/.hermes/hermes-agent")
os.environ.setdefault("HERMES_HOME", "$HOME/.hermes/profiles/vegajet")

SESSION = os.environ.get("VJ_SESSION", "local-efa07e9f041d77df061eb8b4444a8eed781f028ee1dd08287d55eeb5911bc4a8")
STATE = Path.home() / ".local/state/vj-campaign-watchdog.json"
LOG = Path.home() / ".local/state/vj-campaign-watchdog.log"
HEARTBEAT_EVERY = 15 * 60
BACKOFF = [0, 5, 10, 20, 40, 60]  # minutes between consecutive resumes that made no new progress
HEARTBEAT_PROMPT = (
    "[self-heal] Campaign watchdog wake: the session went idle. Run ~/.local/bin/vj-gpu-health, re-read "
    "$HOME/Documents/VegaJet-Audit/Build-and-closeout.md §C (self-healing rules), reconcile the "
    "checkpoint and live workers, then immediately continue the next highest-value open N01-N15 action. "
    "Software device faults are failed attempts to fix and retry, never campaign stops; a hardware hazard "
    "pauses GPU submissions only, all CPU lanes keep running. Recover dead workers and refill parallel lanes."
)


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")
    print(msg)


def load():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def ensure_gateway():
    r = subprocess.run(["systemctl", "--user", "is-active", "hermes-gateway"], capture_output=True, text=True)
    if r.stdout.strip() != "active":
        log(f"gateway {r.stdout.strip() or 'unknown'}: restarting")
        subprocess.run(["systemctl", "--user", "reset-failed", "hermes-gateway"], capture_output=True)
        subprocess.run(["systemctl", "--user", "start", "hermes-gateway"], capture_output=True)
        time.sleep(20)


async def main():
    from hermes_cli.gateway_client import connect_gateway
    st = load()
    ensure_gateway()
    async with connect_gateway() as c:
        async def auto(kind, call, *args, **kwargs):
            r = await c.rpc("session.automation", session_id=SESSION, kind=kind, call=call,
                            args=list(args), kwargs=kwargs)
            if r.get("error"):
                raise RuntimeError(f"{kind}.{call}: {r['error']}")
            return json.loads(r["state"]) if r.get("state") else None, r.get("value")

        goal, _ = await auto("goal", "state")
        if not goal:
            log("no goal on campaign session; nothing to do")
            return
        status, used = goal.get("status"), goal.get("turns_used", 0)
        if status == "done":
            log(f"goal DONE at turn {used}: {goal.get('last_reason', '')[:200]}")
            await auto("heartbeat", "clear")
            subprocess.run(["systemctl", "--user", "disable", "--now", "vj-campaign-watchdog.timer"])
            return

        hb, _ = await auto("heartbeat", "state")
        if (not hb or hb.get("status") != "active" or hb.get("prompt") != HEARTBEAT_PROMPT
                or (status == "active" and hb.get("interval_seconds") != HEARTBEAT_EVERY
                    and used > st.get("resumed_at_turn", -1))):
            await auto("heartbeat", "set", HEARTBEAT_PROMPT, HEARTBEAT_EVERY)
            log(f"idle-wake heartbeat set every {HEARTBEAT_EVERY // 60} min")

        if status != "paused":
            st.update(strikes=0 if used > st.get("resumed_at_turn", -1) + 2 else st.get("strikes", 0))
            save(st)
            return

        reason = goal.get("paused_reason") or ""
        expired = bool(re.search(r"deadline|time expired", reason, re.I))
        exhausted = "turn" in reason.lower() and "budget" in reason.lower() or used >= goal.get("max_turns", 1)
        strikes = st.get("strikes", 0)
        wait = BACKOFF[min(strikes, len(BACKOFF) - 1)] * 60
        if time.time() - st.get("last_resume", 0) < wait:
            log(f"paused ({reason[:120]}); backoff {wait // 60} min, strike {strikes}")
            return

        if expired:
            text = re.sub(r"^\[campaign(?: \d+d)?", "[campaign 7d", goal["goal"], count=1)
            await auto("goal", "set", text, max_turns=max(1000, goal.get("max_turns", 0)))
            log(f"campaign window expired at turn {used}: renewed as a fresh 7-day goal")
        else:
            await auto("goal", "resume", reset_budget=True)
            log(f"resumed goal (turn {used}, budget reset={exhausted}); was: {reason[:300]}")
        # Wake the idle session now: the heartbeat fires within seconds once due.
        await auto("heartbeat", "set", HEARTBEAT_PROMPT, 60)
        st.update(last_resume=time.time(), resumed_at_turn=used, strikes=strikes + 1)
        save(st)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # gateway draining/updating/restarting: never crash the timer, retry next cycle
        log(f"gateway not reachable ({type(exc).__name__}: {str(exc)[:200]}); retrying next cycle")
