# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-206: measure the quality curve ``q(p)`` and write a ``.vjscore`` file.

The driver owns one question: how much suite quality survives when a fraction
``p`` (percent) of a model's experts is pruned?  Answering it with a seven-point
sweep costs 11.2 h on the primary model; the sprint budget is 3.2 h, so the
curve is measured by bisection on the quality budget:

* three screening runs (``--screen-items`` items, 100 for AutoCut) at ``p = 0``,
  ``p_max / 2`` and the midpoint of the half-interval that contains the budget;
* one full suite at the interpolated crossing ``q(p*) = threshold``.

The launcher is a command template that starts (or points at) a server for one
prune fraction.  ``{p}`` and ``{port}`` are substituted and the child process
also sees ``VJ_AUTOCUT_P``, ``VJ_EVAL_PORT`` and ``VJ_EVAL_BASE_URL``, so both
an environment-driven and a flag-driven server work::

    --launcher "./build/vegajet serve --model model.GGUF --port {port}"
    --launcher "env VJ_AUTOCUT_P={p} ./run-serve.sh --port {port}"

Every finished point is written to the output file, so an interrupted run
resumes: points already present are not measured again.  ``q(p)`` is the suite
score relative to ``p = 0``; a piecewise-linear non-increasing curve is fitted
through the screening points with a pool-adjacent-violators (isotonic) fix for
noisy measurements.
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import signal
import socket
import subprocess
import tempfile
import time

from . import Client, __version__ as VJ_EVAL_VERSION
from .kld import run_kld
from .suite import run_suite
from .tasks import select_items

VJSCORE_SCHEMA = "vegajet.vjscore.v1"
POINT_MODES = ("full", "screen")
DEFAULT_THRESHOLD = 0.98
DEFAULT_MAX_KLD = 0.02
DEFAULT_SCREEN_ITEMS = 100
SCREEN_COUNT = 3
_P_EPS = 0.005


class CurveError(ValueError):
    """A driver input or measurement problem that must stop the curve."""


# --------------------------------------------------------------------------- helpers
def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def round_p(p):
    """Prune fractions are stored with two decimals; ``p`` is a percentage."""
    return round(float(p), 2)


def format_p(p):
    """Stable human form for templates and logs (``50``, ``12.5``, ``0.25``)."""
    text = ("%.2f" % float(p)).rstrip("0").rstrip(".")
    return text or "0"


def _git_sha():
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def load_score(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_score(path, doc):
    """Atomic write: a resumed run never sees a half-written file."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vjscore-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- q(p)
def isotonic_decreasing(values):
    """Pool-adjacent-violators fit that is non-increasing.

    A measured ``q`` that rises with ``p`` is noise (100-item screens carry a
    ±1 item step); the fit merges the offending neighbours instead of letting
    the interpolator produce a non-physical curve.
    """
    values = [float(value) for value in values]
    if len(values) < 2:
        return values
    blocks = []  # [sum of -q, count]
    for value in values:
        blocks.append([-value, 1])
        while len(blocks) > 1:
            left = blocks[-2][0] / blocks[-2][1]
            right = blocks[-1][0] / blocks[-1][1]
            if left <= right + 1e-12:
                break
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    fitted = []
    for total, count in blocks:
        fitted.extend([-total / count] * count)
    # Float rounding must not leave a visible increase.
    for index in range(1, len(fitted)):
        fitted[index] = min(fitted[index], fitted[index - 1])
    return fitted


def _screen_rows(points):
    return sorted(
        (point for point in points if point.get("mode") == "screen"), key=lambda point: float(point["p"])
    )


def monotone_curve(points):
    """Fit the screening points; returns ``(knots, isotonic_applied)``."""
    rows = _screen_rows(points)
    if not rows:
        return [], False
    measured = [float(point["q"]) for point in rows]
    fitted = isotonic_decreasing(measured)
    applied = any(abs(a - b) > 1e-9 for a, b in zip(measured, fitted))
    return [[float(point["p"]), value] for point, value in zip(rows, fitted)], applied


def interpolate_q(knots, p):
    """Piecewise-linear q at ``p``; clamped to the tested interval."""
    if not knots:
        raise CurveError("cannot interpolate an empty quality curve")
    p = float(p)
    if p <= knots[0][0]:
        return knots[0][1]
    if p >= knots[-1][0]:
        return knots[-1][1]
    for (p1, q1), (p2, q2) in zip(knots, knots[1:]):
        if p1 <= p <= p2:
            if p2 <= p1:
                return q2
            return q1 + (q2 - q1) * (p - p1) / (p2 - p1)
    return knots[-1][1]


def solve_threshold(knots, threshold, p_max):
    """Solve ``q(p*) = threshold`` on the monotone curve, clamped to tested ``p``."""
    if not knots:
        raise CurveError("cannot solve q(p) without screening points")
    threshold = float(threshold)
    if knots[0][1] < threshold:
        return {"p": knots[0][0], "q": knots[0][1], "source": "clamped_zero"}
    for (p1, q1), (p2, q2) in zip(knots, knots[1:]):
        if q1 >= threshold >= q2:
            if q1 <= q2:
                return {"p": p1, "q": q1, "source": "interpolated"}
            p = p1 + (q1 - threshold) * (p2 - p1) / (q1 - q2)
            return {"p": round_p(min(max(p, p1), p2)), "q": threshold, "source": "interpolated"}
    top_p, top_q = knots[-1]
    if top_p > float(p_max):
        top_p = float(p_max)
    return {"p": round_p(top_p), "q": top_q, "source": "clamped_top"}


def plan_screens(p_max, threshold, measured=None):
    """The three screening fractions, in measurement order.

    ``measured`` maps ``p`` to the measured ``q`` of screens already in the
    file.  The third fraction is the midpoint of whichever half contains the
    budget: ``(p_max/2, p_max)`` while the midpoint still passes, otherwise
    ``(0, p_max/2)``.
    """
    p_max = float(p_max)
    if p_max <= 0.0:
        raise CurveError("p_max must be > 0")
    mid = round_p(p_max / 2.0)
    if mid <= 0.0:
        raise CurveError("p_max %.2f is too small for a bisection schedule" % p_max)
    known = {round_p(p): float(q) for p, q in (measured or {}).items()}
    plan = [0.0, mid]
    if mid not in known:
        return plan
    above = known[mid] >= float(threshold)
    if above:
        candidates = [(mid + p_max) / 2.0, (3.0 * mid + p_max) / 4.0, (mid + 3.0 * p_max) / 4.0]
    else:
        candidates = [mid / 2.0, mid / 4.0, 3.0 * mid / 4.0]
    for candidate in candidates:
        value = round_p(candidate)
        if value <= 0.0 or value >= p_max:
            continue
        if all(abs(value - other) > _P_EPS for other in plan):
            plan.append(value)
            return plan
    raise CurveError("cannot place a third screening point between 0 and p=%.2f" % p_max)


# --------------------------------------------------------------------------- process control
class LaunchedServer:
    """One launcher invocation, killed as a process group on exit."""

    def __init__(self, command, env, stop_timeout=20.0):
        self.command = command
        self.env = env
        self.stop_timeout = float(stop_timeout)
        self.process = None
        self._log = None

    def __enter__(self):
        self._log = tempfile.TemporaryFile(mode="w+b")
        self.process = subprocess.Popen(
            self.command,
            shell=True,
            env=self.env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.stop()
        finally:
            if self._log is not None:
                self._log.close()
        return False

    def stop(self):
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
        try:
            process.wait(timeout=self.stop_timeout)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass

    def output_tail(self, limit=1500):
        if self._log is None:
            return ""
        try:
            self._log.flush()
            self._log.seek(0)
            raw = self._log.read()
        except (OSError, ValueError):
            return ""
        text = raw.decode("utf-8", "replace").strip()
        return text[-limit:]


def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def expand_launcher(template, p, port):
    if "{port}" not in template:
        raise CurveError("launcher template must contain {port}")
    return (
        template.replace("{p}", format_p(p))
        .replace("{base_url}", "http://127.0.0.1:%d" % int(port))
        .replace("{port}", str(int(port)))
    )


def wait_for_health(base_url, process, timeout, poll=0.2):
    client = Client(base_url, timeout=5.0)
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise CurveError(
                "launcher exited with code %s before %s/health answered" % (process.returncode, base_url)
            )
        try:
            if (client.health() or {}).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(poll)
    raise CurveError("server at %s did not become healthy within %.0fs" % (base_url, float(timeout)))


# --------------------------------------------------------------------------- driver
class CurveConfig:
    """Everything the curve driver needs; mirrors the CLI one-to-one."""

    def __init__(
        self,
        launcher,
        output,
        model_id,
        p_max=50.0,
        threshold=DEFAULT_THRESHOLD,
        max_kld=DEFAULT_MAX_KLD,
        screen_items=DEFAULT_SCREEN_ITEMS,
        max_tokens=128,
        concurrency=1,
        request_timeout=120.0,
        start_timeout=180.0,
        stop_timeout=20.0,
        api_key=None,
        kld_ref=None,
        kld_cmd=None,
        kld_bootstrap=1000,
        model_sha256="",
        layers=0,
        experts=0,
        rig="",
        cards=0,
        calib_name="default-mix",
        calib_tokens=0,
        calib_domains=(),
        seed_doc=None,
        max_runs=0,
        force=False,
    ):
        self.launcher = launcher
        self.output = output
        self.model_id = model_id
        self.p_max = float(p_max)
        self.threshold = float(threshold)
        self.max_kld = float(max_kld)
        self.screen_items = int(screen_items)
        self.max_tokens = int(max_tokens)
        self.concurrency = int(concurrency)
        self.request_timeout = float(request_timeout)
        self.start_timeout = float(start_timeout)
        self.stop_timeout = float(stop_timeout)
        self.api_key = api_key
        self.kld_ref = kld_ref
        self.kld_cmd = kld_cmd
        self.kld_bootstrap = int(kld_bootstrap)
        self.model_sha256 = model_sha256
        self.layers = int(layers)
        self.experts = int(experts)
        self.rig = rig
        self.cards = int(cards)
        self.calib_name = calib_name
        self.calib_tokens = int(calib_tokens)
        self.calib_domains = tuple(calib_domains or ())
        self.seed_doc = seed_doc
        self.max_runs = int(max_runs)
        self.force = bool(force)
        self._check()

    def _check(self):
        if not self.launcher:
            raise CurveError("a launcher command template is required")
        if "{port}" not in self.launcher:
            raise CurveError("launcher template must contain {port}")
        if not str(self.model_id or "").strip():
            raise CurveError("model id is required (it is sent in every request)")
        if not 0.0 < self.threshold <= 1.0:
            raise CurveError("threshold must be in (0, 1]; got %r" % self.threshold)
        if self.p_max <= 0.0:
            raise CurveError("p_max must be > 0")
        if self.screen_items < SCREEN_COUNT:
            raise CurveError("screen items must be >= %d" % SCREEN_COUNT)
        if self.max_kld < 0.0:
            raise CurveError("max_kld must be >= 0")
        if self.kld_ref and not self.kld_cmd:
            raise CurveError("--kld-ref needs --kld-cmd to produce the candidate dump per p")
        if self.kld_cmd and not self.kld_ref:
            raise CurveError("--kld-cmd needs --kld-ref (the reference dump)")


class CurveDriver:
    """Screens, fits, confirms, and keeps the ``.vjscore`` file resumable."""

    def __init__(self, config, log=None):
        self.config = config
        self.log = log or (lambda message: None)

    # ------------------------------------------------------------------ public
    def run(self):
        doc = self._load()
        executed = 0
        while not self._is_complete(doc):
            if self.config.max_runs and executed >= self.config.max_runs:
                self.log("run budget reached after %d run(s); file stays resumable" % executed)
                break
            p, mode = self._next_target(doc)
            self._refresh(doc)
            self.log("%s run at p=%s" % (mode, format_p(p)))
            point = self._measure(p, mode)
            self._record(doc, point)
            self._refresh(doc)
            write_score(self.config.output, doc)
            executed += 1
        self._refresh(doc)
        write_score(self.config.output, doc)
        return doc

    def status(self, doc):
        return doc["quality_curve"]["status"]

    # ------------------------------------------------------------------ file state
    def _skeleton(self):
        config = self.config
        seed = copy.deepcopy(config.seed_doc or {})
        seed_model = seed.get("model") or {}
        model_id = config.model_id or seed_model.get("id", "")
        now = utc_now()
        doc = {
            "schema": VJSCORE_SCHEMA,
            "model": {
                "id": model_id,
                "sha256": config.model_sha256 or seed_model.get("sha256", ""),
                "layers": config.layers or int(seed_model.get("layers") or 0),
                "experts": config.experts or int(seed_model.get("experts") or 0),
            },
            "calib": {
                "name": config.calib_name,
                "tokens": config.calib_tokens,
                "domains": list(config.calib_domains),
            },
            "hw": {"rig": config.rig, "cards": config.cards},
            "experts": seed.get("experts", {"activation_freq": [], "gate_mass": [], "razor": []}),
            "traffic_skew": seed.get(
                "traffic_skew", {"cold_fraction": [], "traffic_share": []}
            ),
            "quality_curve": {
                "metric": "suite_score_ratio",
                "threshold": config.threshold,
                "max_kld": config.max_kld,
                "p_max": config.p_max,
                "chosen_p": None,
                "chosen_source": None,
                "predicted_q": None,
                "status": "partial",
                "points": [],
                "fit": {"method": "isotonic-decreasing-pava", "isotonic_applied": False, "knots": []},
            },
            "gate": {"pass": None, "checks": {}, "note": "incomplete: fewer than 3 screens + 1 full run"},
            "provenance": {
                "created": now,
                "updated": now,
                "vj_eval_version": VJ_EVAL_VERSION,
                "git": _git_sha(),
                "launcher": config.launcher,
                "screen_items": config.screen_items,
                "runs": [],
            },
        }
        return doc

    def _load(self):
        config = self.config
        path = config.output
        if os.path.exists(path) and not config.force:
            try:
                doc = load_score(path)
            except (OSError, json.JSONDecodeError) as exc:
                raise CurveError("cannot read %s: %s (use --force to start over)" % (path, exc)) from None
            problems = score_problems(doc)
            if problems:
                raise CurveError("%s: %s (use --force to start over)" % (path, "; ".join(problems[:3])))
            if str(doc["model"]["id"]) != str(config.model_id):
                raise CurveError(
                    "%s holds model %r, not %r (use another --out or --force)"
                    % (path, doc["model"]["id"], config.model_id)
                )
            curve = doc["quality_curve"]
            if abs(float(curve["p_max"]) - config.p_max) > 1e-9:
                raise CurveError(
                    "%s was measured with p_max=%s, not %s (use --force)"
                    % (path, format_p(curve["p_max"]), format_p(config.p_max))
                )
            if abs(float(curve["threshold"]) - config.threshold) > 1e-9:
                raise CurveError(
                    "%s was measured with threshold=%s, not %s (use --force)"
                    % (path, curve["threshold"], config.threshold)
                )
            return doc
        doc = self._skeleton()
        write_score(path, doc)
        return doc

    def _record(self, doc, point):
        curve = doc["quality_curve"]
        curve["points"] = [
            existing
            for existing in curve["points"]
            if not (
                abs(float(existing["p"]) - float(point["p"])) < 1e-9
                and existing["mode"] == point["mode"]
            )
        ]
        curve["points"].append(point)
        doc["provenance"]["runs"].append(
            {
                "p": point["p"],
                "mode": point["mode"],
                "generated_at": point["generated_at"],
                "seconds": point["seconds"],
            }
        )

    def _refresh(self, doc):
        config = self.config
        curve = doc["quality_curve"]
        points = sorted(curve["points"], key=lambda item: (float(item["p"]), item["mode"]))
        curve["points"] = points

        baseline = next(
            (item for item in points if item["mode"] == "screen" and abs(float(item["p"])) < 1e-9),
            None,
        )
        base_score = float(baseline["score"]) if baseline is not None else 0.0
        for point in points:
            if point is baseline:
                point["q"] = 1.0
            elif base_score > 0.0:
                point["q"] = round(float(point["score"]) / base_score, 6)
            else:
                point["q"] = 0.0

        knots, applied = monotone_curve(points)
        curve["fit"] = {
            "method": "isotonic-decreasing-pava",
            "isotonic_applied": applied,
            "knots": knots,
        }
        for point in points:
            point["q_fit"] = round(interpolate_q(knots, point["p"]), 6) if knots else None

        plan = self._plan(points)
        ready = self._screens_done(points, plan)
        if ready:
            solved = solve_threshold(knots, config.threshold, config.p_max)
            curve["chosen_p"] = solved["p"]
            curve["chosen_source"] = solved["source"]
            curve["predicted_q"] = round(float(solved["q"]), 6)
        else:
            curve["chosen_p"] = None
            curve["chosen_source"] = None
            curve["predicted_q"] = None
        curve["status"] = "complete" if self._is_complete(doc) else "partial"
        doc["gate"] = self._gate(doc)
        doc["provenance"]["updated"] = utc_now()

    # ------------------------------------------------------------------ scheduling
    def _plan(self, points):
        measured = {
            float(point["p"]): float(point["q"])
            for point in points
            if point["mode"] == "screen"
        }
        return plan_screens(self.config.p_max, self.config.threshold, measured)

    def _screens_done(self, points, plan):
        present = {round_p(point["p"]) for point in points if point["mode"] == "screen"}
        return len(plan) == SCREEN_COUNT and all(round_p(p) in present for p in plan)

    def _is_complete(self, doc):
        points = doc["quality_curve"]["points"]
        plan = self._plan(points)
        if not self._screens_done(points, plan):
            return False
        chosen = doc["quality_curve"]["chosen_p"]
        if chosen is None:
            return False
        return any(
            point["mode"] == "full" and abs(float(point["p"]) - float(chosen)) < 1e-9 for point in points
        )

    def _next_target(self, doc):
        points = doc["quality_curve"]["points"]
        plan = self._plan(points)
        present = {round_p(point["p"]) for point in points if point["mode"] == "screen"}
        for p in plan:
            if round_p(p) not in present:
                return round_p(p), "screen"
        solved = solve_threshold(monotone_curve(points)[0], self.config.threshold, self.config.p_max)
        return solved["p"], "full"

    # ------------------------------------------------------------------ measurement
    def _measure(self, p, mode):
        config = self.config
        port = _free_port()
        base_url = "http://127.0.0.1:%d" % port
        command = expand_launcher(config.launcher, p, port)
        env = dict(os.environ)
        env.update(
            {
                "VJ_AUTOCUT_P": format_p(p),
                "VJ_EVAL_PORT": str(port),
                "VJ_EVAL_BASE_URL": base_url,
                "VJ_EVAL_MODE": mode,
                "VJ_EVAL_SCREEN_ITEMS": str(config.screen_items),
            }
        )
        started = time.monotonic()
        with LaunchedServer(command, env, stop_timeout=config.stop_timeout) as server:
            try:
                wait_for_health(base_url, server.process, config.start_timeout)
            except CurveError as exc:
                tail = server.output_tail()
                raise CurveError("%s\nlauncher output:\n%s" % (exc, tail or "<none>")) from None
            items = select_items(screen=config.screen_items if mode == "screen" else None)
            client = Client(
                base_url,
                model=config.model_id,
                api_key=config.api_key,
                timeout=config.request_timeout,
            )
            report = run_suite(
                client, items, max_tokens=config.max_tokens, concurrency=config.concurrency
            )
            overall = report["overall"]
            if overall["total"] and overall["errors"] >= overall["total"]:
                raise CurveError(
                    "every item failed at p=%s (%s); refusing to record a zero point"
                    % (format_p(p), report["results"][0].get("error", "no detail"))
                )
            point = {
                "p": round_p(p),
                "mode": mode,
                "score": round(float(overall["score"]), 6),
                "passed": overall["passed"],
                "n": overall["total"],
                "ci95": [round(float(value), 6) for value in overall["ci95"]],
                "items_errors": overall["errors"],
                "kld": None,
                "kld_p99": None,
                "kld_ci95": None,
                "kld_positions": 0,
                "tasks": {
                    task: {"score": stats["score"], "passed": stats["passed"], "total": stats["total"]}
                    for task, stats in report["tasks"].items()
                },
                "decoding": report["decoding"],
                "generated_at": utc_now(),
                "seconds": round(time.monotonic() - started, 2),
            }
            kld = self._measure_kld(p, port, env)
            if kld is not None:
                point.update(kld)
            return point

    def _kld_path(self, p):
        stem = self.config.output
        if stem.endswith(".vjscore"):
            stem = stem[: -len(".vjscore")]
        return "%s.p%s.kld.jsonl" % (stem, format_p(p))

    def _measure_kld(self, p, port, env):
        config = self.config
        if not config.kld_ref:
            return None
        out = self._kld_path(p)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        command = (
            config.kld_cmd.replace("{p}", format_p(p))
            .replace("{port}", str(int(port)))
            .replace("{out}", out)
        )
        try:
            done = subprocess.run(
                command,
                shell=True,
                env=env,
                capture_output=True,
                text=True,
                timeout=config.request_timeout,
            )
        except subprocess.SubprocessError as exc:
            raise CurveError("KLD dump command failed at p=%s: %s" % (format_p(p), exc)) from None
        if done.returncode != 0:
            raise CurveError(
                "KLD dump command failed at p=%s (exit %d): %s"
                % (format_p(p), done.returncode, (done.stderr or done.stdout or "").strip()[:400])
            )
        if not os.path.exists(out):
            raise CurveError("KLD dump command did not write %s" % out)
        report = run_kld(config.kld_ref, out, iterations=config.kld_bootstrap, threshold=config.max_kld)
        return {
            "kld": round(float(report["mean_kld"]), 6),
            "kld_p99": round(float(report["p99_kld"]), 6),
            "kld_ci95": [round(float(value), 6) for value in report["ci95_mean"]],
            "kld_positions": report["n_positions"],
        }

    # ------------------------------------------------------------------ gate
    def _gate(self, doc):
        config = self.config
        points = doc["quality_curve"]["points"]
        full = next((point for point in points if point["mode"] == "full"), None)
        if full is None:
            return {
                "pass": None,
                "checks": {},
                "note": "incomplete: no full run yet",
                "threshold": config.threshold,
                "max_kld": config.max_kld,
            }
        checks = {"q": float(full["q"]) >= config.threshold - 1e-12}
        kld = full.get("kld")
        if kld is not None:
            checks["kld"] = float(kld) <= config.max_kld + 1e-12
        gate = {
            "pass": all(checks.values()),
            "checks": checks,
            "threshold": config.threshold,
            "max_kld": config.max_kld,
            "q": full["q"],
            "score": full["score"],
            "q_predicted": full.get("q_fit"),
            "prediction_error": (
                None
                if full.get("q_fit") is None
                else round(float(full["q"]) - float(full["q_fit"]), 6)
            ),
            "kld": kld,
            "task_drops": {},
            "task_drops_note": "vs the screen at p=0; informational (<=30 items per task there)",
        }
        baseline = next(
            (point for point in points if point["mode"] == "screen" and abs(float(point["p"])) < 1e-9),
            None,
        )
        if baseline is not None and baseline.get("tasks") and full.get("tasks"):
            gate["task_drops"] = {
                task: round(float(stats["score"]) - float(baseline["tasks"][task]["score"]), 4)
                for task, stats in full["tasks"].items()
                if task in baseline["tasks"]
            }
        return gate


# --------------------------------------------------------------------------- validation
def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_time(value):
    if not isinstance(value, str) or not value:
        return False
    try:
        datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def score_problems(doc):
    """Every reason ``doc`` is not a valid ``vegajet.vjscore.v1`` file."""
    problems = []
    if not isinstance(doc, dict):
        return ["document is not a JSON object"]
    if doc.get("schema") != VJSCORE_SCHEMA:
        problems.append("schema must be %r, got %r" % (VJSCORE_SCHEMA, doc.get("schema")))
    model = doc.get("model")
    if not isinstance(model, dict) or not str(model.get("id") or "").strip():
        problems.append("model.id must be a non-empty string")
    curve = doc.get("quality_curve")
    if not isinstance(curve, dict):
        return problems + ["quality_curve must be an object"]
    for key in ("threshold", "max_kld", "p_max"):
        if not _is_number(curve.get(key)):
            problems.append("quality_curve.%s must be a number" % key)
    threshold = curve.get("threshold")
    if _is_number(threshold) and not 0.0 < float(threshold) <= 1.0:
        problems.append("quality_curve.threshold must be in (0, 1]")
    p_max = curve.get("p_max")
    if _is_number(p_max) and float(p_max) <= 0.0:
        problems.append("quality_curve.p_max must be > 0")

    points = curve.get("points")
    if not isinstance(points, list):
        problems.append("quality_curve.points must be an array")
        points = []
    elif not points and curve.get("status") != "partial":
        # A resumable file may be empty (the process died before the first
        # point); a finished curve may not.
        problems.append("quality_curve.points may be empty only while the curve is partial")
    seen = set()
    previous_p = None
    previous_q_fit = None
    for index, point in enumerate(points):
        label = "quality_curve.points[%d]" % index
        if not isinstance(point, dict):
            problems.append("%s must be an object" % label)
            continue
        p = point.get("p")
        if not _is_number(p) or not 0.0 <= float(p) <= 100.0:
            problems.append("%s.p must be a percentage in [0, 100]" % label)
            continue
        if point.get("mode") not in POINT_MODES:
            problems.append("%s.mode must be one of %s" % (label, ", ".join(POINT_MODES)))
        key = (round_p(p), point.get("mode"))
        if key in seen:
            problems.append("%s duplicates p=%s mode=%s" % (label, format_p(p), point.get("mode")))
        seen.add(key)
        if previous_p is not None and float(p) < previous_p - 1e-9:
            problems.append("%s is out of order (p=%s after p=%s)" % (label, format_p(p), format_p(previous_p)))
        previous_p = float(p)
        score = point.get("score")
        if not _is_number(score) or not 0.0 <= float(score) <= 1.0:
            problems.append("%s.score must be in [0, 1]" % label)
        q = point.get("q")
        if not _is_number(q) or float(q) < 0.0:
            problems.append("%s.q must be a non-negative number" % label)
        n = point.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            problems.append("%s.n must be a positive integer" % label)
        ci = point.get("ci95")
        if (
            not isinstance(ci, list)
            or len(ci) != 2
            or not all(_is_number(value) for value in ci)
            or not float(ci[0]) <= float(ci[1])
        ):
            problems.append("%s.ci95 must be [low, high]" % label)
        if not _parse_time(point.get("generated_at")):
            problems.append("%s.generated_at must be an ISO-8601 timestamp" % label)
        kld = point.get("kld")
        if kld is not None and (not _is_number(kld) or float(kld) < 0.0):
            problems.append("%s.kld must be null or a non-negative number" % label)
        q_fit = point.get("q_fit")
        if q_fit is not None:
            if not _is_number(q_fit):
                problems.append("%s.q_fit must be a number" % label)
            elif previous_q_fit is not None and float(q_fit) > previous_q_fit + 1e-9:
                problems.append("%s.q_fit breaks monotonicity (q_fit rises with p)" % label)
            else:
                previous_q_fit = float(q_fit)

    fit = curve.get("fit")
    if isinstance(fit, dict):
        knots = fit.get("knots")
        if not isinstance(knots, list):
            problems.append("quality_curve.fit.knots must be an array")
        else:
            last_p = -1.0
            last_q = None
            for index, knot in enumerate(knots):
                if (
                    not isinstance(knot, list)
                    or len(knot) != 2
                    or not all(_is_number(value) for value in knot)
                ):
                    problems.append("quality_curve.fit.knots[%d] must be [p, q]" % index)
                    continue
                if float(knot[0]) < last_p - 1e-9:
                    problems.append("quality_curve.fit.knots[%d] is out of order" % index)
                if last_q is not None and float(knot[1]) > last_q + 1e-9:
                    problems.append("quality_curve.fit.knots is not non-increasing in q")
                last_p, last_q = float(knot[0]), float(knot[1])
    else:
        problems.append("quality_curve.fit must be an object")

    chosen = curve.get("chosen_p")
    if chosen is not None:
        if not _is_number(chosen) or not 0.0 <= float(chosen) <= float(p_max or 0.0):
            problems.append("quality_curve.chosen_p must be null or in [0, p_max]")

    status = curve.get("status")
    if status not in ("partial", "complete"):
        problems.append("quality_curve.status must be partial or complete")
    if status == "complete":
        screens = [point for point in points if isinstance(point, dict) and point.get("mode") == "screen"]
        fulls = [point for point in points if isinstance(point, dict) and point.get("mode") == "full"]
        if len(screens) != SCREEN_COUNT:
            problems.append("a complete curve needs exactly %d screen points, found %d" % (SCREEN_COUNT, len(screens)))
        if len(fulls) != 1:
            problems.append("a complete curve needs exactly 1 full point, found %d" % len(fulls))
        if chosen is None:
            problems.append("a complete curve needs chosen_p")

    gate = doc.get("gate")
    if not isinstance(gate, dict):
        problems.append("gate must be an object")
    elif status == "complete" and not isinstance(gate.get("pass"), bool):
        problems.append("gate.pass must be true or false once the curve is complete")

    provenance = doc.get("provenance")
    if not isinstance(provenance, dict):
        problems.append("provenance must be an object")
    else:
        if not _parse_time(provenance.get("created")):
            problems.append("provenance.created must be an ISO-8601 timestamp")
        if not _parse_time(provenance.get("updated")):
            problems.append("provenance.updated must be an ISO-8601 timestamp")
        if not str(provenance.get("vj_eval_version") or "").strip():
            problems.append("provenance.vj_eval_version must name the harness version")
    return problems


def validate_score(doc):
    """Return ``doc`` or raise ``ValueError`` listing every schema problem."""
    problems = score_problems(doc)
    if problems:
        raise ValueError("; ".join(problems))
    return doc
