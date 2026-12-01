#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Load-once campaign harness for VegaJet.

Amortizes the ~47.6 GB model load across N test cases by starting `vegajet serve`
once (or connecting to an already-running server via `--server-url`), waiting for
`GET /health`, executing every case in a JSON manifest over HTTP
(`/v1/chat/completions` or `/v1/completions`), checking per-case latency,
throughput, and parity assertions, and emitting a consolidated
`campaign_results.json`.

Use `--mock-server` or `--self-test` to run the full HTTP pipeline end-to-end
against an in-process mock server with zero GPU usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA = "vegajet.load_once_campaign.v1"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def default_mock_responder(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic CPU-only responder for mock/self-test verification."""
    if "messages" in payload and isinstance(payload["messages"], list) and payload["messages"]:
        prompt = str(payload["messages"][-1].get("content", ""))
    else:
        prompt = str(payload.get("prompt", ""))
    max_tokens = int(payload.get("max_tokens", 16) or 16)
    seed = payload.get("seed")
    tag = f"seed={seed}" if seed is not None else "seed=none"
    digest = hashlib.sha256(f"{prompt}|{tag}".encode("utf-8")).hexdigest()[:8]
    words = [f"mock_ok", f"digest_{digest}", f"prompt_{len(prompt)}"]
    # Pad or trim deterministically to respect max_tokens.
    while len(words) < max(1, min(max_tokens, 8)):
        words.append(f"tok_{len(words)}")
    words = words[: max(1, max_tokens)]
    text = " ".join(words)
    return {
        "text": text,
        "tokens": words,
        "prompt_tokens": max(1, len(prompt.split())),
        "completion_tokens": len(words),
        "finish_reason": "stop",
    }


class LocalMockServer:
    """In-process OpenAI-compatible HTTP mock server (zero GPU usage)."""

    def __init__(
        self,
        responder: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        model: str = "vegajet-mock",
        simulated_load_s: float = 0.0,
        per_request_delay_s: float = 0.0,
    ) -> None:
        self.responder = responder or default_mock_responder
        self.model = model
        self.simulated_load_s = max(0.0, float(simulated_load_s))
        self.per_request_delay_s = max(0.0, float(per_request_delay_s))
        self.requests: List[Tuple[str, Dict[str, Any]]] = []
        self._ready_at = 0.0
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.url: str = ""

    def start(self) -> str:
        owner = self
        self._ready_at = time.monotonic() + self.simulated_load_s

        class Handler(BaseHTTPRequestHandler):
            server_version = "vegajet-load-once-mock/1.0"
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
                return

            def _send_json(self, status: int, body: Dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    if time.monotonic() < owner._ready_at:
                        self._send_json(503, {"status": "loading", "model": owner.model})
                    else:
                        self._send_json(200, {"status": "ok", "model": owner.model, "mode": "mock"})
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": owner.model, "object": "model", "owned_by": "vegajet"}]},
                    )
                else:
                    self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._send_json(400, {"error": {"message": "invalid JSON body"}})
                    return
                if not isinstance(payload, dict):
                    self._send_json(400, {"error": {"message": "JSON body must be an object"}})
                    return
                if owner.per_request_delay_s > 0.0:
                    time.sleep(owner.per_request_delay_s)
                owner.requests.append((self.path, payload))
                reply = owner.responder(payload)
                if "status" in reply and int(reply["status"]) != 200:
                    self._send_json(int(reply["status"]), {"error": {"message": str(reply.get("error", "mock error"))}})
                    return
                text = str(reply.get("text", ""))
                tokens = reply.get("tokens")
                prompt_tokens = int(reply.get("prompt_tokens", 1))
                completion_tokens = int(reply.get("completion_tokens", max(1, len(text.split()))))
                finish = str(reply.get("finish_reason", "stop"))
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                if self.path == "/v1/chat/completions":
                    body: Dict[str, Any] = {
                        "id": f"chatcmpl-mock-{len(owner.requests)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": owner.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish,
                            }
                        ],
                        "usage": usage,
                    }
                    if tokens is not None:
                        body["tokens"] = tokens
                    self._send_json(200, body)
                elif self.path == "/v1/completions":
                    body = {
                        "id": f"cmpl-mock-{len(owner.requests)}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": owner.model,
                        "choices": [
                            {
                                "index": 0,
                                "text": text,
                                "finish_reason": finish,
                            }
                        ],
                        "usage": usage,
                    }
                    if tokens is not None:
                        body["tokens"] = tokens
                    self._send_json(200, body)
                else:
                    self._send_json(404, {"error": {"message": f"unsupported route: {self.path}"}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "LocalMockServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def load_manifest(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    meta: Dict[str, Any] = {}
    if isinstance(raw, list):
        cases = raw
    elif isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        cases = raw["cases"]
        meta = {k: v for k, v in raw.items() if k != "cases"}
    else:
        raise ValueError("manifest must be a JSON array of cases or an object with a 'cases' array")
    if not cases:
        raise ValueError("manifest contains zero test cases")
    normalized: List[Dict[str, Any]] = []
    for idx, entry in enumerate(cases):
        if not isinstance(entry, dict):
            raise ValueError(f"case[{idx}] must be a JSON object")
        case = dict(entry)
        case.setdefault("id", f"case_{idx:03d}")
        if "prompt" not in case and "messages" not in case:
            raise ValueError(f"case {case['id']!r} requires 'prompt' or 'messages'")
        normalized.append(case)
    return normalized, meta


def builtin_self_test_cases() -> List[Dict[str, Any]]:
    return [
        {
            "id": "chat_basic",
            "endpoint": "/v1/chat/completions",
            "prompt": "Explain tensor parallelism in one sentence.",
            "max_tokens": 8,
            "temperature": 0.0,
            "seed": 42,
            "ctx": 4096,
            "expected_substr": "mock_ok",
            "expected_tokens": 8,
        },
        {
            "id": "completions_basic",
            "endpoint": "/v1/completions",
            "prompt": "def add(a, b):",
            "max_tokens": 6,
            "temperature": 0.0,
            "seed": 7,
            "ctx": 8192,
            "expected_substr": ["mock_ok", "prompt_14"],
            "expected_tokens": 6,
        },
        {
            "id": "chat_latency_budget",
            "endpoint": "/v1/chat/completions",
            "prompt": "Verify load-once amortization.",
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": 99,
            "ctx": 4096,
            "expected_substr": "mock_ok",
            "max_latency_ms": 5000.0,
        },
    ]


def wait_for_health(
    server_url: str,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.05,
    proc: Optional[subprocess.Popen] = None,
    api_key: Optional[str] = None,
) -> float:
    """Poll GET /health until 200 OK; returns elapsed load time in seconds."""
    health_url = server_url.rstrip("/") + "/health"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    deadline = t0 + max(0.1, timeout_s)
    last_err = "no response"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vegajet serve exited early with code {proc.returncode} before /health became ready")
        req = urllib.request.Request(health_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(5.0, max(0.2, deadline - time.monotonic()))) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
                last_err = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError) as exc:
            last_err = str(exc)
        time.sleep(poll_interval_s)
    raise TimeoutError(f"timed out after {timeout_s:.1f}s waiting for {health_url} ({last_err})")


def _build_request_body(case: Dict[str, Any], endpoint: str, model_id: str) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model_id,
        "max_tokens": int(case.get("max_tokens", 64)),
        "temperature": float(case.get("temperature", 0.0)),
        "stream": False,
    }
    if case.get("seed") is not None:
        body["seed"] = int(case["seed"])
    if endpoint == "/v1/completions":
        body["prompt"] = str(case.get("prompt", ""))
    else:
        if isinstance(case.get("messages"), list):
            body["messages"] = case["messages"]
        else:
            body["messages"] = [{"role": "user", "content": str(case.get("prompt", ""))}]
    return body


def _extract_response(endpoint: str, payload: Dict[str, Any]) -> Tuple[str, int, int, Optional[List[Any]]]:
    choices = payload.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        c0 = choices[0]
        if endpoint == "/v1/completions":
            text = str(c0.get("text", ""))
        else:
            msg = c0.get("message") or {}
            text = str(msg.get("content", c0.get("text", "")))
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    if completion_tokens == 0 and text:
        completion_tokens = len(text.split())
    tokens = payload.get("tokens") if isinstance(payload.get("tokens"), list) else None
    return text, prompt_tokens, completion_tokens, tokens


def _evaluate_assertions(
    case: Dict[str, Any],
    text: str,
    completion_tokens: int,
    tokens: Optional[List[Any]],
    latency_ms: float,
    tok_s: float,
) -> Tuple[bool, Dict[str, Any]]:
    checks: Dict[str, Any] = {}
    all_ok = True

    if "expected_substr" in case and case["expected_substr"] is not None:
        needles = case["expected_substr"]
        if isinstance(needles, str):
            needles = [needles]
        missing = [s for s in needles if str(s) not in text]
        ok = len(missing) == 0
        checks["expected_substr"] = {"ok": ok, "expected": needles, "missing": missing}
        all_ok = all_ok and ok

    if "expected_tokens" in case and case["expected_tokens"] is not None:
        exp = case["expected_tokens"]
        if isinstance(exp, int):
            ok = completion_tokens == exp
            checks["expected_tokens"] = {"ok": ok, "expected": exp, "actual": completion_tokens}
            all_ok = all_ok and ok
        elif isinstance(exp, list):
            actual_seq = tokens if tokens is not None else text.split()
            first_diff = -1
            for i in range(max(len(exp), len(actual_seq))):
                if i >= len(exp) or i >= len(actual_seq) or actual_seq[i] != exp[i]:
                    first_diff = i
                    break
            ok = first_diff == -1
            checks["expected_tokens"] = {
                "ok": ok,
                "expected_len": len(exp),
                "actual_len": len(actual_seq),
                "first_diff": first_diff,
            }
            all_ok = all_ok and ok

    if "max_latency_ms" in case and case["max_latency_ms"] is not None:
        limit = float(case["max_latency_ms"])
        ok = latency_ms <= limit
        checks["max_latency_ms"] = {"ok": ok, "limit": limit, "actual": round(latency_ms, 3)}
        all_ok = all_ok and ok

    if "min_tok_s" in case and case["min_tok_s"] is not None:
        floor = float(case["min_tok_s"])
        ok = tok_s >= floor
        checks["min_tok_s"] = {"ok": ok, "min": floor, "actual": round(tok_s, 3)}
        all_ok = all_ok and ok

    return all_ok, checks


def run_case(
    server_url: str,
    case: Dict[str, Any],
    default_endpoint: str = "/v1/chat/completions",
    model_id: str = "default",
    request_timeout_s: float = 120.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    endpoint = str(case.get("endpoint") or default_endpoint)
    if not endpoint.startswith("/"):
        endpoint = "/" + endpoint
    url = server_url.rstrip("/") + endpoint
    body = _build_request_body(case, endpoint, model_id)
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.monotonic()
    http_status = 0
    error: Optional[str] = None
    text = ""
    prompt_tokens = 0
    completion_tokens = 0
    tokens: Optional[List[Any]] = None

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=request_timeout_s) as resp:
            http_status = int(resp.status)
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            text, prompt_tokens, completion_tokens, tokens = _extract_response(endpoint, parsed)
    except urllib.error.HTTPError as exc:
        http_status = int(exc.code)
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except OSError:
            err_body = ""
        error = f"HTTP {exc.code}: {err_body[:240]}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        error = str(exc)

    elapsed_s = max(time.monotonic() - t0, 1e-9)
    latency_ms = elapsed_s * 1000.0
    tok_s = completion_tokens / elapsed_s if error is None and completion_tokens > 0 else 0.0

    if error is None and http_status == 200:
        assertions_ok, assertions = _evaluate_assertions(case, text, completion_tokens, tokens, latency_ms, tok_s)
        case_ok = assertions_ok
    else:
        assertions = {}
        case_ok = False

    return {
        "id": str(case["id"]),
        "endpoint": endpoint,
        "ctx": case.get("ctx"),
        "max_tokens": int(case.get("max_tokens", 64)),
        "temperature": float(case.get("temperature", 0.0)),
        "seed": case.get("seed"),
        "ok": case_ok,
        "http_status": http_status,
        "error": error,
        "latency_ms": round(latency_ms, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_s": round(tok_s, 3),
        "output_text": text,
        "assertions": assertions,
    }


def _terminate_process(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
    except OSError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except OSError:
            pass


def run_campaign(
    cases: List[Dict[str, Any]],
    *,
    backend: str = "serve",
    server_url: Optional[str] = None,
    vegajet_bin: str = "build/vegajet",
    model_path: Optional[str] = None,
    tp: Optional[int] = None,
    ctx: Optional[int] = None,
    cards: Optional[str] = None,
    hw_profile: Optional[str] = None,
    hsaco_dir: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 0,
    default_endpoint: str = "/v1/chat/completions",
    health_timeout_s: float = 300.0,
    request_timeout_s: float = 120.0,
    api_key: Optional[str] = None,
    extra_serve_args: Optional[List[str]] = None,
    mock_responder: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    mock_load_s: float = 0.0,
) -> Dict[str, Any]:
    """Execute a load-once campaign and return the structured results dict."""
    campaign_t0 = time.monotonic()
    proc: Optional[subprocess.Popen] = None
    mock_srv: Optional[LocalMockServer] = None
    effective_backend = backend
    model_basename = Path(model_path).name if model_path else ("vegajet-mock" if backend == "mock" else "external")
    model_load_s = 0.0
    loads_performed = 0

    try:
        if backend == "mock":
            mock_srv = LocalMockServer(responder=mock_responder, model=model_basename, simulated_load_s=mock_load_s)
            url = mock_srv.start()
            model_load_s = wait_for_health(url, timeout_s=health_timeout_s)
            loads_performed = 1
        elif server_url:
            effective_backend = "external"
            url = server_url.rstrip("/")
            wait_for_health(url, timeout_s=health_timeout_s, api_key=api_key)
            model_load_s = 0.0
            loads_performed = 0
        else:
            if not model_path:
                raise ValueError("serve mode requires --model or --server-url (or use --mock-server / --self-test)")
            chosen_port = port if port > 0 else _pick_free_port(host)
            url = f"http://{host}:{chosen_port}"
            resolved_ctx = ctx
            if resolved_ctx is None:
                case_ctxs = [int(c["ctx"]) for c in cases if c.get("ctx") is not None]
                if case_ctxs:
                    resolved_ctx = max(case_ctxs)
            cmd = [vegajet_bin, "serve", model_path, "--host", host, "--port", str(chosen_port)]
            if tp is not None:
                cmd += ["--tp", str(tp)]
            if resolved_ctx is not None:
                cmd += ["--ctx", str(resolved_ctx)]
            if cards:
                cmd += ["--gpu", cards]
            if hsaco_dir:
                cmd += ["--hsaco-dir", hsaco_dir]
            if extra_serve_args:
                cmd += list(extra_serve_args)
            env = dict(os.environ)
            if hw_profile:
                env["VEGAJET_HW_PROFILE"] = hw_profile
            if cards:
                env["VJ_GPU_DEVICES"] = cards
            if api_key:
                env["VEGAJET_API_KEY"] = api_key
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
            model_load_s = wait_for_health(url, timeout_s=health_timeout_s, proc=proc, api_key=api_key)
            loads_performed = 1

        results: List[Dict[str, Any]] = []
        for case in cases:
            results.append(
                run_case(
                    url,
                    case,
                    default_endpoint=default_endpoint,
                    model_id=model_basename,
                    request_timeout_s=request_timeout_s,
                    api_key=api_key,
                )
            )
    finally:
        if proc is not None:
            _terminate_process(proc)
        if mock_srv is not None:
            mock_srv.stop()

    total_wall_s = max(time.monotonic() - campaign_t0, 1e-9)
    total_infer_s = sum(r["latency_ms"] for r in results) / 1000.0
    total_tokens = sum(r["completion_tokens"] for r in results)
    passed = sum(1 for r in results if r["ok"])
    failed = len(results) - passed
    n = len(results)
    loads_saved = max(0, n - 1) if loads_performed > 0 else 0
    est_cold_s = model_load_s * n + total_infer_s
    est_saved_s = model_load_s * loads_saved
    active_s = model_load_s + total_infer_s
    speedup = est_cold_s / active_s if active_s > 0 else 1.0

    return {
        "schema": SCHEMA,
        "created_utc": utc_now(),
        "backend": effective_backend,
        "server_url": url,
        "model_basename": model_basename,
        "summary": {
            "total_cases": n,
            "passed_cases": passed,
            "failed_cases": failed,
            "ok": failed == 0,
            "model_load_s": round(model_load_s, 4),
            "total_infer_s": round(total_infer_s, 4),
            "total_wall_s": round(total_wall_s, 4),
            "total_completion_tokens": total_tokens,
            "avg_tok_s": round(total_tokens / total_infer_s, 3) if total_infer_s > 0 else 0.0,
            "amortization": {
                "loads_performed": loads_performed,
                "loads_saved": loads_saved,
                "amortized_load_s_per_case": round(model_load_s / n, 4) if n > 0 else 0.0,
                "estimated_cold_total_s": round(est_cold_s, 4),
                "estimated_time_saved_s": round(est_saved_s, 4),
                "speedup_vs_cold": round(speedup, 3),
            },
        },
        "cases": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Load-once campaign runner: amortizes model load across N HTTP test cases."
    )
    ap.add_argument("--manifest", help="Path to JSON test-suite manifest")
    ap.add_argument("--out", default="campaign_results.json", help="Consolidated JSON output path")
    ap.add_argument("--server-url", help="Connect to an already-running vegajet serve instance")
    ap.add_argument("--model", help="Model path to serve when launching vegajet serve")
    ap.add_argument("--vegajet", default=os.environ.get("VJ_VEGAJET", "build/vegajet"), help="vegajet binary path")
    ap.add_argument("--tp", type=int, help="Tensor-parallel size passed to vegajet serve")
    ap.add_argument("--ctx", type=int, help="Context size passed to vegajet serve")
    ap.add_argument("--cards", help="GPU selection spec passed to --gpu / VJ_GPU_DEVICES")
    ap.add_argument("--hw-profile", help="Pinned hardware profile path (exported as VEGAJET_HW_PROFILE)")
    ap.add_argument("--hsaco-dir", help="HSACO directory passed to vegajet serve")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for launched vegajet serve")
    ap.add_argument("--port", type=int, default=0, help="Bind port for launched vegajet serve (0 = auto)")
    ap.add_argument(
        "--endpoint",
        default="/v1/chat/completions",
        choices=("/v1/chat/completions", "/v1/completions"),
        help="Default HTTP endpoint per case",
    )
    ap.add_argument("--health-timeout", type=float, default=300.0, help="Seconds to wait for /health")
    ap.add_argument("--request-timeout", type=float, default=120.0, help="Per-case HTTP timeout in seconds")
    ap.add_argument("--api-key", default=os.environ.get("VEGAJET_API_KEY"), help="Optional API key")
    ap.add_argument("--mock-server", action="store_true", help="Run against local in-process mock HTTP server")
    ap.add_argument("--self-test", action="store_true", help="Run built-in end-to-end self-test against mock server")
    ap.add_argument("--mock-load-s", type=float, default=0.0, help="Simulated load delay in mock mode")
    ap.add_argument("--json", action="store_true", help="Also print consolidated JSON to stdout")
    args = ap.parse_args(argv)

    use_mock = args.mock_server or args.self_test
    if args.manifest:
        cases, _ = load_manifest(Path(args.manifest))
    elif args.self_test:
        cases = builtin_self_test_cases()
    else:
        print("load_once_harness: --manifest is required (or pass --self-test)", file=sys.stderr)
        return 2

    try:
        report = run_campaign(
            cases,
            backend="mock" if use_mock else "serve",
            server_url=None if use_mock else args.server_url,
            vegajet_bin=args.vegajet,
            model_path=args.model,
            tp=args.tp,
            ctx=args.ctx,
            cards=args.cards,
            hw_profile=args.hw_profile,
            hsaco_dir=args.hsaco_dir,
            host=args.host,
            port=args.port,
            default_endpoint=args.endpoint,
            health_timeout_s=args.health_timeout,
            request_timeout_s=args.request_timeout,
            api_key=args.api_key,
            mock_load_s=args.mock_load_s,
        )
    except (ValueError, TimeoutError, RuntimeError, OSError) as exc:
        print(f"load_once_harness: error: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    s = report["summary"]
    am = s["amortization"]
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"load_once_harness: {'PASS' if s['ok'] else 'FAIL'} "
            f"({s['passed_cases']}/{s['total_cases']} passed, backend={report['backend']}, "
            f"load={s['model_load_s']:.3f}s, infer={s['total_infer_s']:.3f}s, "
            f"loads_saved={am['loads_saved']}, out={out_path})"
        )
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
