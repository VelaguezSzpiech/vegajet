# SPDX-License-Identifier: AGPL-3.0-only
"""Embedded before Engine construction in both private Q07 packages."""

import hashlib
import re
import threading


class Q07Admission:
    """One fresh, raw, disjoint English training or validation turn per lease."""

    def __init__(self, names, args, home, stops, env):
        if not (len(names) == 6 and args.stock and args.ctx == 262144
                and not (args.prefix_ram or args.no_drafts or args.more)
                and args.mod == home and args.engine == home + "/hy41_flash"
                and stops == [120025, 120000] and env.get("GPUQ_CARDS") == "0,1,2"
                and re.fullmatch("[a-f0-9]{32}",env.get("GPUQ_JOB_ID",""))
                and env.get("HY41_TRACE_COMMITTED") == "1"
                and env.get("HY41_RESET_FAR_PADDING") == "1"
                and env.get("HY41_PULSE_SOCKET")
                and not any(k.startswith(("HY41_Q07_", "HY41_OVERLAY_", "LD_PRELOAD")) for k in env)):
            raise ValueError("invalid private Q07 launch")
        self.names = dict(names)
        self.lock = threading.Lock()
        self.spent = False

    def identify(self, ids):
        if type(ids) is list and 0 < len(ids) <= 320 and all(type(t) is int and 0 <= t < 120832 for t in ids):
            tail = " 192 " + " ".join(map(str, ids)) + "\n"
            for name, digest in self.names.items():
                if hashlib.sha256((name + tail).encode("ascii")).hexdigest() == digest:
                    return name
        raise ValueError("unapproved Q07 prompt")

    def validate(self, path, body):
        if not (path == "/v1/completions" and type(body) is dict
                and set(body) == {"prompt", "max_tokens", "drafts", "return_token_ids", "prefix_cache"}
                and type(body["max_tokens"]) is int and body["max_tokens"] == 192
                and body["drafts"] is False and body["return_token_ids"] is True
                and body["prefix_cache"] == "off"):
            raise ValueError("private Q07 raw only")
        return self.identify(body["prompt"])

    def claim(self, ids, new, drafts, policy):
        if not (type(new) is int and new == 192 and drafts is False and policy == " off"):
            raise ValueError("private Q07 policy drift")
        name = self.identify(ids)
        with self.lock:
            if self.spent:
                raise ValueError("private Q07 job already used")
            self.spent = True
        return name
