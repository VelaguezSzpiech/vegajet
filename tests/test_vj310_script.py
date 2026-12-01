# SPDX-License-Identifier: AGPL-3.0-only
"""Offline validation fixtures; these are not hardware qualification evidence."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

pwsh, script, scratch = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="vj310-test-", dir=scratch) as work:
    directory = Path(work)
    kfd = dict(backend="kfd", platform="linux", model_sha256="1" * 64,
               plan_sha256="2" * 64, tokens=list(range(129)), decode_tok_s=20)
    vulkan = dict(kfd, backend="vulkan", platform="windows", decode_tok_s=10)
    soak = dict(duration_seconds=600, tdr_count=0, page_fault_count=0, token_parity=True,
                started_utc="2025-01-01T00:00:00Z", ended_utc="2025-01-01T00:10:00Z")

    def run(records, success):
        paths = []
        for name, record in zip(("kfd", "vulkan", "soak"), records):
            path = directory / (name + ".json")
            path.write_text(json.dumps(record), encoding="utf-8")
            paths.append(str(path))
        result = subprocess.run([pwsh, "-NoProfile", "-File", script, "-ValidateRecordsOnly",
                                 "-KfdRecord", paths[0], "-VulkanRecord", paths[1], "-SoakRecord", paths[2]],
                                capture_output=True, text=True, timeout=30)
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        if success:
            assert "NOT hardware qualification" in result.stdout, result.stdout
        assert not (directory / "qualification.json").exists()

    run([kfd, vulkan, soak], True)
    mutations = [
        (1, "backend", "kfd"), (1, "platform", "linux"),
        (1, "model_sha256", "3" * 64), (1, "plan_sha256", "0" * 64),
        (0, "model_sha256", "bad"), (1, "tokens", list(range(128))),
        (1, "tokens", [0] * 129), (1, "tokens", [float(i) for i in range(129)]),
        (1, "decode_tok_s", 9.99), (1, "decode_tok_s", 0), (1, "decode_tok_s", "10"),
        (0, "decode_tok_s", -1), (0, "decode_tok_s", None),
        (2, "duration_seconds", 599), (2, "duration_seconds", "600"),
        (2, "tdr_count", 1), (2, "tdr_count", False), (2, "page_fault_count", 1),
        (2, "token_parity", "true"), (2, "token_parity", False),
        (2, "ended_utc", "2025-01-01T00:09:59Z"), (2, "started_utc", "bad"),
    ]
    for index, key, value in mutations:
        records = copy.deepcopy([kfd, vulkan, soak])
        records[index][key] = value
        run(records, False)
    for index, key in [(0, "tokens"), (1, "decode_tok_s"), (2, "tdr_count")]:
        records = copy.deepcopy([kfd, vulkan, soak])
        del records[index][key]
        run(records, False)
    if os.name != "nt":
        result = subprocess.run([pwsh, "-NoProfile", "-File", script], capture_output=True, text=True)
        assert result.returncode == 77 and "hw:radeon-vii-windows" in result.stdout
print("ok: VJ-310 record checks reject invalid evidence; offline checks never qualify hardware")
