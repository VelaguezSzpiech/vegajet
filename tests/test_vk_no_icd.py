# SPDX-License-Identifier: AGPL-3.0-only
"""Missing Vulkan ICD must be an explicit 77 skip, not a crash or a false pass."""
import os
from pathlib import Path
import subprocess
import sys

for binary in sys.argv[1:]:
    missing = str(Path(binary).resolve().parent / "vj-deliberately-missing-icd.json")
    assert not Path(missing).exists()
    env = dict(os.environ, VK_ICD_FILENAMES=missing, VK_DRIVER_FILES=missing)
    result = subprocess.run([binary], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 77 and "SKIP" in result.stdout + result.stderr, result.stdout + result.stderr
print("ok: Vulkan oracles return skip 77 with no ICD")
