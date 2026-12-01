# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the real CPU frontend, not just its mode resolver."""
import os
import pathlib
import subprocess
import sys
import tempfile

binary, build = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="vj306_cli_", dir=build) as temporary:
    root = pathlib.Path(temporary)
    trace = root / "routes.txt"
    trace.write_text("".join(f"{step} 128\n" for step in range(1, 513)))
    config = root / "modes.conf"
    config.write_text("promoter auto\n")
    env = dict(os.environ)
    env.pop("VEGAJET_PROMOTER", None)

    def run(options=(), override=None, success=True):
        local = dict(env)
        if override is not None:
            local["VEGAJET_PROMOTER"] = override
        result = subprocess.run([binary, "--trace", str(trace), *options], env=local,
                                capture_output=True, text=True, timeout=30)
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result.stdout + result.stderr

    assert "mode=off" in run()
    assert "mode=auto" in run(["--config", str(config)])
    assert "mode=off" in run(["--config", str(config)], "off")
    assert "mode=auto" in run(["--config", str(config), "--promoter", "auto"], "off")
    assert "mode=off" in run(["--config", str(config), "--promoter", "off"], "auto")
    assert "promotions=1" in run(["--promoter", "auto"])
    assert "promotions=0" in run(["--promoter", "off"])
    assert "expected auto or off" in run(override="bad", success=False)
    assert "mode=off" in run(["--promoter", "off"], "bad")
    config.write_text("promoter off extra\n")
    assert "config must contain exactly" in run(["--config", str(config)], success=False)
    config.write_text("promoter invalid\n")
    assert "config must contain exactly" in run(["--config", str(config), "--promoter", "off"], success=False)
    trace.write_text("1 128\n1 128\n")
    assert "nonincreasing" in run(success=False)
    print("PASS CPU CLI default-off, flag > env > file, actual promotion, strict config/trace rejection")
