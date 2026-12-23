"""Exercise both capture producers in separate private, automatically removed directories."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as work:
    env = dict(os.environ, TMPDIR=work, D01_CPP_BRIDGE=work, PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.argv[1], work], env=env, check=True)
    subprocess.run([sys.executable, str(root / 'ir/tests/test_capture_io.py')], env=env, check=True)
with tempfile.TemporaryDirectory() as work:
    env = dict(os.environ, TMPDIR=work, D01_E2E='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.argv[2]], env=env, check=True)
    subprocess.run([sys.executable, str(root / 'tests/d01_capture_compare.py')], env=env, check=True)
