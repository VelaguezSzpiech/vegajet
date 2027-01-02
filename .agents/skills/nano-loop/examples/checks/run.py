"""Example, replace the cases. Runs the solution (a program that reads stdin and prints the answer) on fixed inputs."""
import json, subprocess, sys
CASES = [("1 2", "3"), ("5 5", "10")]
bad = []
for i, want in CASES:
    try:
        r = subprocess.run([sys.executable, sys.argv[1]], input=i, capture_output=True, text=True, timeout=5)
        got = r.stdout.strip() or r.stderr.strip()[-200:]
    except subprocess.TimeoutExpired:
        got = "no answer after 5 s"
    if got != want:
        bad.append(f"input {i!r}: expected {want!r}, got {got!r}")
print(json.dumps({"score": 1-len(bad)/len(CASES), "notes": "\n".join(bad[:5])}))
