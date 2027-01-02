#!/usr/bin/env python3
"""nano_real.py: the owner's own commands on the real weights: nano serve, ask, a chat of three turns, Ctrl-C."""
import os, signal, subprocess, sys, time
N = "/srv/dev-bulk/builds/m5n/nano"; log = open("nano_serve.log", "w+"); bad = 0
p = subprocess.Popen([N, "serve", "10"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
text = lambda: open("nano_serve.log").read()
t = time.time()
while "ready: " not in text():
    if p.poll() is not None or time.time() - t > 420: print(text(), "STOPPED: no server"); p.poll() is None and os.killpg(p.pid, signal.SIGINT); sys.exit(1)
    time.sleep(1)
print("ready after %.0f s" % (time.time() - t), flush=True)
def run(args, say=None, want=""):
    global bad
    r = subprocess.run([N, *args], input=say, capture_output=True, text=True, timeout=200); print(r.stdout, r.stderr, flush=True)
    if r.returncode or want not in r.stdout: bad += 1; print("FAIL", args, "without", want)
    return r.stdout
run(["ask", "What is 17 times 23? Answer with the number only."], want="391")
o = run(["chat"], "My cat is called Biscuit. Write two sentences about a cat asleep on a windowsill.\nWhat is my cat called? One word.\nSummarize our chat in one sentence.\n", "Biscuit")
if o.count("prompt tokens") != 3: bad += 1; print("FAIL turns")
t = time.time(); os.killpg(p.pid, signal.SIGINT)
try: rc = p.wait(60)
except subprocess.TimeoutExpired: rc = "still running"; bad += 1
print("Ctrl-C: server ended in %.1f s, code %s" % (time.time() - t, rc)); print(text()[-700:])
if ", 0 errors" not in text(): bad += 1; print("FAIL: no ordered release")
print("NANO", "FAIL" if bad else "PASS"); sys.exit(bool(bad))
