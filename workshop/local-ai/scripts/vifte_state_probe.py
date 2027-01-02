#!/usr/bin/env python3
"""Read-only: ask vifted for its state and print the MI50 mix value vs the three junctions and the blower command."""
import json, socket
s = socket.socket(socket.AF_UNIX); s.connect("/run/vifte/vifte.sock")
s.sendall(b'{"cmd": "state"}\n')
buf = b""
while not buf.endswith(b"\n"):
    chunk = s.recv(1 << 20)
    if not chunk: break
    buf += chunk
st = json.loads(buf)
def find(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from find(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from find(v, f"{path}[{i}]")
    else:
        yield path, o
keys = ("MI50 hottest junction", "/gpu-amd/0/temperature/1", "/gpu-amd/1/temperature/1", "/gpu-amd/2/temperature/1", "MI50 shared")
for path, val in find(st):
    if isinstance(val, str) and any(k in val for k in keys):
        print(path, "=", val)
print("top-level keys:", list(st)[:20] if isinstance(st, dict) else type(st))
