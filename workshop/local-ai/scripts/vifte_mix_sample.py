#!/usr/bin/env python3
"""Print one CSV row: time, vifted mix value, blower curve command, three MI50 junctions, it8686 pwm4."""
import glob, json, socket, time
s = socket.socket(socket.AF_UNIX); s.connect("/run/vifte/vifte.sock"); s.sendall(b'{"cmd":"state"}\n')
b = b""
while not b.endswith(b"\n"):
    b += s.recv(1 << 20)
st = json.loads(b)
j = {x["id"]: x["value"] for x in st["sensors"] if x["id"].endswith("/temperature/1") and x["id"].startswith("/gpu-amd/")}
hw = next(p.rsplit("/", 1)[0] for p in glob.glob("/sys/class/hwmon/hwmon*/name") if open(p).read().strip() == "it8686")
pwm = open(hw + "/pwm4").read().strip()
curve = st["curves"].get("MI50 shared blower \u00b7 hottest GPU", {}).get("value")
print(f'{time.time():.1f},{st["custom"].get("Mix/MI50 hottest junction")},{curve},{j.get("/gpu-amd/0/temperature/1")},'
      f'{j.get("/gpu-amd/1/temperature/1")},{j.get("/gpu-amd/2/temperature/1")},{pwm}')
