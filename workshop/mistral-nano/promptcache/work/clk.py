# shader clock and power, twice a second, only while my real-weight prefill job runs
import glob,time,subprocess
f=[glob.glob(f'/sys/bus/pci/devices/0000:{c}:00.0/hwmon/hwmon*/freq1_input')[0] for c in ('0c','45','48')]
p=[x.replace('freq1_input','power1_average') for x in f]
def rd(x):
    try: return int(open(x).read())//1000000
    except OSError: return -1
seen=0
for _ in range(3600):
    on=subprocess.run(['pgrep','-f','vj_m5n_engine --gguf /srv/ai/models/mistral'],capture_output=True).returncode==0
    if on: seen=1; print(round(time.time(),1),*[rd(x) for x in f],*[rd(x) for x in p],flush=True); time.sleep(.5)
    elif seen: break
    else: time.sleep(1)
