import os,sys,json,time,subprocess,signal
from pathlib import Path
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
import runpy
thermal=runpy.run_path("/srv/dev-bulk/builds/m5n/fast/early-vrmem")
thermal['start']()
job=monitor.gpuq("verify")["job"]
monitor.require(job["cards"]==[0] and job["power_cap"]==175 and job["mclk_mhz"]==1140,"wrong grant")
print("GRANT",job,flush=True)
monitor.BDFS=("0c",)
def stop(*args):
    raise InterruptedError("stop requested")
signal.signal(signal.SIGTERM,stop)
def sample():
    vr=thermal['raw']()
    print(time.time(),vr,file=vrlog,flush=True)
    monitor.require(vr<124,"VrMem1 stop single-card bench")
    values=monitor.telemetry(175)
    vram=[int(monitor.read(Path(f'/sys/bus/pci/devices/0000:{b}:00.0/mem_info_vram_used')))/2**30 for b in monitor.BDFS]
    print(json.dumps([time.time(),vram,values]),file=out,flush=True)
    monitor.require(max(vram)<=30.2,"VRAM ceiling")
with open(sys.argv[1],"x") as out, open(sys.argv[1]+".vr","x") as vrlog:
    sample()
    p=subprocess.Popen(sys.argv[2:])
    try:
        while p.poll() is None:
            sample()
            time.sleep(.1)
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
    sample()
    sys.exit(p.returncode)
