"""One-card screens through the verified grant. Use only its one visible GPU."""
from pathlib import Path
import os,json,sys,time,signal,subprocess,runpy
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
thermal=runpy.run_path('/srv/dev-bulk/builds/m5n/fast/production/early-vrmem')
job=monitor.gpuq("verify")["job"]
idx=int(sys.argv[1])
monitor.require(job["cards"]==[idx] and job["power_cap"]==175 and job["mclk_mhz"]==1140,"wrong grant")
monitor.BDFS=(monitor.BDFS[idx],)
print("GRANT",job,flush=True)
def stop(*args):
    raise InterruptedError("stop requested")
signal.signal(signal.SIGTERM,stop)
def sample():
    vr=thermal['raw']()
    values=monitor.telemetry(175)
    vram=[int(monitor.read(Path(f'/sys/bus/pci/devices/0000:{b}:00.0/mem_info_vram_used')))/2**30 for b in monitor.BDFS]
    print(json.dumps([time.time(),vram,values,vr]),file=out,flush=True)
    monitor.require(max(vram)<=30.2,"VRAM ceiling")
    return (vr,*next(iter(values.values())))
with open(sys.argv[2],"x") as out:
    thermal['start']()
    for _ in range(120):
        vr,j,t=sample()
        if vr<=118 and j<=78 and t<=64:break
        time.sleep(.25)
    else: raise SystemExit('temperature preflight')
    p=subprocess.Popen(sys.argv[3:],start_new_session=True)
    try:
        while p.poll() is None:
            v,j,t=sample()
            monitor.require(v<124 and j<88 and t<71,"single card screen paused at thermal boundary")
            time.sleep(.1)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
    sample()
    sys.exit(p.returncode)
