import os,sys,json,time,subprocess,signal
from pathlib import Path
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
import runpy
thermal=runpy.run_path("/srv/dev-bulk/builds/m5n/fast/early-vrmem")
thermal['start']()
job=monitor.gpuq("verify")["job"]
monitor.require(job["cards"]==[0,1,2] and job["power_cap"]==175 and job["mclk_mhz"]==1140,"wrong grant")
print("GRANT",job,flush=True)
def stop(*args):
    raise InterruptedError("stop requested")
signal.signal(signal.SIGTERM,stop)
def ras():
    for bus in monitor.BDFS:
        base=Path('/sys/bus/pci/devices')/('0000:'+bus+':00.0')/'ras'
        files=sorted(base.glob('*_err_count'))
        monitor.require(bool(files),'no RAS files')
        for f in files:
            pairs=[line.split(':',1)for line in f.read_text().splitlines() if ':' in line]
            monitor.require(bool(pairs),'missing RAS counter')
            for k,v in pairs:
                if k.strip().lower() in ('ue','de'):
                    monitor.require(int(v)==0,'RAS hardware error '+str(f))
def sample():
    ras()
    if 'p' in globals() and p.poll() is None:
        try:
            status=Path('/proc',str(p.pid),'status').read_text()
            monitor.require(not any(int(l.split()[1]) for l in status.splitlines() if l.startswith('VmSwap:')),'nonzero engine VmSwap')
        except ProcessLookupError:
            pass
        except FileNotFoundError:
            if p.poll() is None:raise

    vr=thermal['raw']()
    print(time.time(),vr,file=vrlog,flush=True)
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
            time.sleep(.5)
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
    sample()
    sys.exit(p.returncode)
