from pathlib import Path
import sys,time,json,subprocess
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
monitor.BDFS=("0c",)
d=Path('/sys/bus/pci/devices')
report=Path(sys.argv[1])
p=subprocess.Popen(['bash','./xpairjob',sys.argv[2]])
try:
    with report.open('x') as out:
        while p.poll() is None:
            v=[int((d/f'0000:{b}:00.0/mem_info_vram_used').read_text())/2**30 for b in monitor.BDFS]
            if max(v)>30.2:raise RuntimeError(('VRAM ceiling',v))
            temps=monitor.telemetry(175)["0c"];assert temps[0]<88 and temps[1]<71;print(json.dumps([time.time(),v,monitor.telemetry(175)]),file=out,flush=True)
            time.sleep(.5)
    sys.exit(p.returncode)
finally:
    if p.poll() is None:
        p.terminate()
        p.wait()
