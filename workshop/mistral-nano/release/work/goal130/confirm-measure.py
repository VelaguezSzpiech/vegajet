from pathlib import Path
import sys,time,json,subprocess
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
d=Path('/sys/bus/pci/devices')
report=Path(sys.argv[1])
p=subprocess.Popen(['bash','/srv/dev-bulk/builds/m5n/release/work/goal130/confirm-launch',sys.argv[2]])
try:
    with report.open('x') as out:
        while p.poll() is None:
            v=[int((d/f'0000:{b}:00.0/mem_info_vram_used').read_text())/2**30 for b in monitor.BDFS]
            if max(v)>30.2:raise RuntimeError(('VRAM ceiling',v))
            print(json.dumps([time.time(),v,monitor.telemetry(175),[int(monitor.read(next((d/f"0000:{b}:00.0/hwmon").glob("hwmon*"))/"freq1_input"))/1e6 for b in monitor.BDFS]]),file=out,flush=True)
            time.sleep(.10)
    sys.exit(p.returncode)
finally:
    if p.poll() is None:
        p.terminate()
        p.wait()
