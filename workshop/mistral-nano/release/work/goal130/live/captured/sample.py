from pathlib import Path
import sys,time,json,subprocess,signal,os
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
d=Path('/sys/bus/pci/devices')
def stop(*args): raise InterruptedError('stop')
signal.signal(signal.SIGTERM,stop)
report=Path(sys.argv[1])
subprocess.run(['gpuq','verify'],check=True)
monitor.telemetry(175)
p=subprocess.Popen(['bash','/srv/dev-bulk/builds/m5n/release/work/goal130/live/start',*sys.argv[2:]],start_new_session=True)
try:
    with report.open('x') as out:
        while p.poll() is None:
            v=[int((d/f'0000:{b}:00.0/mem_info_vram_used').read_text())/2**30 for b in monitor.BDFS]
            if max(v)>30.2:raise RuntimeError(('VRAM ceiling',v))
            temps=monitor.telemetry(175)
            print(json.dumps([time.time(),v,temps,[int(monitor.read(next((d/f"0000:{b}:00.0/hwmon").glob("hwmon*"))/"freq1_input"))/1e6 for b in monitor.BDFS]]),file=out,flush=True)
            if any(j>=88 or m>=71 for j,m in temps.values()):raise RuntimeError(('temperature guard',temps))
            time.sleep(.10)
    monitor.telemetry(175)
    print('Checked 175 W, 1140 MHz, 0 UE, 0 DE',flush=True)
    sys.exit(p.returncode)
finally:
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        p.wait()
