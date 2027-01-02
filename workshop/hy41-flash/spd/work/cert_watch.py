"""Additional certification-only watchdog, run INSIDE the normal production heat guard."""
import json, os, re, signal, subprocess as sp, sys, time
from pathlib import Path
root = Path(os.environ['DEV_PROJECTS']) / 'hy41-flash'
sys.path.insert(0, str(root / 'spd/src/tests/hy41_sprint'))
import sprint as s


def main():
    tag = os.environ['SPRINT_CERT_TAG']
    s.require(re.fullmatch(r'cert-[a-zA-Z0-9-]+', tag), 'invalid tag')
    s.require(os.getenv('GPUQ_CARDS') == '0,1,2' and os.getenv('GPUQ_JOB_ID') and os.getenv('GUARD_MEM') == '72'
              and os.getenv('GUARD_JUNCTION') == '80' and os.getenv('HY41_HEAT'), 'guard/grant absent')
    sp.run(['gpuq', 'verify'], check=True, timeout=5)
    sample = s.sensors(); sample(True)
    end = min(float(os.environ['SPRINT_CERT_END']), 1798393500) - 30
    stop = s.WORK / (tag + '.stop'); meter = s.WORK / (tag + '.meter')
    s.require(not stop.exists() and not meter.exists() and time.time() < end-100, 'stop, stale tag, or expired')
    peak = [0]*3; tick = 0; count = 0
    interrupted = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: interrupted.append(True))
    print('CERT_JOB',tag,os.environ['GPUQ_JOB_ID'],flush=True)
    p = sp.Popen(sys.argv[1:])
    try:
        while p.poll() is None:
            now = time.time()
            s.require(not interrupted and now < end, 'interrupted or lease ending')
            peak = list(map(max, peak, sample())); count += 1
            if now >= tick:
                data = dict(at=now, pid=p.pid, job=os.environ['GPUQ_JOB_ID'], peak_mib_floor=peak, samples=count)
                tmp = meter.with_suffix('.new');tmp.write_text(json.dumps(data));tmp.replace(meter);tick=now+3
            if stop.exists(): break
            time.sleep(.2)
        s.require(stop.exists(), 'server ended before requested shutdown')
    finally:
        print('CERT_PEAK',peak,'samples',count,flush=True)
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try: p.wait(timeout=12)
            except sp.TimeoutExpired:
                p.terminate();p.wait(timeout=5)
    sample()
    s.require(p.returncode == 0, f'server shutdown rc={p.returncode}')
    print('CERT_DRAINED', tag, flush=True)


if __name__ == '__main__': main()
