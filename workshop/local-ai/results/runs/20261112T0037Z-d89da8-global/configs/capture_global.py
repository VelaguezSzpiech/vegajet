#!/usr/bin/env python3
"""Bounded diagnostic capture; no clock/power changes or memory contents."""
import json, os, pathlib, signal, subprocess, sys, time
ROOT = pathlib.Path('$HOME/local-ai')
sys.path.insert(0, str(ROOT / 'scripts'))
import guard
EVENTS = ['sched:sched_switch', 'sched:sched_wakeup', 'sched:sched_process_fork',
          'sched:sched_process_exec', 'sched:sched_process_exit',
          'block:block_rq_issue', 'block:block_rq_complete',
          'vmscan:mm_vmscan_direct_reclaim_begin', 'vmscan:mm_vmscan_direct_reclaim_end',
          'dma_fence:dma_fence_signaled', 'amdgpu:amdgpu_sched_run_job']

def run_cmd(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, timeout=20, **kw)

def snapshot():
    rows = []
    for p in pathlib.Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            text = (p/'stat').read_text(); end = text.rfind(')'); s = text[end+2:].split()
            rows.append({'pid': int(p.name), 'comm': text[text.find('(')+1:end],
                         'state': s[0], 'ppid': int(s[1]), 'minflt': int(s[7]),
                         'majflt': int(s[9]), 'utime': int(s[11]), 'stime': int(s[12]),
                         'threads': int(s[17]), 'start_ticks': int(s[19]),
                         'vsize_bytes': int(s[20]), 'rss_pages': int(s[21])})
        except (OSError, ValueError, IndexError): pass
    return {'epoch': time.time(), 'mono_ns': time.monotonic_ns(), 'processes': rows,
            'meminfo': pathlib.Path('/proc/meminfo').read_text(),
            'vmstat': pathlib.Path('/proc/vmstat').read_text(),
            'pressure': {n: pathlib.Path('/proc/pressure', n).read_text() for n in ('cpu','memory','io')}}

def main():
    rid = sys.argv[1]; out = ROOT/'results/runs'/rid
    unit = 'mi50-global-' + rid.lower(); owned = False; child = None
    reason = 'deadline'; started = time.monotonic(); low_since = None
    h, d = guard.find_mi50()
    assert int((pathlib.Path(h)/'power1_cap').read_text()) == 150000000
    assert run_cmd(['systemctl','is-active','--quiet','mi50-guard','coolercontrold']).returncode == 0
    assert time.time()-(ROOT/'run/heartbeat').stat().st_mtime < 5
    assert not any((ROOT/'run'/f).exists() for f in ('TRIPPED','NO-GPU-STOP','THERMAL-TEST-STOP'))
    sample = guard.read_sample(h,d)
    assert sample and sample[1] < 85 and max(sample[0],sample[2],*sample[7:10]) < 75 and sample[-1] >= 500
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    perf = ['/usr/bin/perf','record','-a','--overwrite','-m','8M','--clockid','mono',
            '--tail-synthesize','--timestamp','--sample-cpu','-g','--kernel-callchains',
            '-o',str(out/'global.perf.data')]
    for event in EVENTS: perf += ['-e',event]
    perf += ['--','sleep','440']
    try:
        cmd = ['sudo','-n','systemd-run','--unit='+unit,'--collect',
               '--property=RuntimeMaxSec=450','--property=KillSignal=SIGINT',
               '--property=TimeoutStopSec=10','--property=StandardError=append:'+str(out/'perf.log')] + perf
        r = run_cmd(cmd)
        if r.returncode: raise RuntimeError(r.stderr)
        owned = True
        # Verify the command remains alive before allowing a GPU workload.
        r = run_cmd(['sudo','-n','systemctl','show',unit,'-p','ActiveState','--value'])
        if r.stdout.strip() != 'active': raise RuntimeError('perf unit not active: '+r.stdout)
        child = subprocess.Popen([sys.executable,str(ROOT/'run/thermal-background-203a98.py'),rid,'150','360'])
        with (out/'global-snapshots.jsonl').open('w', buffering=1) as log:
            while child.poll() is None and time.monotonic()-started < 420:
                row = snapshot(); sample = guard.read_sample(h,d); row['gpu'] = sample
                log.write(json.dumps(row)+'\n')
                if not sample: reason='telemetry lost'; break
                low = sample[6] >= 90 and sample[4] < 1000 and sample[5] <= 400
                low_since = (low_since or time.monotonic()) if low else None
                if low_since and time.monotonic()-low_since >= 5:
                    reason = 'clock-drop capture complete'; break
                # No weakening of the independent thermal runner/production guard.
                if time.time()-(ROOT/'run/heartbeat').stat().st_mtime >= 5:
                    reason='guard heartbeat stale'; break
                time.sleep(1)
            else:
                reason = 'workload ended' if child.poll() is not None else 'outer deadline'
    except BaseException as exc:
        reason = 'capture error: '+repr(exc)
    finally:
        if owned:
            stopped = run_cmd(['sudo','-n','systemctl','stop',unit])
            if stopped.returncode: reason += '; PERF STOP FAILED '+stopped.stderr
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                run_cmd(['systemctl','--user','stop','strata-coder.service'])
                child.kill(); child.wait(timeout=5)
        (out/'global-result.json').write_text(json.dumps({'reason':reason,'elapsed_s':time.monotonic()-started,
             'events':EVENTS,'memory_contents_collected':False,'hip_dispatch_coverage':False},indent=2)+'\n')
        print('GLOBAL_CAPTURE_RESULT',reason,flush=True)
    return 0 if reason in ('clock-drop capture complete','workload ended') else 1

if __name__ == '__main__': sys.exit(main())
