#!/usr/bin/env python3
"""Diagnose a GPUQ safety latch and, with --release, archive it if every check passes.

Owner rule 2026-12-21: an unknown cause alone must not leave the cards stuck. The latch is renamed, never deleted.
  hold_diagnose.py                 diagnose only
  hold_diagnose.py --release       diagnose, then release if everything passes
  hold_diagnose.py --owner-approved 'their words'
                                   the owner was told what failed and said to release it anyway
  hold_diagnose.py --replay FILE   read-only: judge an archived latch against today's hardware state and its own logs
Exit: 0 healthy/released/no latch, 2 a check failed (ask the owner), 3 could not check (treat as failed).
"""
import argparse, datetime, glob, json, os, re, subprocess as sp, sys, time

LIB, HOLD = '/var/lib/gpuq', '/var/lib/gpuq/HOLD'
RUN = __import__('os').path.expandvars('$HOME/local-ai/run')
FLAGS = (RUN + '/TRIPPED', RUN + '/NO-GPU-STOP', '/var/lock/vegajet/PAUSED', '/etc/gpuq/maintenance')
GUARDS = ('mi50-guard', 'mi50-vrmem1-watch', 'vifted')
CARDS = ('0c', '45', '48')
SAMPLES, PERIOD, MAX_PER_HOUR = 10, 2.0, 3
# Fault lines only. A mode1 reset on resume from suspend is normal and is not listed.
KERNEL_BAD = re.compile(r'FULL CARD RESET BLOCKED|amdgpu.*(ring \S+ timeout|GPU reset begin|GPU recovery|protection.?fault|page fault|uncorrectable|'
                        r'hw_init.*fail|SMU.*(no response|time.?out)|device lost|failed to (resume|initialize))|'
                        r'AER:.*(uncorrect|fatal)|(mce|EDAC).*(hardware error|\bUE\b)|fallen off the bus', re.I)


def out(*cmd, ok=(0,)):
    p = sp.run(cmd, capture_output=True, text=True, timeout=20)
    if p.returncode not in ok:
        raise RuntimeError(f'{cmd[0:3]} exit {p.returncode}: {p.stderr.strip()[:200]}')
    return p.stdout


def sample():
    bad = [f'stop flag {f}' for f in FLAGS if os.path.lexists(f)]
    if out('systemctl', 'is-active', *GUARDS, ok=(0, 3)).split() != ['active'] * 3:
        bad.append('a guard service is down')
    for f in ('heartbeat', 'vrmem1'):
        age = time.time() - os.lstat(f'{RUN}/{f}').st_mtime
        if not -2 <= age <= 5:
            bad.append(f'{f} is stale ({age:.0f} s)')
    if os.listdir('/sys/class/kfd/kfd/proc'):
        bad.append('a process is using the GPUs')
    if 'gpuq-job-' in out('systemctl', 'list-units', '--no-legend', '--plain', 'gpuq-job-*'):
        bad.append('a GPU job is live')
    for c in CARDS:
        p = f'/sys/bus/pci/devices/0000:{c}:00.0'
        read = lambda n: open(f'{p}/{n}').read()
        temps = [int(open(t).read()) for t in glob.glob(p + '/hwmon/hwmon*/temp*_input')]
        if len(temps) < 3 or not all(0 < t < 65000 for t in temps):
            bad.append(f'card {c} temperature {temps}')
        ras = glob.glob(p + '/ras/*_err_count')
        if not ras or any(re.search(r'\b(ue|de):\s*[1-9]', open(f).read()) for f in ras):
            bad.append(f'card {c} memory errors or no RAS data')
        if '1725Mhz *' not in read('pp_dpm_sclk') or '1140Mhz *' not in read('pp_dpm_mclk'):
            bad.append(f'card {c} clocks are off')
        if not 0 <= int(read('mem_info_vram_used')) < 512 << 20:
            bad.append(f'card {c} memory is not empty')
        if not read('current_link_speed').startswith('16.0') or read('current_link_width').strip() != '16':
            bad.append(f'card {c} PCIe link is degraded')
    return bad


def history(at):
    """Was the latch written by the monitor (not a person), and is the kernel log free of GPU faults around and since it?"""
    bad, ts = [], lambda t: datetime.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M:%S')
    j = out('journalctl', '-u', 'gpuq-safety', '--since', ts(at - 5), '--until', ts(at + 15), '--no-pager', '-o', 'cat', ok=(0, 1))
    if not re.search(r"Failed with result|Main process exited", j):
        bad.append('the safety monitor did not write this hold, so a person may have set it')
    k = out('journalctl', '-k', '--since', ts(at - 600), '--no-pager', '-o', 'short-iso', ok=(0, 1))
    if not k.strip():
        out('journalctl', '-k', '-n', '1', '--no-pager')
    bad += ['kernel: ' + l[:200] for l in k.splitlines() if KERNEL_BAD.search(l)][:5]
    return bad


def wait_managed():
    mode = ''
    for _ in range(60):
        mode = json.loads(out('gpuq', 'status', '--json')).get('mode', '')
        if mode == 'managed': break
        time.sleep(1)
    return mode


def recent():
    names = out('sudo', '-n', 'ls', '-1', LIB).split()
    now = time.time()
    return sum(now - int(m[1]) < 3600 for m in (re.fullmatch(r'HOLD\.cleared-(\d+)', n) for n in names) if m)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--release', action='store_true')
    g.add_argument('--owner-approved', metavar='WORDS')
    g.add_argument('--replay')
    a = ap.parse_args()
    path = a.replay or HOLD
    if not a.replay and sp.run(['sudo', '-n', 'true'], capture_output=True).returncode:
        raise RuntimeError('passwordless sudo is unavailable')
    st = sp.run(['sudo', '-n', 'stat', '-c', '%Y %i', path], capture_output=True, text=True)
    if st.returncode:
        if 'No such file' not in st.stderr:
            raise RuntimeError(st.stderr.strip())
        print(json.dumps(dict(verdict='no-hold'))); return 0
    ident = st.stdout.strip()
    at = int(ident.split()[0])
    reason = out('sudo', '-n', 'cat', path).strip()
    bad = []
    if not a.replay:
        try:
            v = json.loads(out('gpuq', 'recover', '--dry-run', '--json', ok=range(256)))
        except ValueError:
            raise RuntimeError('gpuq recover gave no readable verdict')
        if v.get('verdict') == 'clearable' and not a.owner_approved:
            if not a.release:
                print(json.dumps(dict(verdict='healthy', via='gpuq recover', recover=v))); return 0
            p = sp.run(['gpuq', 'recover', '--json'], capture_output=True, text=True, timeout=180)
            mode = wait_managed()
            print(json.dumps(dict(verdict='released' if mode == 'managed' else 'failed', via='gpuq recover',
                                  exit=p.returncode, output=p.stdout.strip()[-800:], mode=mode), indent=1))
            return 0 if mode == 'managed' else 2
        if v.get('verdict') != 'refused-unknown':
            bad.append(f"gpuq recover says {v.get('verdict')}: {v.get('detail')}")
        n = recent()
        if n >= MAX_PER_HOUR:
            bad.append(f'{n} holds already cleared in the last hour')
    bad += history(at)
    for i in range(SAMPLES):
        bad += [b for b in sample() if b not in bad]
        if bad: break
        time.sleep(PERIOD)
    res = dict(verdict='failed' if bad else 'healthy', reason=reason or '(none given)', hold_time=at, problems=bad)
    if a.owner_approved:
        res['owner_approved'] = a.owner_approved
    elif bad or not a.release:
        print(json.dumps(res, indent=1))
        if bad: print('Tell the owner what failed and ask. If they say yes: --owner-approved', file=sys.stderr)
        return 2 if bad else 0
    if out('sudo', '-n', 'stat', '-c', '%Y %i', HOLD).strip() != ident:
        raise RuntimeError('the hold changed during the checks')
    # The monitor re-checks flags, guards and hardware when it restarts and holds again if a fault is still live.
    if a.owner_approved and os.path.lexists(FLAGS[0]):
        out('sudo', '-n', 'mv', '-n', FLAGS[0], f"{FLAGS[0]}.cleared-{time.strftime('%Y%m%d-%H%M%S')}-owner")
    new = f'{HOLD}.cleared-{int(time.time())}'
    out('sudo', '-n', 'mv', '-n', HOLD, new)
    mode = wait_managed()
    res.update(verdict='released' if mode == 'managed' else 'released-but-not-managed', archived=new, mode=mode)
    print(json.dumps(res, indent=1))
    return 0 if mode == 'managed' else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        print(json.dumps(dict(verdict='could-not-check', error=str(e)))); sys.exit(3)
