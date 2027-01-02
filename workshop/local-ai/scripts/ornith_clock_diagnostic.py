#!/usr/bin/env python3
"""One authorized, recorded clock diagnostic; never clears a latch or changes limits.

Run under bench_record and a systemd RuntimeMaxSec ceiling. Stops the owned arm
on one second of the guard's clock precursor, telemetry loss, cap drift, a latch,
or the twelve-minute deadline. Preserves raw metrics and process/cgroup evidence.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from ornith_clock_capture import sample

ROOT = Path(__file__).resolve().parents[1]
DEVICE = Path('/sys/bus/pci/devices/<pci-0b>')


def read_optional(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def stop_reason(record):
    if record.get('gpu_metrics_decoded', {}).get('status') != 'decoded':
        return 'telemetry unavailable'
    sensors = next(iter(record.get('hwmon_raw', {}).values()), {})
    try:
        if int(sensors['power1_cap']) != 200000000:
            return 'power cap drift'
        edge, junction, mem = [int(sensors[f'temp{i}_input']) / 1000 for i in (1, 2, 3)]
        if edge >= 80 or mem >= 80 or junction >= 90:
            return 'temperature limit'
        busy = int(record['sysfs']['gpu_busy_percent'])
        sclk = int(sensors['freq1_input']) / 1000000
        mclk = int(sensors['freq2_input']) / 1000000
    except (KeyError, TypeError, ValueError):
        return 'telemetry unavailable'
    return 'clock precursor' if busy >= 90 and sclk <= 1000 and mclk <= 400 else None


def process_sample(pid):
    base = Path('/proc') / str(pid)
    result = {'pid': pid, 'io': read_optional(base / 'io'),
              'status': read_optional(base / 'status'), 'stat': read_optional(base / 'stat')}
    cgroup = read_optional(base / 'cgroup') or ''
    for line in cgroup.splitlines():
        if line.startswith('0::'):
            relative = line[3:].lstrip('/')
            directory = (Path('/sys/fs/cgroup') / relative).resolve()
            if directory.is_relative_to('/sys/fs/cgroup'):
                result['cgroup'] = {name: read_optional(directory / name) for name in
                                    ('memory.current', 'memory.swap.current', 'memory.events',
                                     'memory.stat', 'memory.pressure', 'cpu.stat', 'cpu.pressure')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    name = cfg['container']
    arms = ('clockdiag-7b972e', 'clockpeak-7b972e')
    command = cfg['command']
    if (len(command) != 4 or command[:2] != ['bash', 'scripts/ornith-arm-strata.sh']
            or command[2] not in arms or command[3] != '65536'
            or name != f'ornith-arm-strata-{command[2]}-65536'):
        raise ValueError('command does not match an explicitly authorized arm')
    expected_policy = {'clockdiag-7b972e': 'high', 'clockpeak-7b972e': 'profile_peak'}[command[2]]
    if cfg['env'].get('DPM_POLICY') != expected_policy:
        raise ValueError('policy does not match the authorized arm')
    if any(key in ('ROOT', 'DPM_STATE', 'GPU_LEASE', 'NO_GPU_STOP') or key.startswith('MI50_') for key in cfg['env']):
        raise ValueError('configuration cannot override safety paths')
    for flag in ('TRIPPED', 'NO-GPU-STOP'):
        if (ROOT / 'run' / flag).exists():
            raise RuntimeError('refused: ' + flag)
    before = sample(DEVICE)
    if stop_reason(before) is not None:
        raise RuntimeError('unsafe initial telemetry')
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.out / 'incident.jsonl'
    policy = before['sysfs']['power_dpm_force_performance_level']
    if policy not in ('auto', 'high'):
        raise RuntimeError('unexpected initial DPM policy')
    existing = subprocess.run(['sudo', '-n', 'docker', 'ps', '-a', '--format', '{{.Names}}'],
                              capture_output=True, text=True, timeout=5, check=True)
    if name in existing.stdout.splitlines():
        raise RuntimeError('refused: diagnostic container already exists')
    env = {**os.environ, **cfg['env']}
    child = None
    reason = None
    started = time.monotonic()
    precursor_since = None
    pid = None
    next_process = 0.0
    def interrupted(signum, frame):
        raise InterruptedError('diagnostic interrupted')
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        with metrics.open('x', buffering=1) as output:
            child = subprocess.Popen(cfg['command'], cwd=ROOT, env=env, start_new_session=True)
            while child.poll() is None:
                now = time.monotonic()
                if now - started >= 720:
                    reason = 'twelve-minute deadline'
                    break
                record = sample(DEVICE)
                record['elapsed_s'] = now - started
                reason = stop_reason(record)
                if reason == 'clock precursor':
                    if precursor_since is None:
                        precursor_since = now
                    if now - precursor_since < 1.0:
                        reason = None
                else:
                    precursor_since = None
                output.write(json.dumps(record, sort_keys=True) + '\n')
                if (ROOT / 'run/TRIPPED').exists() or (ROOT / 'run/NO-GPU-STOP').exists():
                    reason = 'stop latch appeared'
                if reason:
                    try:
                        with (ROOT / 'run/TRIPPED').open('x') as latch:
                            latch.write(f'{time.time():.0f} diagnostic early stop: {reason}\n')
                            latch.flush()
                            os.fsync(latch.fileno())
                    except FileExistsError:
                        pass
                    break
                if now >= next_process:
                    if pid is None:
                        proc = subprocess.run(['sudo', '-n', 'docker', 'inspect', '-f', '{{.State.Pid}}', name],
                                              capture_output=True, text=True, timeout=2)
                        if proc.returncode == 0 and proc.stdout.strip().isdigit() and int(proc.stdout) > 0:
                            pid = int(proc.stdout)
                    if pid:
                        output.write(json.dumps({'utc': record['utc'], 'elapsed_s': record['elapsed_s'],
                                                 'process': process_sample(pid)}, sort_keys=True) + '\n')
                    next_process = now + 1.0
                time.sleep(0.2)
    except BaseException as exc:
        reason = f'{type(exc).__name__}: {exc}'
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        cleanup_errors = []
        restored = None
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError as exc:
                cleanup_errors.append(str(exc))
            # Stop the owned GPU process before waiting for launcher teardown.
            for operation in ('kill', 'rm'):
                command = ['sudo', '-n', 'docker', operation]
                if operation == 'rm':
                    command.append('-f')
                try:
                    subprocess.run(command + [name], capture_output=True, timeout=3)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    cleanup_errors.append(str(exc))
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError as exc:
                    cleanup_errors.append(str(exc))
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    cleanup_errors.append('launcher unreaped after SIGKILL')
            try:
                restored = subprocess.run(['sudo', '-n', 'tee', str(DEVICE / 'power_dpm_force_performance_level')],
                                          input=policy + '\n', capture_output=True, text=True, timeout=3)
            except (OSError, subprocess.TimeoutExpired) as exc:
                cleanup_errors.append(str(exc))
            try:
                remaining = subprocess.run(['sudo', '-n', 'docker', 'ps', '-a', '--format', '{{.Names}}'],
                                           capture_output=True, text=True, timeout=3)
                if remaining.returncode != 0 or name in remaining.stdout.splitlines():
                    cleanup_errors.append('owned container absence not established')
            except (OSError, subprocess.TimeoutExpired) as exc:
                cleanup_errors.append(str(exc))
        policy_after = read_optional(DEVICE / 'power_dpm_force_performance_level')
        if child is not None and policy_after != policy:
            cleanup_errors.append('DPM policy not restored')
        result = {'reason': reason, 'elapsed_s': time.monotonic() - started,
                  'child_exit': child.poll() if child else None,
                  'policy_restore_exit': restored.returncode if restored else None,
                  'cleanup_errors': cleanup_errors,
                  'policy_after': policy_after}
        (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('DIAGNOSTIC ' + json.dumps(result), flush=True)
    return 0 if reason is None and child and child.returncode == 0 and restored and restored.returncode == 0 and not cleanup_errors else 20


if __name__ == '__main__':
    raise SystemExit(main())
