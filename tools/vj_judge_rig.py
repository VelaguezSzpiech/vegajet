"""Serialized, thermally supervised production decode and token parity for vj_judge."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from vj_judge import (ENV_BLOCKER, NO_SPEEDUP, PARITY_FAIL, ROOT, Reject, clean_env,
                      changed_paths, compare_arms, configured, git, lease_seconds, ninja, parse_sweep, read_cache,
                      require, run_process, under)


# Owner policy (2026-12-11, docs/RIG_POLICY.md): graceful HBM-temperature stop 5 C below mi50-guard's instant kill at
# 80 C (firmware HBM limit 94 C). VJ_TMEM_STOP_C may only LOWER it (stricter runs); values above 75 C are ignored.
TMEM_POLICY_C = 75.0


def tmem_stop_c(env=os.environ):
    try:
        wanted = float(env.get('VJ_TMEM_STOP_C', TMEM_POLICY_C))
    except ValueError:
        return TMEM_POLICY_C
    return min(wanted, TMEM_POLICY_C) if wanted > 0 else TMEM_POLICY_C


TMEM_STOP_C = tmem_stop_c()

def is_evdi_display(device):
    try:
        bus = (device / 'subsystem').resolve(strict=True)
        return bus.name == 'platform' and (device / 'driver').resolve(strict=True) == bus / 'drivers/evdi'
    except OSError:
        return False


def amd_drm_devices(drm):
    # cardN-DP-M and other connector nodes may also have a device link.
    cards = [path for path in drm.iterdir() if re.fullmatch(r'card[0-9]+', path.name)]
    for card in sorted(cards, key=lambda path: int(path.name[4:])):
        device = card / 'device'
        try:
            vendor = (device / 'vendor').read_text().strip()
        except FileNotFoundError:
            # EVDI platform displays have no PCI vendor. Fail closed for
            # missing PCI devices, unknown drivers and broken sysfs links.
            if is_evdi_display(device):
                continue
            raise
        if vendor == '0x1002':
            yield device


_journal_start = None


def journal_now():
    # journalctl accepts seconds since the Unix epoch, independent of DST and local time.
    return f'@{int(time.time())}'


def bind_journal(health, spec, state=None):
    """Keep an immutable first-window bound across workers and restarts in this run directory."""
    global _journal_start
    local = getattr(health, 'journal_since', None) or journal_now()
    def seconds(value):
        require(isinstance(value, str) and re.fullmatch(r'@[0-9]{1,12}', value), 'invalid journal lower bound')
        return int(value[1:])
    start = min(local, spec.get('journal_since', local), _journal_start or local, key=seconds)
    if state is not None:
        anchor = state / 'rig-journal-start'
        # Publish only a complete record. Concurrent parents must not replace the winner.
        if not anchor.exists():
            with tempfile.NamedTemporaryFile(mode='w', dir=state, encoding='ascii') as stream:
                stream.write(start + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                try:
                    os.link(stream.name, anchor)
                except FileExistsError:
                    pass
        with anchor.open('r', encoding='ascii') as stream:
            saved = stream.read(32)
        require(saved.endswith('\n'), 'incomplete journal anchor')
        saved = saved[:-1]
        # A concurrent parent may publish after our health sample but before this read.
        require(seconds(saved) <= seconds(journal_now()), 'journal anchor in future; check system clock')
        start = min(start, saved, key=seconds)
    _journal_start = start
    health.journal_since = _journal_start
    return _journal_start


def check_journal(since, path):
    try:
        fault = kernel_log(since, path)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Reject(ENV_BLOCKER, f'GPU journal check unavailable: {exc}') from exc
    require(not fault, 'GPU fault in kernel journal; stop and inspect the rig')


class Health:
    def __init__(self):
        self.journal_since = journal_now()
        require(os.access('/sys/class/kfd/kfd/proc', os.R_OK | os.X_OK),
                'KFD process teardown telemetry unavailable')
        self.cards = []
        for entry in amd_drm_devices(Path('/sys/class/drm')):
            hwmon = [p for p in (entry / 'hwmon').glob('hwmon*') if (p / 'name').read_text().strip() == 'amdgpu']
            require(len(hwmon) == 1, 'missing or ambiguous AMD GPU hwmon')
            mem = [p.with_name(p.name.replace('_label', '_input')) for p in hwmon[0].glob('temp*_label')
                   if p.read_text().strip().lower() in {'mem', 'memory', 'hbm'}]
            ras = sorted((entry / 'ras').glob('*_err_count'))
            require(len(mem) == 1 and (entry / 'ras/umc_err_count') in ras,
                    'GPU memory temperature or UMC RAS telemetry unavailable')
            self.cards.append((mem[0], hwmon[0] / 'power1_cap', ras))
        require(self.cards and os.access('/dev/kfd', os.R_OK | os.W_OK), 'accessible KFD and AMD GPU telemetry required')
        self.check()

    def check(self):
        for idx, (mem, cap, ras) in enumerate(self.cards):
            tmem = int(mem.read_text()) / 1000
            require(0 < tmem < TMEM_STOP_C, f'card {idx}: TMem={tmem:g} C (requires <{TMEM_STOP_C:g} C and valid telemetry)')
            require(int(cap.read_text()) > 0, f'card {idx}: no readable active power cap')
            for block in ras:
                counters = dict(re.findall(r'^\s*(ue|de):\s*(\d+)\s*$', block.read_text(), re.MULTILINE))
                require('ue' in counters and (block.stem != 'umc_err_count' or 'de' in counters),
                        f'card {idx}: incomplete RAS counters for {block.stem}')
                require(not any(int(value) for value in counters.values()),
                        f'card {idx}: nonzero UE/DE in {block.stem}')


def require_queue_preflight():
    require(os.environ.get('GPUQ_PREFLIGHT', 'on').strip().lower() == 'on', 'gpuq preflight must be enabled')


def queue_command(root, timeout, command):
    require_queue_preflight()
    require(shutil.which('gpuq'), 'gpuq is required for GPU jobs')
    require((root / 'tools/rig_queue.sh').is_file(), 'missing rig_queue.sh')
    return ['gpuq', 'run', '--exclusive', '--wait', '0', '--purpose', 'VegaJet optimization gate',
            '--max-sec', str(timeout), '--', 'bash', str(root / 'tools/rig_queue.sh'),
            '--rig', '--timeout', str(timeout), '--', *command]


DRAIN_SECONDS = 20  # SIGINT lets the runtime stop at an idle queue boundary before SIGKILL tears queues down
JOURNAL_TIMEOUT = 30
RELEASE_TIMEOUT = 10


def worker_deadline(timeout, lease_deadline=None):
    # Reserve both journal reads, process release, drain and startup/evidence overhead inside the lease.
    reserve = DRAIN_SECONDS + 2 * JOURNAL_TIMEOUT + RELEASE_TIMEOUT + 30
    def finite_number(value):
        return type(value) in (float, int) and -math.inf < value < math.inf and abs(value) <= sys.float_info.max

    require(finite_number(timeout) and timeout > reserve, f'rig timeout must exceed {reserve}s for safe cleanup')
    now = time.monotonic()
    end = now + timeout
    if lease_deadline is not None:
        require(finite_number(lease_deadline), 'invalid parent lease deadline')
        end = min(end, lease_deadline)
    require(end - reserve > now, 'lease cleanup budget exhausted before worker startup')
    return end - reserve


KFD_PROC = Path('/sys/class/kfd/kfd/proc')


def kfd_clients_present():
    return any(name.isdecimal() for name in os.listdir(KFD_PROC))


def wait_kfd_release(pid):
    """A missing PID alone does not establish that the exclusive rig is idle."""
    start = time.monotonic()
    while True:
        try:
            os.stat(KFD_PROC / str(pid))
            reason = 'KFD process still registered after teardown timeout'
        except FileNotFoundError:
            # A vanished root or a descendant outside the original group must not pass.
            if not kfd_clients_present():
                return time.monotonic() - start
            reason = 'other KFD processes remain after teardown timeout'
        require(time.monotonic() - start < RELEASE_TIMEOUT, reason)
        time.sleep(0.1)


def kfd_evicted_ms(pid):
    """KFD's per-process queue eviction time summed over GPUs (each eviction is a CWSR save/restore), or None."""
    total, seen = 0, False
    try:
        for stats in Path(f'/sys/class/kfd/kfd/proc/{pid}').glob('stats_*'):
            total += int((stats / 'evicted_ms').read_text())
            seen = True
    except (OSError, ValueError):
        return None
    return total if seen else None


def kernel_log(since, path):
    """Scan the entire arm, including faults on ranks not used by the benchmark."""
    try:
        proc = subprocess.run(['journalctl', '-k', '--no-pager', '-o', 'short-precise', '--since', since],
                              capture_output=True, text=True, errors='replace', timeout=JOURNAL_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        def partial(data):
            return data.decode(errors='replace') if isinstance(data, bytes) else data or ''
        path.write_text(partial(exc.stdout))
        path.with_suffix('.status').write_text('timeout\n' + partial(exc.stderr))
        raise
    path.write_text(proc.stdout)
    path.with_suffix('.status').write_text(f'returncode={proc.returncode}\n{proc.stderr}')
    require(proc.returncode == 0 and not proc.stderr.strip(), 'kernel journal unavailable for GPU fault check')
    # Driver queue messages do not always include an amdgpu/kfd prefix.
    queue_fault = re.compile(r'cp queue(?: pipe \d+ queue \d+)? preemption (?:failed|time out)|'
                             r'pasid 0x[0-9a-f]+ destroy queue \d+ failed|cp hqd dequeue request time out|'
                             r'freeing queue vital buffer .*queue evicted|failed to evict queues of process pid|'
                             r'resetting wave fronts \(cpsch\)', re.I)
    lines = [ln for ln in proc.stdout.splitlines() if re.search(r'amdgpu|kfd|drm', ln, re.I) or queue_fault.search(ln)]

    driver_fault = re.compile(
        r'page fault|VM_L2_PROTECTION_FAULT_STATUS|GPU reset begin|queue preemption failed|'
        r'unsuccessful queues preemption|failed to (?:evict|restore) process queues|'
        r'failed to restore queues of process pid|failed to quiesce KFD|ring \S+ timeout|'
        r'starting \S+ ring reset|ring \S+ reset failed|queue hung|dequeue request failed|'
        r'GPU reset\(\d+\) failed|ASIC reset failed|GPU reset end with ret|VRAM is lost|'
        r'poison is consumed|uncorrectable hardware errors detected', re.I)
    return any(queue_fault.search(ln) or driver_fault.search(ln) for ln in lines)


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop(proc, prefix, reason):
    """Signal first; a failed diagnostic write must never strand a running group."""
    interrupted = None
    try:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except KeyboardInterrupt as exc:
            # Delivery was not confirmed. Retry before starting the grace clock.
            interrupted = exc
            os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    _drain_group(proc, prefix, reason, time.monotonic())
    if interrupted is not None:
        setattr(interrupted, '_vj_drain_completed', True)
        raise interrupted


def _drain_group(proc, prefix, reason, started):
    stamp = time.strftime('%Y-%m-%dT%H:%M:%S')
    end = started + DRAIN_SECONDS
    failure = None
    while True:
        try:
            if time.monotonic() >= end:
                break
            if proc.poll() is not None and not group_alive(proc.pid):
                break
        except (Exception, KeyboardInterrupt) as exc:
            failure = failure or exc
        try:
            time.sleep(0.1)
        except (Exception, KeyboardInterrupt) as exc:
            failure = failure or exc
    escalate = True
    try:
        escalate = proc.poll() is None or group_alive(proc.pid)
    except (Exception, KeyboardInterrupt) as exc:
        failure = failure or exc
    try:
        if escalate:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait(timeout=5)
    finally:
        try:
            with prefix.with_suffix('.stop').open('a') as log:
                log.write(f'{stamp} mono={started:.3f} stopping pid {proc.pid}: {reason}\n')
                if escalate:
                    log.write(f'Group exit unconfirmed after {DRAIN_SECONDS} s; SIGKILL requested\n')
        except (OSError, KeyboardInterrupt) as exc:
            failure = failure or exc
    if failure is not None:
        # A deferred probe/log error must not trigger a second escalation after reap.
        setattr(failure, '_vj_drain_completed', True)
        raise failure


def unfinished_batches(path):
    """Per rank: the dispatches (E records) submitted after the last completed batch (C upto_seq) -- the kernels in
    flight when the arm died."""
    last_c, pending = {}, {}
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return ''
    for line in lines:  # the last line can be cut off by a kill: skip anything malformed
        kind, _, rest = line.partition(' ')
        fields = dict(f.split('=', 1) for f in rest.split() if '=' in f)
        rank = fields.get('rank')
        try:
            if kind == 'C':
                last_c[rank] = int(fields['upto_seq'])
                pending[rank] = [p for p in pending.get(rank, []) if p[0] > last_c[rank]]
            elif kind == 'E':
                pending.setdefault(rank, []).append((int(fields['seq']), line))
        except (KeyError, ValueError):
            continue
    out = []
    for rank in sorted(pending, key=str):
        rows = pending[rank]
        out.append(f'rank {rank}: last completed seq {last_c.get(rank)}; {len(rows)} dispatches after it')
        out.extend('  ' + line for _, line in rows[-12:])
    return '\n'.join(out) + '\n'


_pending_stop = None
_supervision = ()


def process_link(pid):
    # /proc stat field 2 can contain spaces and closing parentheses.
    fields = Path(f'/proc/{pid}/stat').read_bytes().rsplit(b') ', 1)[-1].split()
    require(len(fields) >= 20 and fields[0] not in (b'Z', b'X', b'x'), 'supervisor unavailable')
    return int(fields[1]), int(fields[19])


def supervisor_identity():
    pid = os.getpid()
    return [pid, process_link(pid)[1]]


def supervisor_chain(identity):
    require(isinstance(identity, list) and len(identity) == 2 and
            all(type(v) is int and v > 0 for v in identity), 'missing or invalid supervisor identity')
    pid, sid = os.getpid(), os.getsid(0)
    chain = []
    for _ in range(9):  # include the in-lease subreaper
        require(pid > 1, 'worker lost its parent')
        parent, started = process_link(pid)
        chain.append((pid, parent, started))
        if pid == identity[0]:
            require(started == identity[1] and sid in [x[0] for x in chain[1:-2]], 'invalid lease ancestry')
            return tuple(chain)
        pid = parent
    raise Reject(ENV_BLOCKER, 'supervisor not found')


@contextmanager
def deferred_stop():
    """Worker main thread only. Never unwind Popen or cleanup from a signal handler."""
    global _pending_stop, _supervision
    prior_chain = _supervision
    previous = _pending_stop
    _pending_stop = None
    saved = {}

    def note(signum, frame):
        global _pending_stop
        if _pending_stop is None:
            _pending_stop = signum

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            saved[sig] = signal.getsignal(sig)
            signal.signal(sig, note)
        yield
    finally:
        for sig, handler in saved.items():
            if handler is not None:
                signal.signal(sig, handler)
        _pending_stop = previous
        _supervision = prior_chain


def stop_checkpoint(where):
    for pid, parent, started in _supervision:
        require(process_link(pid) == (parent, started), f'lease ancestry changed {where}')
    if _pending_stop is not None:
        raise KeyboardInterrupt(f'{signal.Signals(_pending_stop).name} {where}')


def monitored(cmd, env, prefix, health, deadline):
    health.check()
    # Keep one lower bound across the window, including cooldown gaps between arms.
    since = getattr(health, 'journal_since', None) or journal_now()
    evicted = None
    primary = None
    residual = False
    dispatch_log = prefix.with_suffix('.dispatch.log')
    env = dict(env, VEGAJET_DISPATCH_LOG=str(dispatch_log))
    with prefix.with_suffix('.stdout').open('wb') as stdout, prefix.with_suffix('.stderr').open('wb') as stderr:
        try:
            require(not kfd_clients_present(), 'other KFD processes present before launch')
        except OSError as exc:
            raise Reject(ENV_BLOCKER, f'KFD process check unavailable: {exc}') from exc
        # A previous arm's teardown can consume the remaining work window.
        require(time.monotonic() < deadline, 'rig window deadline passed before launch')
        stop_checkpoint('before launch')
        proc = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        reason = 'interrupted'
        try:
            stop_checkpoint('after launch')
            while proc.poll() is None:
                stop_checkpoint('in window')
                reason = 'rig window timed out'
                require(time.monotonic() < deadline, reason)
                reason = 'GPU health check failed'
                health.check()
                sample = kfd_evicted_ms(proc.pid)
                evicted = sample if sample is not None else evicted
                time.sleep(0.1)
            health.check()
        except BaseException as exc:
            primary = exc
            reason = f'{reason}: {exc}' if str(exc) else reason
            raise
        finally:
            errors = []
            try:
                running = proc.poll() is None
                residual = not running and group_alive(proc.pid)
            except (Exception, KeyboardInterrupt) as exc:
                errors.append(f'process group status unavailable: {exc}')
                running = True  # Unknown is not proof of exit. Use the normal graceful stop path.
            if running or residual:
                drain_start = None
                try:
                    drain_start = time.monotonic()
                    stop(proc, prefix, reason if running else f'{reason}: leader exited, group still alive')
                except (Exception, KeyboardInterrupt) as exc:
                    errors.append(f'process group cleanup failed; inspect remaining processes: {exc}')
                    if not getattr(exc, '_vj_drain_completed', False):
                        try:
                            if drain_start is None:
                                stop(proc, prefix, reason)
                            else:
                                _drain_group(proc, prefix, reason, drain_start)
                        except (Exception, KeyboardInterrupt) as fallback:
                            errors.append(f'fallback cleanup failed: {fallback}')
                try:
                    if group_alive(proc.pid):
                        errors.append('process group still alive after cleanup')
                except (Exception, KeyboardInterrupt) as exc:
                    errors.append(f'process group exit unverified: {exc}')
            if residual:
                errors.append('leader exited but its process group still had live members')
            try:
                fault = kernel_log(since, prefix.with_suffix('.kernel.log'))
                if fault:
                    errors.append('GPU fault in kernel journal; stop and inspect the rig')
            except (Exception, KeyboardInterrupt) as exc:
                errors.append(f'GPU fault check unavailable: {exc}')
                fault = False
            try:
                elapsed = wait_kfd_release(proc.pid)
                prefix.with_suffix('.teardown.log').write_text(f'KFD release wait: {elapsed:.3f} s\n')
            except (Exception, KeyboardInterrupt) as exc:
                errors.append(f'KFD teardown unverified: {exc}')
            if not fault:
                try:
                    # Allow journal delivery after process removal, even on a failed arm.
                    time.sleep(0.25)
                    if kernel_log(since, prefix.with_suffix('.settled.kernel.log')):
                        errors.append('GPU fault in kernel journal; stop and inspect the rig')
                except (Exception, KeyboardInterrupt) as exc:
                    errors.append(f'GPU settled fault check unavailable: {exc}')
            try:
                if evicted:
                    with prefix.with_suffix('.stderr').open('a') as err:
                        err.write(f'[vj_judge_rig] KFD queue evictions (CWSR) during this arm: {evicted} ms\n')
            except (OSError, KeyboardInterrupt) as exc:
                errors.append(f'eviction diagnostic append failed: {exc}')
            try:
                with prefix.with_suffix('.stderr').open('rb') as diagnostics:
                    if any(re.search(rb'\bQUARANTINE\b', line) for line in diagnostics):
                        errors.append('KFD QUARANTINE reported; stop and inspect the rig')
            except (OSError, KeyboardInterrupt) as exc:
                errors.append(f'GPU teardown diagnostics unavailable: {exc}')
            if proc.returncode == 0 and primary is None and not errors:
                try:
                    dispatch_log.unlink(missing_ok=True)
                except (OSError, KeyboardInterrupt) as exc:
                    errors.append(f'dispatch log cleanup failed: {exc}')
            if proc.returncode != 0 or primary is not None or errors:
                try:
                    prefix.with_suffix('.inflight.txt').write_text(unfinished_batches(dispatch_log))
                except (Exception, KeyboardInterrupt) as exc:
                    errors.append(f'failure evidence not written: {exc}')
            if errors:
                try:
                    prefix.with_suffix('.cleanup.log').write_text('\n'.join(errors) + '\n')
                except (OSError, KeyboardInterrupt) as exc:
                    errors.append(f'cleanup evidence unavailable: {exc}')
                if primary is None:
                    raise Reject(ENV_BLOCKER, '; '.join(errors))
                if hasattr(primary, 'add_note'):
                    primary.add_note('; '.join(errors))
    stop_checkpoint('during teardown')
    return proc.returncode, prefix.with_suffix('.stderr').read_text(errors='replace')


def check_certification(ctx):
    if getattr(ctx.args, 'certify_only', False):
        require(ctx.args.tier == 3 and not ctx.args.promotion and not ctx.args.warm_hsaco and not ctx.changed
                and ctx.fields['candidate_sha'] == ctx.fields['parent_sha'],
                '--certify-only requires identical clean revisions, cold Tier 3 and no promotion')


def token_delta(expected, actual) -> dict | None:
    for i in range(max(len(expected), len(actual))):
        a = expected[i] if i < len(expected) else None
        b = actual[i] if i < len(actual) else None
        if a != b:
            return dict(index=i, expected=a, actual=b)
    return None


TRACE = re.compile(r'^\[vj-parity\] (\d+) (\d+) (\d+) (-?\d+) (\S+) (\d+) ([0-9a-f]+)$', re.MULTILINE)


def trace_delta(base, candidate):
    a, b = TRACE.findall(base), TRACE.findall(candidate)
    require(a and b, 'one-step parity trace unavailable')
    delta = token_delta(a, b)
    if not delta:
        return None
    step, launch, rank, layer, kernel, _, _ = (a if delta['index'] < len(a) else b)[delta['index']]
    return dict(position=int(step), launch=int(launch), rank=int(rank), layer=int(layer), kernel=kernel,
                expected=delta['expected'], actual=delta['actual'])


def trace_window(spec, output, env, health, deadline):
    # Never include serialized tracing in a timing sample. Replay just through the first different token.
    index = spec['trace_index']
    require(0 <= index < min(48, spec['tokens']), 'invalid trace token')
    traces = []
    for arm in spec['arms'][:2]:
        cmd = [arm['bin'], 'run', '--universal', '--raw', '--model', spec['model'], '--tp', str(spec['tp']),
               '--prompt', spec['prompt'], '-n', str(index + 1), '--hsaco-dir', arm['hsaco'],
               '--sweep', '1', '--sweep-token-ids']
        rc, stderr = monitored(cmd, dict(env, VJ_PARITY_TRACE='1', VJ_PARITY_INDEX=str(index)),
                               output / (arm['name'] + '-trace'), health, deadline)
        require(rc == 0, 'parity trace replay failed')
        traces.append(stderr)
    spec['first_diverging_launch'] = trace_delta(*traces)
    spec['mode'] = 'trace'
    return []


def parity_tokens(stderr, samples, count, failure):
    rows = re.findall(r'^\[vegajet\] sweep token IDs (\d+):((?: [0-9]+)*)$', stderr, re.MULTILINE)
    require([int(idx) for idx, _ in rows] == list(range(samples)),
            'missing timed token IDs (the production binary must support --sweep-token-ids)', failure)
    ids = [[int(token) for token in line.split()] for _, line in rows]
    require(count > 0 and all(len(row) == count for row in ids), 'timed token counts do not match exact IDs', failure)
    require(all(row == ids[0] for row in ids), 'timed greedy token IDs diverged within one arm', failure)
    return ids[0]


# Timed arms run short bursts with idle gaps instead of one continuous soak: a long uninterrupted decode at full power
# pushes a marginal card into a sustained-load clock collapse (2026-12-11: 4 x 129 tokens, ~48 s at full load, pinned
# card 48 at 923 / 350 MHz and the host guard killed the run). Spec judge.tokens sets the burst length.
SWEEP_RUNS = 3              # run 0 warms, runs 1..2 are timed (median)
SWEEP_COOLDOWN_MS = 10000   # idle between runs inside one process (outside every timer)
ARM_COOLDOWN_S = 20         # idle between arms (and before the first timed arm's load)


WARM_REFUSED = 5            # `run --universal --warm-arms` exit code: the code swap needs a cold reload
WARM_ARM = re.compile(r'^\[vegajet\] warm arm (\d+): .*$', re.MULTILINE)


def production_targets(build: Path):
    """The production binary plus every gated code object it may open at runtime. The hsaco_* targets are not
    dependencies of `vegajet` (they are found by directory at runtime), so a fresh build of `vegajet` alone lacks
    e.g. vj_vm_moe_iq.hsaco and the engine refuses to attach."""
    out = run_process(['ninja', '-C', str(build), '-t', 'targets', 'all'], capture_output=True, text=True)
    require(out.returncode == 0, f'ninja -t targets failed in {build}')
    names = {line.split(':', 1)[0] for line in out.stdout.splitlines()}
    return ['vegajet', *sorted(name for name in names if re.fullmatch(r'hsaco_[A-Za-z0-9_]+', name))]


def host_inputs(build: Path):
    """Every source and header the production host binary is compiled from (absolute paths): the binary's ninja
    inputs plus the compiler-recorded header deps of its objects."""
    def tool(*args):
        out = run_process(['ninja', '-C', str(build), '-t', *args], capture_output=True, text=True)
        require(out.returncode == 0, f'ninja -t {args[0]} failed in {build}')
        return out.stdout
    inputs = tool('inputs', 'vegajet').split()
    objects = [path for path in inputs if path.endswith('.o')]
    deps = [line.strip() for line in tool('deps', *objects).splitlines() if line.startswith(' ')] if objects else []
    return {os.path.normpath(build / path) for path in inputs + deps if not path.endswith(('.o', '.a', '.so'))}


def warm_ineligible(root: Path, build: Path, parent: str):
    """None when the candidate differs from its parent only in device code (code objects can be hot-swapped under
    resident weights); otherwise the reason a cold reload per arm is required."""
    changed = sorted(changed_paths(root, parent))  # Include staged, unstaged and untracked host inputs.
    build_files = [name for name in changed if name == 'CMakeLists.txt' or name.startswith('cmake/')
                   or name.endswith('.cmake')]
    if build_files:
        return 'build configuration changed: ' + ', '.join(build_files[:3])
    host = host_inputs(build)
    hits = [name for name in changed if os.path.normpath(root / name) in host]
    if hits:
        return 'host code changed: ' + ', '.join(hits[:3])
    return None


def arm_results(stderr, samples, timed, names, reference=None):
    """Per-arm (ms, tokens) from one warm process: its stderr is split at the 'warm arm K' markers."""
    marks = list(WARM_ARM.finditer(stderr))
    require([int(m.group(1)) for m in marks] == list(range(len(names))), 'warm sweep output is missing arm markers')
    results = []
    for idx, mark in enumerate(marks):
        chunk = stderr[mark.end():marks[idx + 1].start() if idx + 1 < len(marks) else len(stderr)]
        status = PARITY_FAIL if names[idx] == 'candidate' else ENV_BLOCKER
        try:
            ms, count = parse_sweep(chunk, repetitions=samples - 1)
        except ValueError as exc:
            raise Reject(status, f'{names[idx]}: {exc}') from exc
        tokens = parity_tokens(chunk, samples, count, status)
        reference = tokens if reference is None else reference
        require(tokens == reference, f'{names[idx]} timed token IDs differ from baseline', status)
        results.append(ms if timed else None)
    return results


def run_warm(spec, output, env, health, deadline):
    """All arms in one process: weights load once, device code is swapped before each arm. None = refused."""
    warm = spec['warm']
    samples = SWEEP_RUNS
    cmd = [warm['bin'], 'run', '--universal', '--raw', '--model', spec['model'], '--tp', str(spec['tp']),
           '--prompt', spec['prompt'], '-n', str(spec['tokens']), '--hsaco-dir', spec['arms'][0]['hsaco'],
           '--sweep', str(samples), '--sweep-token-ids', '--sweep-cooldown-ms', str(SWEEP_COOLDOWN_MS),
           '--warm-arms', ','.join(arm['hsaco'] for arm in spec['arms']),
           '--warm-arm-cooldown-ms', str(ARM_COOLDOWN_S * 1000)]
    rc, stderr = monitored(cmd, env, output / 'warm-sweep', health, deadline)
    if rc == WARM_REFUSED:
        reason = re.search(r'warm swap refused: (.*)', stderr)
        print(f'warm Tier 3 refused ({reason.group(1) if reason else "no reason"}); cold reload per arm', flush=True)
        return None
    names = [arm['name'] for arm in spec['arms']]
    reached = len(WARM_ARM.findall(stderr))
    failing = names[max(reached - 1, 0)] if reached else names[0]
    require(rc == 0, f'{failing} production sweep exited {rc} (warm); see run logs',
            PARITY_FAIL if failing == 'candidate' else ENV_BLOCKER)
    return arm_results(stderr, samples, True, names)


def tier3_result(window, warm, timed=True):
    """Run the rig window; a WARM window is only a screen. The swap guard sees kernel names, not what a kernel writes,
    so anything a warm window could promote or blame on the candidate is re-measured cold (fresh model load per arm):
    a warm win, and a warm parity failure. Only a warm LOSS stands, as a screen verdict (it can cost a retry, never a
    wrong promotion or a wrong parity verdict). Callers that need cold evidence for every verdict leave --warm-hsaco
    off, which is the default."""
    result = window(warm)
    if result.get('mode') != 'warm':
        return result
    if result['status'] == PARITY_FAIL:
        print('warm Tier 3 parity failure: re-checking in a cold window before it counts', flush=True)
        return window(None)
    if result['status'] != 0 or not timed:
        return result
    before, candidate_ms, after = result['metrics']
    print(f'base/candidate/base: {before:.4f} / {candidate_ms:.4f} / {after:.4f} ms/emitted token', flush=True)
    if compare_arms(before, candidate_ms, after):
        print('warm Tier 3 win: confirming with a cold window before it can promote', flush=True)
        return window(None)
    print('warm Tier 3 loss stands as a screen verdict (no cold re-check)', flush=True)
    return result


def run_window(spec, output):
    deadline = worker_deadline(spec['timeout'], spec.get('lease_deadline'))
    health = Health()
    bind_journal(health, spec)
    if 'journal_since' in spec:
        check_journal(health.journal_since, output / 'preflight.kernel.log')
    require(time.monotonic() < deadline, 'rig window expired during preflight')
    require(spec['tp'] <= len(health.cards), 'insufficient verified GPU ranks')
    env = clean_env()
    env.update(VJ_ALLOW_GPU='1', VEGAJET_SPEC_CASCADE='0', VEGAJET_MTP_K='0', VEGAJET_TREE_SPEC='0')
    for key in ('VJ_GPU_DEVICES', 'VEGAJET_CARD_MASK', 'VEGAJET_CONFIG'):
        env.pop(key, None)
    t0 = time.monotonic()
    if spec.get('trace_index') is not None:
        return trace_window(spec, output, env, health, deadline)
    if spec.get('warm') and spec['timed']:
        results = run_warm(spec, output, env, health, deadline)
        if results is not None:
            spec['mode'] = 'warm'
            spec['window_s'] = round(time.monotonic() - t0, 1)
            return results
        for _ in range(ARM_COOLDOWN_S):
            stop_checkpoint('during cooldown')
            require(time.monotonic() < deadline, 'rig window timed out during cooldown')
            health.check()
            time.sleep(1)
    spec['mode'] = 'cold'
    results = []
    reference = None
    for idx, arm in enumerate(spec['arms']):
        if idx and spec['timed']:
            for _ in range(ARM_COOLDOWN_S):
                stop_checkpoint('during cooldown')
                require(time.monotonic() < deadline, 'rig window timed out during cooldown')
                health.check()
                time.sleep(1)
        cmd = [arm['bin'], 'run', '--universal', '--raw', '--model', spec['model'], '--tp', str(spec['tp']),
               '--prompt', spec['prompt'], '-n', str(spec['tokens']), '--hsaco-dir', arm['hsaco']]
        samples = SWEEP_RUNS if spec['timed'] else 1
        burst = ['--sweep-cooldown-ms', str(SWEEP_COOLDOWN_MS)] if samples > 1 else []
        rc, stderr = monitored(cmd + ['--sweep', str(samples), '--sweep-token-ids', *burst], env,
                               output / f'{idx}-sweep', health, deadline)
        status = PARITY_FAIL if arm['name'] == 'candidate' else ENV_BLOCKER
        require(rc == 0, f'{arm["name"]} production sweep exited {rc}; see run logs', status)
        try:
            ms, count = parse_sweep(stderr, repetitions=samples - 1)
        except ValueError as exc:
            raise Reject(status, f'{arm["name"]}: {exc}') from exc
        tokens = parity_tokens(stderr, samples, count, status)
        if reference is None:
            reference = tokens
        mismatch = token_delta(reference, tokens)
        spec.setdefault('parity', []).append(dict(arm=arm['name'], tokens=len(tokens), mismatch=mismatch,
                                                  ms_per_token=ms if spec['timed'] else None))
        require(mismatch is None, f'{arm["name"]} timed token IDs differ from baseline', status)
        results.append(ms if spec['timed'] else None)
    spec['window_s'] = round(time.monotonic() - t0, 1)
    return results


def require_parent_window(spec):
    global _supervision
    require_queue_preflight()
    require(bool(os.environ.get('GPUQ_TOKEN', '').strip()), 'missing gpuq lease token')
    require(isinstance(spec, dict), 'invalid worker configuration')
    require(spec.get('lease_deadline') is not None, 'missing parent lease deadline')
    since = spec.get('journal_since')
    require(isinstance(since, str) and re.fullmatch(r'@[0-9]{1,12}', since), 'missing or invalid parent journal bound')
    _supervision = supervisor_chain(spec.get('supervisor'))
    stop_checkpoint('before health')


@deferred_stop()
def guarded_window(worker, config: Path):
    """Dedicated Linux queue command. Keep the lease while detached orphans drain."""
    import ctypes
    try:
        # PR_SET_CHILD_SUBREAPER: adoption also works across setsid(). Set this
        # before fork, not after the worker has had a chance to launch a client.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'cannot supervise rig descendants')
        stop_checkpoint('before worker fork')
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
    except (OSError, KeyboardInterrupt) as exc:
        print(f'rig supervisor refused startup: {exc}', file=sys.stderr)
        return ENV_BLOCKER
    if pid == 0:
        code = ENV_BLOCKER
        try:
            code = worker(config)
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException as exc:
            code = ENV_BLOCKER
            print(f'rig worker exception: {exc}', file=sys.stderr, flush=True)
        finally:
            os._exit(code if type(code) is int and 0 <= code <= 255 else ENV_BLOCKER)

    # No unrelated children in this dedicated CLI process. Do not reap the
    # worker until its status is available: the PID cannot be reused meanwhile.
    sent = False
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if _pending_stop is not None and not sent:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            sent = True
        time.sleep(0.05)
    rc = os.waitstatus_to_exitcode(status)
    orphaned = False
    drain_at = time.monotonic() + 0.5
    notified = set()
    children = Path(f'/proc/self/task/{os.getpid()}/children')
    while True:
        try:
            reaped, _ = os.waitpid(-1, os.WNOHANG)
            orphaned = True
        except ChildProcessError:
            break
        if reaped:
            notified.discard(reaped)
            continue
        if time.monotonic() >= drain_at:
            # Only direct adopted children; no group broadcast or hard kill.
            # This single-threaded parent cannot recycle a PID until it reaps it.
            try:
                for child in map(int, children.read_text().split()):
                    if child not in notified:
                        os.kill(child, signal.SIGINT)
                        notified.add(child)
            except (OSError, ValueError):
                pass  # Keep ownership even if procfs is temporarily unavailable.
        time.sleep(0.05)
    try:
        wait_kfd_release(pid)
    except (Reject, OSError) as exc:
        print(f'rig supervisor: idle state unverified: {exc}', file=sys.stderr)
        return ENV_BLOCKER
    if orphaned or rc < 0 or _pending_stop is not None:
        print(f'rig supervisor: worker rc={rc}, adopted descendants={orphaned}', file=sys.stderr)
        return ENV_BLOCKER
    return rc


@deferred_stop()
def worker_main(config: Path):
    spec = {}
    result = {}
    try:
        spec = json.loads(config.read_text())
        require_parent_window(spec)
        result['metrics'] = run_window(spec, config.parent)
        stop_checkpoint('before worker result')
        result.update(status=0, mode=spec.get('mode'), window_s=spec.get('window_s'))
    except (Exception, KeyboardInterrupt) as exc:  # an unlisted error must still leave a failing result
        result.update(status=exc.status if isinstance(exc, Reject) else ENV_BLOCKER,
                      reason='; '.join([str(exc) or type(exc).__name__ or 'rig window interrupted',
                                        *getattr(exc, '__notes__', ())]))
    if isinstance(spec, dict):
        for key in ('mode', 'parity', 'first_diverging_launch'):
            if key in spec:
                result[key] = spec[key]
    (config.parent / 'result.json').write_text(json.dumps(result))
    return result['status']


@deferred_stop()
def operator_worker(config: Path):
    try:
        spec = json.loads(config.read_text())
        require_parent_window(spec)
        deadline = worker_deadline(spec['timeout'], spec['lease_deadline'])
        health = Health()
        bind_journal(health, spec)
        check_journal(health.journal_since, config.with_suffix('.preflight.kernel.log'))
        require(time.monotonic() < deadline, 'operator window expired during preflight')
        # X-Ray supplies its own validated capture settings, including the output path.
        env = dict(os.environ if spec.get('xray') else clean_env(), VJ_ALLOW_GPU='1')
        env.pop('VJ_ALLOW_SPILLS', None)
        env.pop('VEGAJET_QUEUE_USERPTR', None)
        env.pop('VJ_GPU_DEVICES', None)
        rc, stderr = monitored(spec['cmd'], env, config, health, deadline)
        print(config.with_suffix('.stdout').read_text(errors='replace'), end='')
        print(stderr, file=sys.stderr, end='')
        stop_checkpoint('before operator result')
        return rc
    except (Reject, ValueError, KeyError, OSError, KeyboardInterrupt) as exc:
        print(f'operator rig: {str(exc) or "interrupted"}', file=sys.stderr)
        for note in getattr(exc, '__notes__', ()):
            print(note, file=sys.stderr)
        return ENV_BLOCKER


def build_signature(cache):
    paths = {'CMAKE_CXX_COMPILER', 'CMAKE_C_COMPILER', 'CMAKE_TOOLCHAIN_FILE', 'VEGAJET_ROCM_PATH',
             'VEGAJET_HIPCC', 'VEGAJET_OFFLOAD_BUNDLER', 'VEGAJET_LLVM_OBJDUMP'}
    ignored = {'VEGAJET_HSACO_DIR', 'VEGAJET_GIT_COMMIT', 'VEGAJET_PYTHON3', 'VEGAJET_CCACHE',
               'VEGAJET_ENABLE_PACKAGING', 'VEGAJET_REMOTE_WERROR'}
    return {key: str(Path(value).resolve()) if key in paths and value else value for key, value in cache.items()
            if key in paths or key == 'CMAKE_BUILD_TYPE' or re.match(r'CMAKE_.*_FLAGS(?:_|$)', key)
            or key.startswith('VEGAJET_') and key not in ignored and not key.endswith('-STRINGS')}


def finish_window(rc, output, since):
    """Parent side, after gpuq returned: the lease is already released, so only fail closed. A worker that failed or
    vanished (SIGKILL, crash) cannot clean up after itself, and a reported success is worthless while any KFD client
    is registered or the idle state cannot be read. Nothing here signals or touches a process."""
    check_journal(since, output / 'final.kernel.log')
    result_path = output / 'result.json'
    try:
        clients = kfd_clients_present()
    except OSError as exc:
        raise Reject(ENV_BLOCKER, f'rig worker exit rc={rc}: KFD idle state unverifiable ({exc}); '
                                  'lease already released, inspect the rig before any further GPU work') from exc
    if clients:
        raise Reject(ENV_BLOCKER, f'rig worker exit rc={rc}: KFD clients still registered after lease release; '
                                  'a worker descendant may be alive, inspect the rig before any further GPU work')
    require(result_path.is_file(), f'rig queue/supervisor did not complete (rc={rc})')
    result = json.loads(result_path.read_text())
    require(result.get('status') != 0 or rc == 0, f'rig worker reported success but exited rc={rc}')
    result['_rc'] = rc
    return result


def evaluate(ctx, timed=True):
    args, root = ctx.args, ctx.root
    require(args.baseline_build and args.model and args.prompt,
            'rig/parity requires --baseline-build, --model and --prompt')
    require(1 <= args.tp <= 8 and 2 <= args.tokens <= 4096 and args.rig_timeout > 0,
            'invalid TP, token count or rig timeout')
    require(not timed or args.tokens <= 48, 'timed Tier 3 bursts cannot exceed 48 tokens')
    model = under(root, args.model)
    require(model.is_file(), f'model file is missing: {model}')
    candidate = under(root, args.isa_build)
    baseline = under(root, args.baseline_build)
    require(candidate != baseline, 'baseline and candidate must use distinct builds')
    if args.baseline_repo is not None:
        base_root = under(root, args.baseline_repo)
    else:
        base_cache = read_cache(baseline)
        base_root = Path(base_cache.get('CMAKE_HOME_DIRECTORY', '')).resolve()
    require(base_root != root and git(base_root, 'rev-parse', 'HEAD') == ctx.fields['parent_sha']
            and not git(base_root, 'status', '--porcelain', '--untracked-files=normal'),
            'baseline source must be a separate clean checkout at --parent-sha')
    arms = []
    help_text = []
    previous = None
    for name, checkout, build in [('base', base_root, baseline), ('candidate', root, candidate)]:
        cache = configured(checkout, build, cpu=False, configure=args.configure and (name == 'candidate' or args.baseline_repo is not None))
        signature = build_signature(cache)
        if previous is not None:
            mismatches = sorted(key for key in previous.keys() | signature.keys()
                                if previous.get(key) != signature.get(key))
            require(not mismatches, 'baseline and candidate build settings differ: ' + ', '.join(mismatches))
        previous = signature
        ninja(checkout, build, args.jobs, *production_targets(build))
        binary = build / 'vegajet'
        hsaco = under(build, cache.get('VEGAJET_HSACO_DIR', 'hsaco'))
        require(binary.is_file() and hsaco.is_dir(), f'{name} production artifacts are missing')
        help_out = run_process([str(binary), 'run', '--universal', '--help'], cwd=checkout,
                               env=clean_env(), capture_output=True, text=True)
        require(help_out.returncode == 0 and '--sweep-token-ids' in help_out.stdout,
                f'{name} binary lacks exact timed token IDs; build from the revision with the sweep reporting support')
        require(not timed or '--sweep-cooldown-ms' in help_out.stdout,
                f'{name} binary lacks --sweep-cooldown-ms; build both arms from a revision with bounded sweep bursts')
        arms.append(dict(name=name, bin=str(binary), hsaco=str(hsaco)))
        help_text.append(help_out.stdout)
    warm = None
    if timed and getattr(args, 'warm_hsaco', False):
        reason = warm_ineligible(root, candidate, ctx.fields['parent_sha'])
        if reason is None and '--warm-arms' not in help_text[0]:
            reason = 'the baseline binary lacks --warm-arms'
        if reason is None:
            warm = dict(bin=arms[0]['bin'])
            print('Tier 3 mode: warm (one load; device code swapped base -> candidate -> base)', flush=True)
        else:
            print(f'Tier 3 mode: cold ({reason})', flush=True)
    if timed:
        arms.append(dict(arms[0], name='base-after'))
    require(arms[0]['hsaco'] != arms[1]['hsaco'], 'baseline and candidate must not share HSACO artifacts')
    health = Health()
    require(args.tp <= len(health.cards), 'insufficient verified GPU ranks')
    runs = under(root, args.state_dir).parent / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    since = bind_journal(health, {}, runs)
    timeout = lease_seconds(args.rig_timeout)

    def window(warm_spec, trace_index=None):
        window_timeout = lease_seconds(timeout)
        worker_deadline(window_timeout)  # Reject insufficient wall budget before requesting a lease.
        output = Path(tempfile.mkdtemp(prefix='rig-', dir=runs))
        config = output / 'config.json'
        config.write_text(json.dumps(dict(arms=arms, tp=args.tp, tokens=args.tokens, prompt=args.prompt,
                                          model=str(model), timeout=window_timeout, timed=timed,
                                          warm=warm_spec, trace_index=trace_index, journal_since=since,
                                          supervisor=supervisor_identity(), lease_deadline=time.monotonic() + window_timeout)))
        print(f'Rig artifacts: {output}', flush=True)
        command = queue_command(ROOT, window_timeout, [sys.executable, str(ROOT / 'tools/vj_judge.py'),
                                                        '--_rig-window', str(config)])
        proc = subprocess.run(command, cwd=root, env=dict(clean_env(), RIG_N_CARDS=str(len(health.cards)),
                                                           RIG_RESULTS=str(runs)), check=False)
        result = finish_window(proc.returncode, output, since)
        ctx.feedback.setdefault('rig', {}).setdefault('windows', []).append(result)
        if result.get('mode'):
            print(f'Tier 3 window: {result["mode"]}, {result.get("window_s")} s on the rig', flush=True)
        return result

    result = tier3_result(window, warm, timed)
    evidence = ctx.feedback['rig']
    evidence['parity_ok'] = result['status'] == 0 and result['_rc'] == 0
    if result['status'] == PARITY_FAIL:
        ctx.fields['parity_ok'] = 0
        mismatch = next((row['mismatch'] for row in result.get('parity', []) if row['mismatch']), None)
        if mismatch and os.environ.get('VJ_PARITY_TRACE') == '1':
            trace = window(None, mismatch['index'])
            require(trace['status'] == 0 and trace['_rc'] == 0, trace.get('reason', 'trace failed'))
            evidence['first_diverging_launch'] = trace['first_diverging_launch']
    require(result['status'] == 0, result.get('reason', 'rig failure'), result['status'])
    require(result['_rc'] == 0, f'rig supervisor exited {result["_rc"]}')
    ctx.fields['parity_ok'] = 1
    if timed:
        before, candidate_ms, after = result['metrics']
        if result.get('mode') != 'warm':
            print(f'base/candidate/base ({result.get("mode", "cold")}): {before:.4f} / {candidate_ms:.4f} / {after:.4f} ms/emitted token')
        ctx.fields['metric_ms'] = candidate_ms
        if getattr(args, 'certify_only', False):
            check_certification(ctx)
            require(result.get('mode') == 'cold', 'certification requires a cold run')
            evidence['certification'] = 'same-revision cold parity, not a promotion'
        else:
            require(compare_arms(before, candidate_ms, after), 'candidate did not beat both baselines by >1.0%', NO_SPEEDUP)
