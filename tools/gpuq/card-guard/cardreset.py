#!/usr/bin/python3 -I
"""gpuq-card-reset [--dry-run | --status]: bring a hung MI50 back without restarting the PC (order of the owner, 2026-12-25). Root.
Started by itself (gpuq-card-reset.path) when the card fault guard notes a hang; an agent may also call it. It asks nobody.
Why one card at a time, on idle cards: of 79 full resets in December 51 ran alone (43 worked, 6 failed, 2 froze the PC) and 28 beside
another reset (14 worked, 6 failed, 8 froze the PC). gpuq_noreset stays on: it stops the driver's own resets, which hit several cards at
once and in the middle of work; this tool uses the driver's manual path for a single card.
Steps: read the hung card from the kernel log > wait until no card program runs > check limits > sync > reset > compare with the settings
before > clear the note > run a known exact test on that card. Any failure leaves card jobs stopped; then only a restart of the PC helps."""
import fcntl, glob, json, os, re, subprocess, sys, time
from pathlib import Path
DIR, OWNER = Path('/var/lib/gpuq-faults'), 'user'
CARDS = {b: i for i, b in enumerate(os.environ.get('GPUQ_BDFS', '<pci-0c>,<pci-45>,<pci-48>').split(','))}  # your PCI addresses, in card order
LOG, TEST, FG = DIR/'resets.log', '/srv/dev-bulk/gpuq-cardtest', '/usr/local/libexec/gpuq/faultguard.py'
MAX_CARD_HOUR, MAX_DAY, WAIT_IDLE = 2, 6, 660
def say(*x): print(*x, flush=True)
def boot(): return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def noted():
    try: return json.loads((DIR/'hang.json').read_text()).get('boot') == boot()
    except (OSError, ValueError): return False
def kernel(since=None):
    return subprocess.run(['journalctl', '-k', '-b', '--no-pager', '-o', 'short-unix'] + (['--since', f'@{since:.0f}'] if since else []),
                          capture_output=True, text=True).stdout.splitlines()
def scan(lines):
    """(cards that hang now, cards that hung and were reset since). A failed preemption alone is no hang: the driver often resets just the queue."""
    pend, hung, back = set(), set(), set()
    for l in lines:
        if 'gpuq_noreset: FULL CARD RESET BLOCKED' in l: hung |= pend; back -= pend; pend = set(); continue
        m = re.search(r'amdgpu (0000:\w\w:00\.0): (.*)', l)
        if not m or m[1] not in CARDS: continue
        c, t = m[1], m[2]
        if 'Queue preemption failed' in t: pend.add(c)
        elif re.search(r'queue id .* is reset|Queues reset on process', t): pend.discard(c)
        elif re.search(r'GPU reset\(\d+\) succeeded', t): back |= {c} & hung; hung.discard(c); pend.discard(c)
    return hung, back
def rd(p):
    try: return Path(p).read_text().strip()
    except OSError as e: return f'unreadable: {e.strerror}'
def settings(c):
    d = f'/sys/bus/pci/devices/{c}'; h = (glob.glob(d+'/hwmon/hwmon*') or [''])[0]
    star = lambda f: ' '.join(x.split(': ')[-1] for x in rd(f'{d}/{f}').splitlines() if '*' in x)
    return dict(cap=rd(h+'/power1_cap'), level=rd(d+'/power_dpm_force_performance_level'), sclk=star('pp_dpm_sclk'), mclk=star('pp_dpm_mclk'),
                link=rd(d+'/current_link_speed')+' x'+rd(d+'/current_link_width'), vram=rd(d+'/mem_info_vram_total'))
def health(c, want):
    bad = []; d = f'/sys/bus/pci/devices/{c}'; h = (glob.glob(d+'/hwmon/hwmon*') or [''])[0]; got = settings(c)
    bad += [f'{k}: {got[k]}, expected {v}' for k, v in want.items() if got[k] != v]
    t = rd(h+'/temp2_input')
    if not t.isdigit() or int(t) > 75000: bad.append(f'temperature {t}')
    if not rd(d+'/mem_info_vram_used').isdigit() or int(rd(d+'/mem_info_vram_used')) > 256 << 20: bad.append('card memory not empty')
    ras = rd(d+'/ras/umc_err_count')
    if not re.search(r'ue: 0\b', ras): bad.append(f'memory errors: {ras}')
    return bad
def history():
    try: return [json.loads(l) for l in LOG.read_text().splitlines()]
    except OSError: return []
def note(card, result, **k):
    with open(LOG, 'a') as f: f.write(json.dumps(dict(at=time.time(), time=time.strftime('%F %T'), boot=boot(), card=card, result=result, **k))+'\n'); f.flush(); os.fsync(f.fileno())
    os.chmod(LOG, 0o644)
def refuse(c, h, now):
    if any(x['boot'] == boot() and x['card'] == c and x['result'] in ('failed', 'started', 'test failed') for x in last_per_reset(h)): return 'its last reset in this boot did not succeed'
    n = [x for x in h if x['result'] == 'started' and now-x['at'] < 86400]
    if sum(x['card'] == c and now-x['at'] < 3600 for x in n) >= MAX_CARD_HOUR: return f'already reset {MAX_CARD_HOUR} times within the hour: the cause is still there'
    if len(n) >= MAX_DAY: return f'already {MAX_DAY} resets within 24 hours'
def last_per_reset(h):
    d = {}
    for x in h: d[x['card']] = x
    return list(d.values())
def busy():
    p = os.listdir('/sys/class/kfd/kfd/proc')
    j = subprocess.run(['systemctl', 'list-units', '--plain', '--no-legend', '--state=active,activating,deactivating', 'gpuq-job-*'], capture_output=True, text=True).stdout.split('\n')[:-1]
    return ([f'card program {x}' for x in p] + [x.split()[0][:30] for x in j])
def as_owner(*cmd, t=900):
    try: return subprocess.run(['runuser', '-u', OWNER, '--', *cmd], capture_output=True, text=True, timeout=t, cwd=TEST)
    except subprocess.TimeoutExpired as e: return subprocess.CompletedProcess(cmd, 124, (e.stdout or b'').decode(errors='replace'), 'timeout')
def reset(c):
    t = time.time(); note(c, 'started'); os.sync()
    subprocess.Popen(['cat', f'/sys/kernel/debug/dri/{c}/amdgpu_gpu_recover'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    while time.time()-t < 90:
        time.sleep(.5)
        for l in kernel(t-1):
            m = re.search(rf'amdgpu {re.escape(c)}: (GPU reset\(\d+\) succeeded|GPU reset end with ret.*)', l)
            if m: time.sleep(3); return 'succeeded' in m[1], m[1]
    return False, 'no answer of the driver within 90 s'
def test(c):
    n = CARDS[c]; say(f'card {n}: known exact test')
    if 'HOLD' in as_owner('gpuq', 'status').stdout: say(as_owner('gpuq', 'recover', t=120).stdout[-300:])
    r = as_owner('gpuq', 'run', '--cards', str(n), '--wait', '600', '--max-sec', '60', '--stop-on-disconnect', '--purpose', f'card{n}-test-after-reset',
                 '--desc', 'Known exact test that decides whether a card works again after it was reset alone', '--', f'{TEST}/run.sh')
    o = r.stdout + r.stderr
    if r.returncode == 0 and 'ALL PASS' in o and 'FAIL' not in o: return True, 'ALL PASS'
    return (False if 'peak memory' in o or 'MEASURED' in o or r.returncode == 124 else None), f'rc={r.returncode} '+o[-300:].replace('\n', ' | ')
def stop_again(why):
    tmp = DIR/'.hang.json.reset'; tmp.write_text(json.dumps(dict(boot=boot(), at=time.time(), why=why))+'\n'); os.chmod(tmp, 0o644); os.replace(tmp, DIR/'hang.json')
def main():
    dry = '--dry-run' in sys.argv
    if '--status' in sys.argv:
        h, b = scan(kernel()); say('card jobs', 'STOPPED after a hang' if noted() else 'allowed', '| hung now:', sorted(CARDS[x] for x in h) or 'none', '| hung and reset in this boot:', sorted(CARDS[x] for x in b) or 'none')
        for x in history()[-8:]: say(x['time'], 'card', CARDS.get(x['card']), x['result'], x.get('why', ''))
        return 0
    if os.getuid(): say('needs root: sudo gpuq-card-reset'); return 2
    lock = open('/run/gpuq-card-reset.lock', 'w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: say('already running'); return 0
    if not noted(): say('no card hang is noted, nothing to do'); return 0
    hung, back = scan(kernel())
    if not hung and not back: say('a hang is noted, but the kernel log does not show which card: not guessing'); return 1
    say('hung:', sorted(CARDS[x] for x in hung), 'already reset:', sorted(CARDS[x] for x in back))
    good = [c for c in CARDS if c not in hung | back]; ref = settings(good[0]) if good else None
    want = {c: settings(c) for c in CARDS}
    for c in hung | back:                                   # a hung card may not answer: then the settings of a healthy one count, except for its own link
        if ref: want[c] = {**ref, 'link': want[c]['link'] if 'unreadable' not in want[c]['link'] else ref['link']}
    for c in sorted(hung):
        w = refuse(c, history(), time.time())
        if w: say(f'card {CARDS[c]} is not reset: {w}. The PC needs a restart (agent-reboot).'); return 1
        if any(rd(f) == 'connected' for f in glob.glob(f'/sys/bus/pci/devices/{c}/drm/card*/card*-*/status')): say(f'card {CARDS[c]} drives a monitor: no reset'); return 1
    t0 = time.time()
    while busy() and not dry:
        if time.time()-t0 > WAIT_IDLE: say('cards still in use:', *busy()); return 1
        time.sleep(2)
    if dry: say('dry run. In use:', busy() or 'nothing', '| would reset one after another:', sorted(CARDS[c] for c in hung)); [say(c, health(c, want[c]) or 'healthy') for c in CARDS]; return 0
    for c in sorted(hung):
        say(f'card {CARDS[c]}: reset, alone'); ok, why = reset(c)
        bad = health(c, want[c]) if ok else []
        if not ok or bad: note(c, 'failed', why='; '.join([why]+bad)[:400]); say(f'card {CARDS[c]}: FAILED: {why}', *bad, '\nCard jobs stay stopped. The PC needs a restart (agent-reboot).'); return 1
        note(c, 'reset ok', why=why); time.sleep(10)
    bad = [f'card {CARDS[c]}: {x}' for c in hung | back for x in health(c, want[c])]
    if bad: say('NOT HEALTHY:', *bad); return 1
    say(subprocess.run(['python3', '-I', FG, 'clear', 'hang', '--cause', f'gpuq-card-reset: card(s) {sorted(CARDS[c] for c in hung | back)} reset alone, settings equal to before, exact test follows'], capture_output=True, text=True).stdout.strip())
    for c in sorted(hung | back):
        ok, why = test(c)
        if ok is False: note(c, 'test failed', why=why[-400:]); stop_again(f'card {CARDS[c]} failed the test after its reset'); say(f'card {CARDS[c]}: TEST FAILED, card jobs stopped again: {why}\nThe PC needs a restart (agent-reboot).'); return 1
        note(c, 'works' if ok else 'reset ok, test did not start', why=why[-400:]); say(f'card {CARDS[c]}:', 'works again' if ok else 'reset, but the test could not start: '+why)
    return 0
if __name__ == '__main__': sys.exit(main())
