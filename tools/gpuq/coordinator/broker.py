"""GPUQ system broker. Only the admission envelope enters the privileged process."""
import contextlib
import fcntl
import grp
import json
import os
from pathlib import Path
import pwd
import re
import select
import socket
import socketserver
import sqlite3
import stat
import struct
import subprocess as sp
import sys
import threading
import time
import uuid


# One-card jobs may start ahead of a multi-card job so that two or three of them run side by
# side. Each multi-card job allows this for GROUP_SEC once, counted from the first time, and
# never past its own queue timeout. Jobs that start together get GROUP_START seconds to do so.
# A job never passes an earlier job of its own lane. NO_GROUPING switches it off without a restart.
GROUP_SEC = 120
GROUP_START = 5
NO_GROUPING = '/etc/gpuq/no-grouping'


def lane(job):
    return '-'.join(job.get('purpose','').split('-')[:2])


def may_pass(job, big, now):
    if type(job.get('max_sec')) is not int or type(big.get('wait')) is not int:
        return False
    first = big.get('overtaken_at') or now
    end = now+job['max_sec']
    if end > big['created']+(3600 if big['wait']==-1 else big['wait']):
        return False
    return end <= first+GROUP_SEC or (now <= first+GROUP_START and job['max_sec'] <= GROUP_SEC)


def startable(rows, now, grouping=True):
    """IDs that may start now, and IDs of multi-card jobs held back for them.

    rows: active jobs in queue order with id, mask, state, created and, if known, purpose,
    max_sec, wait and overtaken_at. Pure function; the web page uses it for its estimates.
    """
    busy = 0
    running = 0
    for r in rows:
        if r['state']=='reserved':
            busy |= r['mask']
            if r['mask'].bit_count()==1:
                running |= r['mask']
    plain, group, seen, singles, big, lanes = set(), {}, 0, 0, [], set()
    for r in rows:
        if r['state']!='waiting':
            continue
        mask = r['mask']
        if not mask & (busy|seen):
            plain.add(r['id'])
        if mask.bit_count()>1:
            big.append(r)
        else:
            # Order on each card stays: only its first waiting one-card job can move up.
            passed = [b for b in big if b['mask'] & mask]
            if not mask & (busy|singles) and all(may_pass(r,b,now) for b in passed) and not (passed and lane(r) in lanes):
                group[mask] = (r['id'],[b['id'] for b in passed])
            singles |= mask
        if lane(r) and all(r['id']!=key for key,_ in group.values()):
            lanes.add(lane(r))
        seen |= mask
    held = set()
    together = running
    for mask in group:
        together |= mask
    if grouping and together.bit_count()>1:
        for key,passed in group.values():
            plain.add(key)
            held.update(passed)
        plain -= held
    return plain, held


class Queue:
    def __init__(self, path, restore=None):
        self.restore = restore
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.execute('''CREATE TABLE IF NOT EXISTS jobs(
            id TEXT UNIQUE, uid INTEGER, mask INTEGER CHECK(mask BETWEEN 1 AND 7),
            state TEXT, created INTEGER, changed INTEGER)''')

        self.db.execute("CREATE INDEX IF NOT EXISTS active_jobs ON jobs(state) WHERE state IN ('waiting','reserved')")
        self.db.execute("CREATE TABLE IF NOT EXISTS details(id TEXT PRIMARY KEY, payload TEXT)")
        self.changed = threading.Condition(self.lock)

    def add(self, uid, mask, request=None):
        key = uuid.uuid4().hex
        with self.lock, self.db:
            self.db.execute("INSERT INTO jobs VALUES (?,?,?,'waiting',unixepoch(),unixepoch())", (key, uid, mask))
            if request:
                meta = {k:request[k] for k in ('op','purpose','session','max_sec','loads','campaign','wait','power_cap') if k in request}
                self.db.execute("INSERT INTO details VALUES (?,?)", (key,json.dumps(meta)))
        return key

    def claim(self, key):
        with self.lock, self.db:
            rows = self.rows()
            for r in rows:
                detail = self.db.execute("SELECT payload FROM details WHERE id=?", (r['id'],)).fetchone()
                if detail:
                    r.update({k:v for k,v in json.loads(detail[0]).items() if k in ('purpose','max_sec','wait','overtaken_at')})
            now = int(time.time())
            ready, held = startable(rows, now, not os.path.exists(NO_GROUPING))
            # Start the clock when a job is first held back, so nothing can hold it for longer.
            for r in rows:
                if r['id'] in held and not r.get('overtaken_at'):
                    self.db.execute("UPDATE details SET payload=json_set(payload,'$.overtaken_at',?) WHERE id=?", (now,r['id']))
            if key not in ready:
                return False
            mine = next(r for r in rows if r['id']==key)
            if any(r['state']=='waiting' and r['mask'] & mine['mask'] for r in rows[:rows.index(mine)]):
                self.db.execute("UPDATE details SET payload=json_set(payload,'$.moved_up',json('true')) WHERE id=?", (key,))
            return bool(self.db.execute("UPDATE jobs SET state='reserved',changed=unixepoch() WHERE id=? AND state='waiting'", (key,)).rowcount)

    def blocked(self, key):
        """Is one of its cards still reserved by another job?"""
        with self.lock:
            rows = self.rows()
            mine = next((r['mask'] for r in rows if r['id']==key), 0)
            return any(r['state']=='reserved' and r['mask'] & mine for r in rows)

    def cancel(self, key, uid):
        with self.lock, self.db:
            return bool(self.db.execute("UPDATE jobs SET state='cancelled',changed=unixepoch() WHERE id=? AND uid=? AND state='waiting'", (key, uid)).rowcount)

    def finish(self, key, state):
        with self.lock, self.db:
            self.db.execute("UPDATE jobs SET state=?,changed=unixepoch() WHERE id=? AND state IN ('waiting','reserved')", (state,key))
            self.changed.notify_all()

    def describe(self, uid, history=False):
        with self.lock:
            rows = self.rows(history)
            now = int(time.time())
            for i,r in enumerate(rows):
                r['cards'] = cards(r['mask'])
                r['state_age_sec'] = max(0, now-r['changed'])
                if r['uid']==uid:
                    detail = self.db.execute("SELECT payload FROM details WHERE id=?", (r['id'],)).fetchone()
                    if detail:
                        r.update(json.loads(detail[0]))
                if not history:
                    r['blocked_by'] = [b['id'] for b in rows[:i] if b['mask'] & r['mask']] if r['state']=='waiting' else []
                    if r['state']=='reserved' and 'max_sec' in r:
                        r['stop_requested_after_sec'] = max(0, r['max_sec']-r['state_age_sec'])
            return rows

    def rows(self, history=False):
        with self.lock:
            suffix = 'ORDER BY rowid DESC LIMIT 50' if history else "WHERE state IN ('waiting','reserved') ORDER BY rowid"
            return [dict(zip(('id','uid','mask','state','created','changed'), row)) for row in self.db.execute('SELECT * FROM jobs '+suffix)]

    def reap(self, live):
        # Only called under the launch lock, after querying PID 1 successfully.
        with self.lock, self.db:
            reserved = {r['id'] for r in self.rows() if r['state']=='reserved'}
            if live - reserved:
                raise RuntimeError('unaccounted job unit; hold')
            if reserved - live:
                self.changed.notify_all()
            for k in reserved - live:
                # A dead launcher or client alone never releases a cap. Only
                # absence of the unit and of its populated cgroup reaches here.
                if self.restore:
                    self.restore(k)
                self.db.execute("UPDATE jobs SET state='drained',changed=unixepoch() WHERE id=?", (k,))

    def recover(self, live):
        with self.lock, self.db:
            self.reap(live)
            # Waiting connections died with the previous daemon. Never replay commands.
            self.db.execute("UPDATE jobs SET state='disconnected',changed=unixepoch() WHERE state='waiting'")


def cards(mask):
    return [i for i in range(3) if mask & (1<<i)]


def validate(a):
    if set(a)-{'op','cards','exclusive','campaign','reason','purpose','session','max_sec','loads','wait','progress','power_cap'}:
        raise ValueError('unsupported option or override')
    for k in ('session','purpose','reason'):
        if not isinstance(a.get(k,''),str) or len(a.get(k,''))>256 or any(ord(c)<32 for c in a.get(k,'')):
            raise ValueError(k+' must be at most 256 printable characters')
    for k in ('exclusive','campaign','progress'):
        if type(a.get(k,False)) is not bool:
            raise ValueError('invalid '+k)
    if 'power_cap' in a:
        if a.get('op') != 'run':
            raise ValueError('--power-cap requires run')
        checked_watts(a['power_cap'])
    indices = a['cards'].split(',')
    if not set(indices) <= {'0','1','2'} or len(indices)!=len(set(indices)):
        raise ValueError('invalid card set')
    if a.get('exclusive') and len(indices)!=3:
        raise ValueError('invalid exclusive request')
    campaign = a.get('campaign') is True
    if campaign and not a.get('reason','').strip():
        raise ValueError('campaign reason required')
    for k,low,high in [('max_sec',1,21600 if campaign else 1800),('loads',1,16 if campaign else 4),('wait',-1,86400)]:
        if type(a[k]) is not int or not low<=a[k]<=high:
            raise ValueError(f"--{k.replace('_','-')} must be {low}..{high}")
    return sum(1<<int(i) for i in indices)


def units(prefix):
    output = sp.check_output(['/usr/bin/systemctl','list-units','--all','--plain','--no-legend','--no-pager','--full',prefix+'*.service'],text=True,timeout=5)
    live = {}
    for row in output.splitlines():
        name, load, state, *_ = row.split()
        match = re.fullmatch(re.escape(prefix)+r'([1-7])-([0-9a-f]{32})\.service', name)
        if not match or load!='loaded':
            raise RuntimeError('unrecognized unit: '+name)
        events = Path('/sys/fs/cgroup/system.slice',name,'cgroup.events')
        if state not in ('inactive','failed') or (events.exists() and 'populated 1' in events.read_text()):
            live[match[2]] = int(match[1])
    # A lingering populated cgroup blocks reuse even if PID 1 unloaded its unit.
    for event in Path('/sys/fs/cgroup/system.slice').glob(prefix+'*.service/cgroup.events'):
        try:
            if 'populated 1' not in event.read_text():
                continue
        except FileNotFoundError:
            continue
        m = re.fullmatch(re.escape(prefix)+r'([1-7])-([0-9a-f]{32})\.service',event.parent.name)
        if not m or live.get(m[2]) != int(m[1]):
            raise RuntimeError('unreconciled populated cgroup: '+event.parent.name)
    return live


def disconnected(conn):
    return bool(select.select([conn],[],[],0)[0])


ADMIT = Path('/etc/gpuq/admit')
HOLD = Path('/var/lib/gpuq/HOLD')
SITE = Path(__import__('os').path.expandvars('$HOME/local-ai/run'))


CAP_MIN, CAP_MAX = 160_000_000, 200_000_000


def telemetry(cap, temp, ras, umc=True):
    # Owner, 2026-12-25: agents may lower the cap for tests and heat; 200 W stays the maximum.
    if not CAP_MIN <= cap <= CAP_MAX or not 0 < temp < 75000:
        raise ValueError('power policy or HBM stop')
    values = {}
    for line in ras.splitlines():
        name, raw = line.split(':')
        if name in values or not raw.strip().isdigit():
            raise ValueError('invalid RAS counters')
        values[name] = int(raw)
    if values.get('ue')!=0 or values.get('de',None if umc else 0)!=0:
        raise ValueError('missing or nonzero UE/DE')


def _read_sysfs(path):
    # EBUSY is a transient amdgpu hwmon read failure during reset/power transitions,
    # not a hardware fault: retry for up to 5s before tripping the latch.
    for i in range(20):
        try:
            return path.read_text()
        except OSError as e:
            if e.errno != 16 or i == 19:
                raise
            time.sleep(0.25)

STATE = Path('/var/lib/gpuq')
PCI = Path('/sys/bus/pci/devices')
DRM = Path('/sys/class/drm')
POLICY = Path('/etc/workstation/gpu-power.conf')
# Your three PCI addresses, in card order: GPUQ_BDFS=a,b,c in gpuq.service. The placeholders match no card, so jobs stay refused.
BDFS = tuple(os.environ.get('GPUQ_BDFS','<pci-0c>,<pci-45>,<pci-48>').split(','))


def checked_watts(value, ceiling=200):
    if type(value) is not int or not 160 <= value <= ceiling <= 200:
        raise ValueError(f'--power-cap must be an integer in 160..{ceiling} W')
    return value


def power_policy():
    # Read simple keys only. Never source a shell file in the broker.
    config = {}
    for line in POLICY.read_text().splitlines():
        key, sep, value = line.partition('#')[0].strip().partition('=')
        if key in ('MI50_POWER_CAP_W','MI50_POWER_CAP_MAX_W','PSU_W','MI50_POWER_CAP_MIN_W','MI50_MCLK_MHZ'):
            if not sep or key in config or not re.fullmatch('[0-9]+',value):
                raise ValueError('malformed power policy: '+key)
            config[key] = int(value)
    if config.get('MI50_POWER_CAP_MIN_W',160)!=160 or config.get('MI50_MCLK_MHZ',1140)!=1140:
        raise ValueError('unexpected MI50 floor or MCLK policy')
    ceiling = checked_watts(config['MI50_POWER_CAP_MAX_W'],200 if config['PSU_W']>=1200 else 175)
    return checked_watts(config['MI50_POWER_CAP_W'],ceiling), ceiling


def check_pin(device):
    mode = _read_sysfs(device/'power_dpm_force_performance_level').strip()
    speeds = _read_sysfs(device/'pp_dpm_mclk').lower().splitlines()
    active = [line.strip() for line in speeds if '*' in line]
    if mode!='high' or len(active)!=1 or not re.fullmatch(r'\d+:\s*1140\s*mhz\s*\*',active[0]):
        raise ValueError(f'{device}: MCLK must remain pinned high at 1140 MHz')


@contextlib.contextmanager
def power_lock(exclusive):
    # Shared across the independent safety service, broker and short-lived
    # setter. Bounded wait so even a wedged sysfs write fails closed.
    fd = os.open(STATE,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        until = time.monotonic()+4
        while True:
            try:
                fcntl.flock(fd,(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise RuntimeError('power policy lock timeout')
                time.sleep(.02)
        yield
    finally:
        os.close(fd)


def lease(key, active):
    if not re.fullmatch('[0-9a-f]{32}',key):
        raise ValueError('invalid power lease ID')
    return STATE/('power-'+key+('.active' if active else '.pending'))


def read_lease(path):
    mask, watts = json.loads(path.read_text())
    if type(mask) is not int or not 1<=mask<=7:
        raise ValueError('invalid power mask')
    return mask, checked_watts(watts)


def expected_caps():
    default, ceiling = power_policy()
    result = dict.fromkeys(BDFS,default)
    assigned = set()
    for path in STATE.glob('power-*.active'):
        mask, watts = read_lease(path)
        for i in cards(mask):
            if i in assigned:
                raise ValueError('overlapping power leases')
            assigned.add(i)
            result[BDFS[i]] = checked_watts(watts,ceiling)
    return result


def power_files(mask):
    paths = []
    for i in cards(mask):
        dev = PCI/BDFS[i]
        if (dev/'vendor').read_text().strip()!='0x1002' or (dev/'device').read_text().strip()!='0x66a1':
            raise ValueError('unexpected card for power policy')
        cap, = (dev/'hwmon').glob('hwmon*/power1_cap')
        paths.append(cap.resolve(strict=True))
    return paths


def write_caps(paths, watts):
    text = str(checked_watts(watts)*1_000_000)
    errors = []
    for path in paths:
        try:
            path.write_text(text+'\n')
            if _read_sysfs(path).strip()!=text:
                raise ValueError('power cap readback mismatch')
        except Exception as e:
            errors.append(f'{path}: {e}')
    if errors:
        raise RuntimeError('; '.join(errors))


def power_transition(action, key):
    # The broker has already committed the reservation. Rename the intent
    # before the first write, so even SIGKILL leaves recovery information.
    pending, active = lease(key,False), lease(key,True)
    with power_lock(True):
        if action=='restore' and not active.exists():
            pending.unlink(missing_ok=True)
            return
        if action not in ('apply','restore'):
            raise ValueError('invalid power operation')
        mask, watts = read_lease(pending if action=='apply' else active)
        default, ceiling = power_policy()
        paths = power_files(mask)
        if action=='apply':
            checked_watts(watts,ceiling)
            if active.exists() or HOLD.exists():
                raise RuntimeError('duplicate cap or safety hold')
            for dev in BDFS:
                check_pin(PCI/dev)
            if any(int(_read_sysfs(p)) != default*1_000_000 for p in paths):
                raise RuntimeError('assigned card not at default cap')
            pending.rename(active)
            try:
                write_caps(paths,watts)
                for dev in BDFS:
                    check_pin(PCI/dev)
            except Exception:
                write_caps(paths,default)
                active.unlink()
                raise
        else:
            write_caps(paths,default)
            for dev in BDFS:
                check_pin(PCI/dev)
            active.unlink()


def invoke_power(action,key,mask):
    # Keep the broker's ProtectKernelTunables sandbox unchanged. The helper
    # receives no user command, path or environment. Expose only selected
    # cap attributes for writing and never grant access to the GPU devices.
    props = ['Type=exec','RuntimeMaxSec=9','TimeoutStopSec=1','NoNewPrivileges=yes',
             'CapabilityBoundingSet=','DevicePolicy=closed','ProtectSystem=strict',
             'ProtectHome=yes','PrivateNetwork=yes','PrivateTmp=yes','ProtectControlGroups=yes',
             'ReadOnlyPaths=/sys /proc/sys','ReadWritePaths='+str(STATE),
             'RestrictAddressFamilies=AF_UNIX','RestrictSUIDSGID=yes','UMask=0077']
    props += ['ReadWritePaths='+str(p) for p in power_files(mask)]
    cmd = ['/usr/bin/systemd-run','--quiet','--wait','--collect']
    for prop in props:
        cmd.extend(['-p',prop])
    cmd.extend(['/usr/bin/python3','-I','/usr/local/libexec/gpuq/broker.py','--job-power',action,key])
    sp.run(cmd,check=True,timeout=12)


def latch_once(reason):
    # Preserve the first failure, including manual holds and restore errors
    # already latched when the independent monitor observes HOLD.
    with contextlib.suppress(FileExistsError):
        with HOLD.open('x') as out:
            out.write(str(reason)+'\n')


def restore_job(key):
    active, pending = lease(key,True), lease(key,False)
    try:
        with power_lock(True):
            if not active.exists():
                # Cancel an unstarted or timed-out helper under the same
                # lock it takes before consuming the pending intent.
                pending.unlink(missing_ok=True)
                return
            mask, _ = read_lease(active)
        invoke_power('restore',key,mask)
        if active.exists():
            raise RuntimeError('power restore incomplete')
    except Exception as e:
        latch_once(f'GPUQ power restore failed {key}: {e}')
        raise


def apply_job(key,mask,watts):
    pending = lease(key,False)
    with pending.open('x') as out:
        json.dump([mask,checked_watts(watts)],out)
    try:
        invoke_power('apply',key,mask)
        if read_lease(lease(key,True))!=(mask,watts):
            raise RuntimeError('power lease mismatch')
    except Exception:
        restore_job(key)
        raise


def hardware():
    with power_lock(False):
        return _hardware(expected_caps())


def _hardware(expected):
    devices = []
    for p in DRM.glob('renderD*/device'):
        if (p/'vendor').read_text().strip()!='0x1002':
            continue
        if (p/'device').read_text().strip()!='0x66a1':
            raise ValueError('unexpected AMD device')
        hw, = (p/'hwmon').glob('hwmon*')
        label, = [v for v in hw.glob('temp*_label') if v.read_text().strip() in ('mem','memory','hbm')]
        temp = int(_read_sysfs(label.with_name(label.name.replace('label','input'))))
        cap = int(_read_sysfs(hw/'power1_cap'))
        check_pin(p)
        bdf = p.resolve(strict=True).name
        if bdf not in expected or cap != expected.pop(bdf)*1_000_000:
            raise ValueError(f'{bdf}: unexpected power cap {cap} uW')
        umc = p/'ras/umc_err_count'
        for block in set((p/'ras').glob('*_err_count')) | {umc}:
            telemetry(cap,temp,_read_sysfs(block),block==umc)
        devices.append((p.resolve(strict=True),Path('/dev/dri',p.parent.name)))
    if len(devices)!=3 or expected:
        raise ValueError('expected three MI50s')
    return sorted(devices,key=lambda item:item[0].name)


def protected(path,gid):
    s = path.lstat()
    if not stat.S_ISCHR(s.st_mode) or (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))!=(0,gid,0o660):
        raise ValueError('unexpected permissions on '+str(path))
    if 'system.posix_acl_access' in os.listxattr(path):
        raise ValueError('unexpected device ACL')


def guarded():
    if not ADMIT.exists():
        raise ValueError('HOLD: cutover not authorized')
    if HOLD.exists():
        raise ValueError('HOLD: safety latch')
    SITE.stat()
    for flag in (SITE/'TRIPPED',SITE/'NO-GPU-STOP',Path('/var/lock/vegajet/PAUSED')):
        if flag.exists():
            raise ValueError('stop flag: '+str(flag))
    for file in ('heartbeat','vrmem1'):
        st = (SITE/file).lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_uid or not -2 <= time.time()-st.st_mtime <= 5:
            raise ValueError('stale or invalid '+file)
    services = ['mi50-guard','mi50-vrmem1-watch','vifted']
    states = sp.run(['/usr/bin/systemctl','is-active',*services],capture_output=True,timeout=3,text=True).stdout.split()
    if states != ['active']*len(services):
        raise ValueError('guard unavailable: '+str(dict(zip(services,states))))
    group = grp.getgrnam('gpuq-worker')
    if group.gr_mem or any(u.pw_gid==group.gr_gid for u in pwd.getpwall()):
        raise ValueError('worker group must be private')
    devices = hardware()
    protected(Path('/dev/kfd'),group.gr_gid)
    for _,render in devices:
        protected(render,group.gr_gid)
    return devices


def admitting():
    if Path('/etc/gpuq/maintenance').exists():
        raise ValueError('maintenance')
    return guarded()


def emptied(mask, root='/sys/class/drm'):
    """True once the cards have given back the previous job's memory. Unreadable counts as True:
    device_options() then reports the real reason."""
    try:
        devices = sorted({p.resolve() for p in Path(root).glob('renderD*/device') if (p/'vendor').read_text().strip()=='0x1002'}, key=lambda p:p.name)
        return all(int((d/'mem_info_vram_used').read_text())<512*1024*1024 for i,d in enumerate(devices) if mask>>i & 1)
    except (OSError,ValueError):
        return True


def device_options(mask):
    devices = admitting()
    sp.run(['/usr/bin/systemctl','is-active','--quiet','gpuq-safety.service'],timeout=3,check=True)
    live = units('gpuq-job-')
    for pid in Path('/sys/class/kfd/kfd/proc').iterdir():
        try:
            member = Path('/proc',pid.name,'cgroup').read_text().strip()
        except FileNotFoundError:
            if pid.exists():
                raise
            continue
        if not any(member=='0::/system.slice/gpuq-job-'+str(m)+'-'+key+'.service' for key,m in live.items()):
            raise ValueError('foreign KFD client; hold')
    props = ['SupplementaryGroups=gpuq-worker','DeviceAllow=/dev/kfd rw',
             'BindsTo=gpuq-safety.service','After=gpuq-safety.service','KillSignal=SIGINT']
    for i in cards(mask):
        dev,render = devices[i]
        if not 0<=int((dev/'mem_info_vram_used').read_text())<512*1024*1024:
            raise ValueError(f'card {i} VRAM not drained (requires under 512 MiB)')
        props.append('DeviceAllow='+str(render)+' rw')
    return props


def readiness():
    try:
        admitting()
        sp.run(['/usr/bin/systemctl','is-active','--quiet','gpuq-safety.service'],timeout=3,check=True)
        return 'managed'
    except Exception as e:
        return 'closed: '+str(e)


def safety():
    # Separate lifetime from the broker; retained across scheduler restarts.
    legacy = os.open(SITE/'gpu.lock',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(legacy).st_mode):
        raise RuntimeError('invalid legacy lock')
    fcntl.flock(legacy,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guarded()
    ready()
    while True:
        time.sleep(.5)
        try:
            if not os.path.samestat(os.fstat(legacy),(SITE/'gpu.lock').stat()):
                raise RuntimeError('legacy lock replaced')
            guarded()
            watchdog()
        except Exception as e:
            # BindsTo propagates a cooperative SIGINT; never force-clear or reset.
            latch_once(e)
            raise


def watchdog():
    if os.environ.get('WATCHDOG_USEC'):
        notify_systemd(b'WATCHDOG=1')


def ready():
    notify_systemd(b'READY=1')


def notify_systemd(message):
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as notify:
        notify.sendto(message,NOTIFY_ADDRESS.replace('@','\0',1))


class Broker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self,fixture):
        self.fixture = fixture
        self.slots = threading.BoundedSemaphore(80)
        self.waiters = threading.BoundedSemaphore(48)
        self.last_refresh = -1
        self.next_health = 0
        self.health = 'starting'
        name = 'gpuq-fixture' if fixture else 'gpuq'
        self.prefix = name+'-job-'
        root = Path('/run',name)
        self.lockfile = (root/'instance.lock').open('a')
        fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.q = Queue(root/'jobs.db' if fixture else '/var/lib/gpuq/jobs.db',
                       None if fixture else restore_job)
        self.q.recover(self.current())
        path = root/'control'
        path.unlink(missing_ok=True)
        super().__init__(str(path),Handler)
        path.chmod(0o666 if fixture else 0o660)
        if not fixture:
            os.chown(path,0,grp.getgrnam('render').gr_gid)

    def shutdown_request(self, request):
        # A granted connection now belongs to the worker. Do not shutdown its duplicate.
        request.close()

    def current(self):
        live = units(self.prefix)
        for r in self.q.rows():
            if live.get(r['id'],r['mask'])!=r['mask']:
                raise RuntimeError('reservation mask mismatch')
        return set(live)

    def process_request(self, request, client_address):
        if not self.slots.acquire(False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def admission(self):
        # Shared only for early rejection. Grants always revalidate in device_options.
        if time.monotonic() >= self.next_health:
            self.health = 'managed' if self.fixture else readiness()
            self.next_health = time.monotonic()+1
        if self.health!='managed':
            raise ValueError(self.health)

    def refresh(self, force=True):
        with self.q.lock:
            interval = .25 if any(j['state']=='waiting' for j in self.q.rows()) else 2
            if force or time.monotonic()-self.last_refresh >= interval:
                self.q.reap(self.current())
                self.last_refresh = time.monotonic()

    def wait_launcher(self, launcher):
        launcher.wait()
        with self.q.changed:
            self.last_refresh = -1
            self.q.changed.notify_all()

    def service_actions(self):
        watchdog()
        if self.q.rows():
            try:
                self.refresh(False)
            except Exception as e:
                print('reconciliation hold:',e,file=sys.stderr)

    def launch(self,conn,uid,mask,key,a):
        opts = ['DevicePolicy=closed','ExitType=cgroup','NoNewPrivileges=yes','RestrictSUIDSGID=yes',
                'CapabilityBoundingSet=', 'SendSIGKILL=no','TimeoutStopSec=infinity', 'KillMode=control-group']
        if not self.fixture:
            opts += device_options(mask)
            default, ceiling = power_policy()
            watts = checked_watts(a.get('power_cap',default),ceiling)
            if watts != default:
                apply_job(key,mask,watts)
            opts.append('RuntimeMaxSec='+str(a['max_sec']))
            # Card jobs must be able to mlock host memory shared with the GPU; 8 MiB default let the kernel move it (owner OK 2026-12-21).
            opts.append('LimitMEMLOCK=infinity')
        name = self.prefix+str(mask)+'-'+key+'.service'
        cmd = ['/usr/bin/systemd-run','--pipe','--wait','--quiet','--collect','--uid='+str(uid),'--unit='+name]
        for prop in opts:
            cmd.extend(['-p',prop])
        cmd.extend(['/usr/bin/python3','-I','/usr/local/libexec/gpuq/worker.py',key,','.join(map(str,cards(mask))),str(a['max_sec'])])
        cmd.append('fixture' if self.fixture else 'managed')
        with contextlib.ExitStack() as stack:
            ctl,child = socket.socketpair()
            stack.enter_context(ctl)
            stack.enter_context(child)
            launcher = sp.Popen(cmd,stdin=child,stdout=sp.DEVNULL)
            child.close()
            threading.Thread(target=self.wait_launcher,args=(launcher,),daemon=True).start()
            ctl.settimeout(8)
            if ctl.recv(1)!=b'R' or key not in self.current():
                raise RuntimeError('worker did not join its unit')
            if not self.fixture:
                device_options(mask)
                with power_lock(False):
                    caps = expected_caps()
                    if any(caps[BDFS[i]] != watts for i in cards(mask)):
                        raise ValueError('job cap mismatch before grant')
            if disconnected(conn):
                raise ConnectionError("client disconnected before grant")
            socket.send_fds(ctl,[b'G'],[conn.fileno()])


class Handler(socketserver.BaseRequestHandler):
    def reply(self, **data):
        self.request.sendall(json.dumps(data).encode()+b'\n')

    def handle(self):
        conn = self.request
        q = self.server.q
        key = None
        acquired = False
        pid,uid,gid = struct.unpack('3i',conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
        try:
            conn.settimeout(5)
            line = bytearray()
            deadline = time.monotonic()+5
            while len(line)<8192 and not line.endswith(b'\n'):
                conn.settimeout(max(.001,deadline-time.monotonic()))
                chunk = conn.recv(8192-len(line))
                if not chunk or time.monotonic()>deadline:
                    raise ValueError('incomplete or slow envelope')
                line.extend(chunk)
            conn.settimeout(5)
            if not line.endswith(b'\n'):
                raise ValueError('invalid envelope')
            a = json.loads(line)
            if not isinstance(a,dict):
                raise ValueError('expected request object')
            op = a['op']
            if op in ('status','ledger'):
                with q.lock:
                    self.server.refresh()
                    rows = q.describe(uid,op=='ledger')
                mode = 'cpu-fixture' if self.server.fixture else readiness()
                info = {}
                if op=='status':
                    info['queue_clear_cards'] = [i for i in range(3) if all(i not in r['cards'] for r in rows)]
                return self.reply(jobs=rows,mode=mode,**info)
            if op=='cancel':
                if not q.cancel(a['id'],uid):
                    raise ValueError('not your waiting job')
                with q.changed:
                    q.changed.notify_all()
                return self.reply(cancelled=True)
            if not uid or not pid or pwd.getpwuid(uid).pw_uid!=uid:
                raise ValueError('requires an unprivileged peer')
            owner = Path('/proc',str(pid),'cgroup').read_text()
            if op=='verify':
                for r in q.rows():
                    if r['uid']==uid and r['state']=='reserved' and self.server.prefix+str(r['mask'])+'-'+r['id']+'.service' in owner:
                        job = dict(r,cards=cards(r['mask']))
                        if not self.server.fixture:
                            with power_lock(False):
                                caps = expected_caps()
                                _hardware(caps.copy())
                                watts, = {caps[BDFS[i]] for i in job['cards']}
                                job['power_cap'] = watts
                                job['mclk_mhz'] = 1140
                        return self.reply(job=job)
                raise ValueError('not in a managed unit')
            if self.server.prefix in owner or op not in ('run','check','await-free'):
                raise ValueError('nested or unsupported request; use gpuq verify inside an existing job')
            mask = validate(a)
            if not self.server.fixture and op == 'run':
                default, ceiling = power_policy()
                a['power_cap'] = checked_watts(a.get('power_cap',default),ceiling)
            if op=='check':
                if not self.server.fixture:
                    device_options(mask)
                with q.lock:
                    self.server.refresh()
                    conflicts = [r['id'] for r in q.rows() if r['mask'] & mask]
                return self.reply(cards=cards(mask),blocked_by=conflicts,grants_ownership=False)
            wait = 3600 if a['wait']==-1 else a['wait']
            end = time.monotonic()+wait
            acquired = self.server.waiters.acquire(False)
            if not acquired:
                raise ValueError('queue capacity reached; retry later')
            with q.lock:
                self.server.admission()
                key = q.add(uid,mask,a)
            notice = 0
            full_since = None
            while not disconnected(conn):
                with q.changed:
                    self.server.refresh(not wait)
                    self.server.admission()
                    now = time.monotonic()
                    if wait and now>=end:
                        q.finish(key,'timeout')
                        raise TimeoutError('queue timeout '+key+'; no grant')
                    # Memory of the job before is freed a moment after its end: stay in line for up to
                    # 2 minutes instead of failing. After that device_options() refuses as before.
                    full = wait and not self.server.fixture and not emptied(mask)
                    if not full or q.blocked(key):
                        full_since = None
                    elif not full_since:
                        full_since = now
                    if (not full or full_since and now-full_since>120) and q.claim(key):
                        if op=='await-free':
                            try:
                                if not self.server.fixture:
                                    device_options(mask)
                            except Exception:
                                q.finish(key,'rejected')
                                raise
                            q.finish(key,'observed')
                            return self.reply(cards=cards(mask),grants_ownership=False)
                        # After a launch attempt only PID 1 reconciliation may release.
                        return self.server.launch(conn,uid,mask,key,a)
                    rows = q.rows()
                    if not any(r['id']==key for r in rows):
                        raise ValueError('cancelled '+key)
                    blockers = []
                    for r in rows:
                        if r['id']==key:
                            break
                        if r['mask'] & mask:
                            blockers.append(r['id'])
                    if not wait:
                        q.finish(key,'busy')
                        raise ValueError('busy; blocked by '+','.join(blockers))
                    if a.get('progress') and now>=notice:
                        self.reply(waiting=key,cards=cards(mask),blocked_by=blockers,remaining_sec=round(end-now))
                        notice = now+15
                    q.changed.wait(min(.5,end-now))
        except Exception as e:
            with contextlib.suppress(OSError):
                self.reply(error=str(e))
        finally:
            if key:
                with q.changed:
                    if q.cancel(key,uid):
                        q.changed.notify_all()
            if acquired:
                self.server.waiters.release()


if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)==4 and sys.argv[1]=='--job-power':
        if os.geteuid() != 0:
            sys.exit('root service only')
        power_transition(sys.argv[2],sys.argv[3])
        sys.exit(0)
    if sys.argv[1:]==['--recover']:
        state = sp.check_output(['/usr/bin/systemctl','show','gpuq-safety.service','-p','ActiveState','--value'],timeout=3,text=True).strip()
        if state not in ('failed','inactive') or units('gpuq-job-'):
            sys.exit(1)
        try:
            admitting()
        except Exception as e:
            print('recovery deferred:',e)
            sys.exit(1)
        sys.exit(0)
    NOTIFY_ADDRESS = os.environ.pop('NOTIFY_SOCKET')
    if sys.argv[1:]==['--safety']:
        safety()
        sys.exit(1)
    server = Broker(sys.argv[1:]==['--fixture'])
    ready()
    server.serve_forever(poll_interval=.25)
