#!/usr/bin/env bash
# DS4.1 cold-load admission only. Does not launch anything, clear latches or replace the lease/guard.
# Once, while known idle: --mark-end. Wait >=40s. Run with --arena-gib N immediately before
# a cold load. After confirmed drain/exit run --mark-end again. A crash leaves PENDING.
set -euo pipefail
exec python3 -IB - "$0" "$@" <<'PY'
import argparse, decimal, fcntl, os, re, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
import vj_paths
class Refuse(Exception): pass

def require(ok, why):
    if not ok: raise Refuse(why)

def number(s):
    require(re.fullmatch('[0-9]+',s.strip()), 'invalid counter/timestamp')
    return int(s)

def config(env, arena):
    for key in ('VJ_DS41_DSPARK_Q2_EXPERTS','VJ_DS41_FAST_PREFILL','VEGAJET_DS41_FAST_PREFILL',
                'VJ_DS41_FUSE_ATTN_BOUNDARY','VJ_DS41_ROUTER_FUSED','VJ_I_ACCEPT_CARD48_FREEZE'):
        require(env.get(key,'') in ('','0','off','false','no'), key+' quarantined')
    for raw in (arena,env.get('VEGAJET_VRAM_ARENA_GIB','30.2')):
        require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',raw) and 4 <= decimal.Decimal(raw) <= decimal.Decimal('30.2'),
                'arena must be 4..30.2 GiB/rank')

def guard(run, now):
    try: (run/'TRIPPED').lstat()
    except FileNotFoundError: pass
    else: raise Refuse('TRIPPED: owner intervention required')
    require(-1 <= now-number((run/'heartbeat').read_text()) <= 5, 'stale guard heartbeat')

def kb(snapshot, key):
    rows = [line.split() for line in snapshot.splitlines() if line.startswith(key+':')]
    require(len(rows)==1 and len(rows[0])==3 and rows[0][0]==key+':' and rows[0][2]=='kB', 'missing/invalid '+key)
    return number(rows[0][1])

def host(proc):
    mem = (proc/'meminfo').read_text()
    require(kb(mem,'MemAvailable') >= 40*1024**2, 'MemAvailable < 40 GiB')
    require(kb(mem,'SwapTotal') == kb(mem,'SwapFree'), 'host swap in use')
    require(kb((proc/'self/status').read_text(),'VmSwap') == 0, 'VmSwap > 0')
    require('amdgpu.cwsr_enable=0' in (proc/'cmdline').read_text().split(), 'CWSR boot policy unverified')
    competitors(proc)

def competitors(proc):
    for p in proc.iterdir():
        if not p.name.isdigit(): continue
        try:
            name = (p/'comm').read_text().strip()
            if name in {'vj_fp8_pack','vegajet','rsync','dd','fio','rclone','cp','tar','zstd','ninja','hipcc',
                        'cc1plus','clang','clang++','ld.lld','make'}:
                state = (p/'stat').read_text().rsplit(')',1)[1].split()[0]
                require(state in ('T','t','Z') and name not in ('vj_fp8_pack','vegajet'), 'competitor '+name+' pid '+p.name)
        except (FileNotFoundError,ProcessLookupError): continue # process exited

def psi(proc):
    rows = (proc/'pressure/io').read_text().splitlines()
    some = [r for r in rows if r.startswith('some ')]
    require(len(some)==1,'missing IO pressure')
    data = dict(x.split('=') for x in some[0].split()[1:])
    if os.environ.get('ARMOR_ALLOW_DESKTOP_PSI') != '1':
        require(0 <= float(data['avg10']) < 5, 'heavy IO (PSI some avg10 >=5%)')
    return number(data['total'])

def sectors(proc):
    # Whole NVMe/SATA/SAS devices only. Partitions and dm stacks would count twice.
    devices={}
    for row in (proc/'diskstats').read_text().splitlines():
        cols=row.split()
        if re.fullmatch(r'nvme[0-9]+n[0-9]+|sd[a-z]+',cols[2]):
            devices[cols[2]]=number(cols[5])+number(cols[9])
    require(devices, 'no physical IO counters')
    return devices

def io_delta(before, after):
    require(before.keys()==after.keys() and all(after[d]>=n for d,n in before.items()),'disk counters changed/reset')
    require(sum(after[d]-n for d,n in before.items()) < 128*2048, 'heavy IO (>=128 MiB in sample)')

def sensors(root, cards):
    for bdf in cards:
        dev = root/bdf
        hw = [p for p in (dev/'hwmon').iterdir() if (p/'name').read_text().strip()=='amdgpu']
        require(len(hw)==1,bdf+' missing/ambiguous hwmon')
        h = hw[0]
        require((h/'temp3_label').read_text().strip().lower() in ('mem','memory','hbm'),bdf+' invalid HBM sensor')
        require(0 < number((h/'temp3_input').read_text()) < 65000,bdf+' invalid TMem or >=65 C')
        require(0 < number((h/'power1_cap').read_text()) <= 200000000,bdf+' invalid power cap')
        require(number((dev/'gpu_busy_percent').read_text()) < 5,bdf+' not idle')
        ras = dev/'ras'
        blocks = {p.name:p for p in ras.iterdir() if p.name.endswith('_err_count')}
        require({'umc_err_count','gfx_err_count'} <= blocks.keys(),bdf+' missing RAS blocks')
        for name, path in blocks.items():
            counts = {}
            for line in path.read_text().splitlines():
                k,v = line.split(':')
                require(k in ('ue','ce','de') and k not in counts,bdf+' malformed RAS')
                counts[k] = number(v)
            require('ue' in counts and (name!='umc_err_count' or 'de' in counts),bdf+' incomplete RAS')
            require(not counts['ue'] and not counts.get('de',0),bdf+' nonzero UE/DE: '+name)
        require(not (ras/'gpu_vram_bad_pages').read_text().strip(), bdf+' pending/retired VRAM pages')

def cooldown(text, boot, now):
    parts = text.split()
    require(len(parts)==2 and parts[0]==boot, 'missing, pending or stale cooldown; owner must confirm idle then --mark-end')
    require(now-number(parts[1]) >= 40_000_000_000, 'cold cooldown <40s or future stamp')

def check(proc, run, pci, cards, sleep=time.sleep):
    guard(run,time.time())
    host(proc)
    start, disks = psi(proc), sectors(proc)
    sleep(1)
    io_delta(disks,sectors(proc))
    if os.environ.get('ARMOR_ALLOW_DESKTOP_PSI') != '1':
        require(0 <= psi(proc)-start < 50000, 'heavy IO (>=50ms stall in sample)')
    sensors(pci, cards)
    host(proc)
    guard(run,time.time())

def self_test():
    # Entirely synthetic, including heartbeat, process table, PSI, three BDFs and RAS.
    n = 0
    def red(fn):
        nonlocal n
        try: fn()
        except (Refuse,OSError,ValueError,KeyError): n+=1; return
        raise AssertionError('unsafe fixture passed')
    config({},'30.2')
    red(lambda: io_delta({'sda':0},{'sda':262144}))
    red(lambda: io_delta({'sda':1},{'sda':0}))
    for v in ('30.21','nan','31','0'): red(lambda: config({},v))
    for k in ('VJ_DS41_DSPARK_Q2_EXPERTS','VEGAJET_DS41_FAST_PREFILL','VJ_I_ACCEPT_CARD48_FREEZE'):
        red(lambda: config({k:'1'},'30.2'))
    cooldown('boot 0','boot',40_000_000_000)
    for v in ('','PENDING','other 0','boot 1','boot 99000000000'): red(lambda: cooldown(v,'boot',40_000_000_000))
    cards = ('mock0','mock1','mock2')
    with tempfile.TemporaryDirectory() as d:
        proc,run,pci = [Path(d)/x for x in ('proc','run','pci')]
        def put(p,s): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(s)
        mem='MemAvailable: 41943040 kB\nSwapTotal: 1 kB\nSwapFree: 1 kB\n'
        put(proc/'meminfo',mem); put(proc/'self/status','VmSwap: 0 kB'); put(proc/'cmdline','amdgpu.cwsr_enable=0')
        put(proc/'diskstats','259 0 nvme0n1 0 0 3 0 0 0 4 0 0 0 0')
        put(proc/'pressure/io','some avg10=0.0 total=0'); put(proc/'2/comm','idle'); put(proc/'2/stat','2 (idle) S')
        put(run/'heartbeat',str(int(time.time())))
        for b in cards:
            dev=pci/b; h=dev/'hwmon/hwmon0'
            put(h/'name','amdgpu'); put(h/'temp3_label','mem'); put(h/'temp3_input','64999'); put(h/'power1_cap','200000000')
            put(dev/'gpu_busy_percent','0'); put(dev/'ras/gpu_vram_bad_pages','')
            for block in ('gfx','umc'): put(dev/f'ras/{block}_err_count','ue: 0\nde: 0\nce: 2')
        def run_check(): check(proc,run,pci,cards,lambda _:None)
        run_check()
        for p,s in [(run/'heartbeat','1'),(proc/'self/status','VmSwap: 1 kB'),(proc/'meminfo',mem.replace('040','039')),
                    (proc/'meminfo',mem.replace('Free: 1','Free: 0')),(proc/'meminfo',''),(proc/'2/comm','vj_fp8_pack'),
                    (proc/'pressure/io','some avg10=5.0 total=0'),(h/'temp3_input','65000'),(dev/'gpu_busy_percent','100'),
                    (dev/'ras/umc_err_count','ue: 0'),(dev/'ras/umc_err_count','ue: 0\nde: 1'),(pci/cards[0]/'ras/gfx_err_count','ue: 1')]:
            old=p.read_text(); put(p,s); red(run_check); put(p,old)
        put(run/'TRIPPED','fixture'); red(run_check)
    print(f'PASS offline: valid 3-card fixture + {n} refusals')

def main():
    parser=argparse.ArgumentParser(description='Cold-load guard; --mark-end only after confirmed idle/drain')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test',action='store_true'); mode.add_argument('--mark-end',action='store_true')
    mode.add_argument('--arena-gib',default='30.2')
    args=parser.parse_args(sys.argv[2:])
    if args.self_test: return self_test()
    cards = vj_paths.cards()
    proc=Path('/proc'); run=vj_paths.RUN; pci=Path('/sys/bus/pci/devices')
    guard(run,time.time())
    boot=(proc/'sys/kernel/random/boot_id').read_text().strip()
    require(bool(boot),'missing boot id')
    fd=os.open(run/'.cold-end',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'r+') as stamp:
        fcntl.flock(stamp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(os.fstat(fd).st_nlink==1,'unexpected linked state')
        if args.mark_end:
            competitors(proc)
            sensors(pci, cards)
            text=f'{boot} {time.monotonic_ns()}'
        else:
            config(os.environ,args.arena_gib)
            stamp.seek(0); cooldown(stamp.read(),boot,time.monotonic_ns())
            check(proc,run,pci,cards)
            text='PENDING'
        stamp.seek(0); stamp.truncate(); stamp.write(text+'\n'); stamp.flush(); os.fsync(stamp.fileno())
    print('Cooldown started' if args.mark_end else 'Preflight passed; one cold load only, authorized lease still required')
try: main()
except (Refuse,OSError,ValueError,KeyError,IndexError,decimal.InvalidOperation) as e:
    print('REFUSE:',e,file=sys.stderr); sys.exit(1)
PY
