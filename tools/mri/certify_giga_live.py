#!/usr/bin/env python3
"""One owner-guarded GIGA load per mode. --self-test uses CPU fixtures only."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess as sp
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
import release_gate
import fast_hot_bench as hot
from vj_paths import ARMOR, REPO, WORK, SWARM

REPORT = REPO/'tools/stage3/fast_kld_report.py'
D = SWARM/'D.vjlg'
LABEL = 'GIGA'
G = Path('GIGA.vjlg')
TEACHER = SWARM/'teacher_16.vjlg'
HEADER = struct.pack('<4sIII', b'VJLG', 1, 16, 129280)
LOG = Path('server.log')
SOCK = 'bench.sock'
SPEED = 'speed-and-1m'
need = hot.require


def suite(path):
    with path.open('rb') as f:
        need(f.read(16) == HEADER and path.stat().st_size == 16+16*129280*4, f'{path}: expected exactly 16 VJLG v1 rows')
    meta = Path(str(path)+'.jsonl')
    rows = list(map(json.loads, meta.read_text().splitlines()))
    need(len(rows) == 17 and 'command' in rows[0], f'{meta}: bad sidecar')
    return [(x['domain'], x['prompt'], x['response']['prompt_tokens']) for x in rows[1:]]


def inputs(ref):
    need(hashlib.sha256(D.read_bytes()).hexdigest() == '4ae919f64fbbae95c13d45c6305c0cbfa26c81593e99f553ff3f12be005e5f3e', 'wrong D')
    need(hashlib.sha256(Path(str(D)+'.jsonl').read_bytes()).hexdigest() == 'a5f886cd0073529fab9028ec41bdfcd94a5bb30a58890c8b143e890681877e37', 'wrong D prompts')
    keys = suite(D)
    need(suite(ref) == keys, 'teacher suite/order/token counts differ from D')
    # Exercise the actual CPU reader and reject nonfinite inputs before spending a load.
    sp.run([sys.executable,'-B',REPORT,'--ref',ref,'--cand',f'D={D}','--baseline','D','--json','baseline.json'], check=True)
    return keys


def teacher_id(ref):
    suite(ref)
    side = Path(str(ref)+'.jsonl')
    rows = list(map(json.loads,side.read_text().splitlines()))
    need(release_gate.sha(ref)!=release_gate.sha(D), 'D is not a teacher')
    for r in rows[1:]:
        ids = r.get('ids',[])
        need(len(ids)==r['response']['prompt_tokens'] and ids and ids[0]==0 and
             all(type(t)==int and 0<=t<129280 for t in ids), 'invalid teacher token IDs')
    return [release_gate.sha(ref),release_gate.sha(side)]


def report(ref, keys):
    need(suite(G) == keys == suite(ref) == suite(D), 'dump suite mismatch')
    sp.run([sys.executable,'-B',REPORT,'--ref',ref,'--cand',f'D={D}','--cand',f'{LABEL}={G}',
            '--baseline','D','--json',f'kl-{LABEL}.json','--md',f'kl-{LABEL}.md'], check=True)
    print(Path(f'kl-{LABEL}.md').read_text())


def launch(mode, pack, binary, base, fitq):
    speed = mode == SPEED
    cmd = [str(binary),'bench',str(pack),'--tp','3','--ctx','1048576' if speed else '4096',
           '--arena-gib','30.2','-n','1','--hsaco-dir',str(base),'--serve-socket',SOCK,'--idle-timeout','180']
    # --raw disables the packed-ikey ping witness. Use raw_prompt on every eval instead.
    if not speed:
        cmd += ['--raw','--dump-logits',str(G)]
    env = {k:v for k,v in os.environ.items() if not k.startswith(('VJ_','VEGAJET_'))}
    env.update(VJ_ALLOW_GPU='1', VEGAJET_VRAM_ARENA_GIB='30.2', VJ_DS41_FAST_PREFILL='0',
               VJ_DS41_COMPACT_VERIFY_ARENA='1', VJ_DS41_TIGHT_ROUTER='1', VEGAJET_PREFIX_CACHE_DECODE='0',
               VJ_DS41_DSPARK='1', VEGAJET_SPEC_CASCADE='1', VEGAJET_DS41_VERIFY='12',
               VEGAJET_DSPARK_SHORTLIST=str(REPO/'tests/data/dspark_shortlist_32k.bin'),
               VJ_HOTSWAP_ALLOW_DYNAMIC_M='1', VEGAJET_DSPARK_P_MIN='0.20')
    if speed:
        env.update(VJ_DS41_FAST_HEAD='1', VJ_DS41_IKEY_MXFP4='1',
                   VJ_DS41_DSPARK_MRI_ALL='1', VJ_DS41_DSPARK_MRI_ALL_RANKS='1')
    if fitq:
        env.update(VJ_DS41_FITQ_T3='1', VJ_DS41_FITQ_VERIFY_BATCH='1',
                   VJ_DS41_FITQ_GU_FUSE='1', VJ_DS41_FITQ_DOWN_H128='1')
    return cmd, env


def grants(text):
    policy, = [l.split('effective:',1)[1] for l in text.splitlines() if 'DS4.1 policy requested:' in l]
    need(set('tp=3 ctx=1048576 slots=1 verify=12 cascade=1 head=fast prefill=native draft=dspark'.split()) <= set(policy.split()), 'effective policy: '+policy)
    for pat in [r'hybrid batch arena M=(\d+)', r'batched verify M=2\.\.(\d+)']:
        got = re.findall(r'VEGAJET_DS41_VERIFY: rank (\d+) '+pat, text)
        need(sorted(got) == [(str(i),'12') for i in range(3)], f'M=12 not granted: {got}')
    # Remove only the unrelated Ling capability banner, not actual fallback lines.
    text = text.replace('serial verify (VEGAJET_LING_VERIFY=2..6 batches it)', '')
    bad = re.search(r'serial[ _-]+verify|verify[ _-]+serial|route=serial|DS41_VERIFY:.*keeping serial', text, re.I)
    if bad:
        raise ValueError('serial fallback: '+text[bad.start():bad.start()+160])


def requests(keys):
    if keys is not None:
        need(len(keys)==16, 'KLD needs 16 prompts')
        for i, (_, prompt, _) in enumerate(keys):
            yield f'kld_{i:02}', dict(cmd='eval',prompt=prompt,n=1,raw_prompt=True,sweep=1)
    else:
        yield from hot.plan([(LABEL,{})], hot.CASES)


def session(cmd, keys, guard):
    with socket.socket(socket.AF_UNIX) as sock, Path('rpc_results.jsonl').open('x') as trail, contextlib.ExitStack() as stack:
        sock.settimeout(120)
        sock.connect(SOCK)
        stream = stack.enter_context(sock.makefile('rb'))

        def rpc(tag, request):
            start = time.monotonic()
            sock.sendall((json.dumps(request)+'\n').encode())
            r = json.loads(stream.readline())
            r.update(_tag=tag, _request=request, _wall_s=time.monotonic()-start)
            print(json.dumps(r), file=trail, flush=True)
            need(r.get('ok') is True, f'{tag}: {r.get("error")}')
            return r

        try:
            info = rpc('ping',dict(cmd='ping'))
            need(info.get('loaded'), 'not loaded')
            if keys is None:
                need(info.get('dspark_p_min_eval') and info.get('s3_ikey_mx4')==1, 'scoped profiling or packed ikey absent')
                grants(LOG.read_text())
            else:
                side = stack.enter_context(Path(str(G)+'.jsonl').open('x'))
                print(json.dumps(dict(command=cmd)), file=side, flush=True)
            for i,(tag,req) in enumerate(requests(keys)):
                guard(tag)
                r = rpc(tag,req)
                need(0 < r['max_tmem_c'] < 75 and not r['swapped'], f'{tag}: thermal or swap failure')
                need(r['completion_tokens']==req['n'] and re.fullmatch('[0-9a-f]{64}',r['output_sha256']), tag+': short or missing SHA')
                if keys is not None:
                    domain,prompt,count = keys[i]
                    need(r['prompt_tokens']==count, tag+': BOS/token drift')
                    print(json.dumps(dict(domain=domain,prompt=prompt,response=r)), file=side, flush=True)
                else:
                    grants(LOG.read_text())
                print(tag, r['tok_s'], 'tok/s', r['max_tmem_c'], 'C', flush=True)
        finally:
            need(rpc('shutdown',dict(cmd='shutdown')).get('shutdown'), 'shutdown not acknowledged')


def board():
    text = LOG.read_text()
    grants(text)
    blocks = text.split('spec_cascade: zero-tax match mode')[1:]
    rows = [r for r in map(json.loads,Path('rpc_results.jsonl').read_text().splitlines()) if r['_request']['cmd']=='eval']
    score = ['Workload | mode | tok/s | mean_accept | E tok/step | max TMem C','---|---|---|---|---|---']
    ranked, raw, detail, hashes = [], [], {}, {}
    for (tag,req), r, block in zip(requests(None),rows,blocks,strict=True):
        need((tag,req)==(r['_tag'],r['_request']), 'RPC order drift')
        name,mode = tag.split('.')[1].rsplit('_',1)
        name = hot.CASES[name][0]
        need(hashes.setdefault(name,r['output_sha256'])==r['output_sha256'], name+': SHA mismatch')
        summary, = [hot.fields(l) for l in block.splitlines() if 'spec_cascade: steps=' in l]
        steps = int(summary['steps'])
        ms = r['decode_ms']/steps
        need(0 < ms < math.inf and 0 < r['tok_s'] < math.inf, 'invalid timing')
        verified = int(summary['verified'])
        accept = f"{int(summary['accepted'])/verified:.3f}" if verified else 'N/A'
        score.append(f"{name} | {mode} | {r['tok_s']:.3f} | {accept} | {r['completion_tokens']/steps:.3f} | {r['max_tmem_c']}")
        lines = [l for l in block.splitlines() if any(m in l for m in hot.MARKERS)]
        if mode=='clean':
            need(not lines and not r.get('mri_lines') and not r.get('spec_lines'), tag+': clean instrumented')
            mri_ms, phases, coverage = detail[name]
            ranked.append((mri_ms-ms,name,mri_ms,ms,phases,coverage))
            continue
        # Server log is canonical; RPC mirrors are never summed twice.
        raw.extend(dict(tag=tag,line=l) for l in lines)
        timings = [hot.fields(l) for l in lines if '[ds41-verify-mri]' in l and 'gpu_wait_ms=' in l]
        need(len(timings)==steps and r.get('mri_lines'), tag+': incomplete verify MRI')
        need(all(t.get('route') in ('verify','verify(stamped)') for t in timings), tag+': unexpected verify route')
        phases = {k:sum(float(t[k]) for t in timings)/steps for k in hot.PHASES}
        prof = [hot.fields(l) for l in lines if 'dspark_prof:' in l]
        need(len(prof)==1 or (not prof and not int(summary['neural'])), tag+': missing or duplicate DSpark profile')
        phases['DSpark'] = sum(float(p['total']) for p in prof)/steps
        need(all(0<=v<math.inf for v in phases.values()), 'invalid phase')
        phases['residual'] = ms-sum(phases.values())
        stamps = [l for l in lines if 'total=' in l and ('rank0 GPU' in l or 'submission=2' in l)]
        detail[name] = ms, phases, f'{steps}/{steps} verify, {len(prof)} draft profiles, {len(stamps)} GPU stamps'
    out = ['# Ranked FULL-MRI board — descending MRI minus clean decode ms/step',
           'Observed gaps include warm-up and governor changes. Residual is not a host timer. Zero stamps means unavailable, not zero GPU time.',
           'Workload | gap | MRI | clean | coverage | phases ms/step (largest first)','---|---|---|---|---|---']
    for gap,name,m,c,phases,coverage in sorted(ranked, reverse=True):
        breakdown = ', '.join(f'{k}={v:.4f}' for k,v in sorted(phases.items(), key=lambda p:-p[1]))
        out.append(f'{name} | {gap:+.4f} | {m:.4f} | {c:.4f} | {coverage} | {breakdown}')
    print('TP=3 ctx=1048576 head=fast; M=12 granted ranks 0/1/2; zero logged serial verify fallbacks; paired SHA match')
    Path('MRI_BOARD.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in raw))
    for file,lines in [('SCOREBOARD.md',score),('MRI_BOARD.md',out)]:
        Path(file).write_text('\n'.join(lines)+'\n')
        print(*lines,sep='\n')


def no_swap(pid='self'):
    def kb(path,key):
        return int(re.search(r'^'+key+r':\s+(\d+) kB$',Path(path).read_text(),re.M)[1])
    need(kb('/proc/meminfo','SwapTotal')==kb('/proc/meminfo','SwapFree') and kb(f'/proc/{pid}/status','VmSwap')==0, 'swap in use')


def live(a):
    global LABEL, G
    LABEL = a.label
    need((LABEL!='GIGA' or a.fitq_t3) and (LABEL!='E' or not a.fitq_t3),
         'use --label E for Q3 E; --label GIGA requires --fitq-t3')
    G = Path(LABEL+'.vjlg')
    need(a.guard.is_absolute() and os.access(a.guard, os.X_OK), 'absolute owner guard required')
    need(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',a.out), 'use a new simple directory name')
    pack, binary, guard = [p.resolve(strict=True) for p in (a.pack,a.binary,a.guard)]
    base = (a.base or binary.parent/'hsaco').resolve(strict=True)
    ref = a.teacher.resolve()
    provenance = release_gate.inspect(pack,base,binary,a.fitq_t3)
    if a.mode=='kld': provenance['teacher'] = teacher_id(ref)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = WORK/a.out
    out.mkdir(mode=0o700)
    os.chdir(out)
    os.environ.update(TMPDIR=str(out),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    Path('provenance.json').write_text(json.dumps(provenance,indent=2))
    keys = inputs(ref) if a.mode=='kld' else None
    cmd,env = launch(a.mode,pack,binary,base,a.fitq_t3)
    need(Path(env['VEGAJET_DSPARK_SHORTLIST']).is_file(), 'missing shortlist')
    Path('launch.json').write_text(json.dumps(dict(command=cmd,env={k:v for k,v in env.items() if k.startswith(('VEGAJET_','VJ_'))}),indent=2))
    stopped = []
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGUSR1):
        signal.signal(sig, lambda n,_: stopped.append(n))

    def admit(*args):
        sp.run([guard,*args],check=True,timeout=20)
        no_swap()
        need(not stopped, 'stop requested')

    def before_eval(tag):
        admit('eval',tag)
        no_swap(proc.pid)

    admit('preload')
    hot.snapshot('pre')
    with LOG.open('xb') as log:
        sp.run([ARMOR,'--arena-gib','30.2'],check=True)
        need(not stopped,'stop requested; owner must inspect PENDING')
        proc = sp.Popen(cmd,env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        confirmed = False
        cooldown = None
        try:
            try:
                start = time.monotonic()
                while not Path(SOCK).is_socket():
                    need(proc.poll() is None and time.monotonic()-start<360, 'startup failed/timeout')
                    if stopped:
                        raise RuntimeError('stop during load')
                    time.sleep(.1)
                print(f'Loaded in {time.monotonic()-start:.2f}s',flush=True)
                session(cmd,keys,before_eval)
                confirmed = True
            finally:
                try:
                    proc.wait(timeout=45)
                except sp.TimeoutExpired:
                    proc.send_signal(signal.SIGINT)  # cooperative quiesce only, never SIGKILL
                    proc.wait(timeout=45)
                finally:
                    hot.snapshot('post')
                need(confirmed and proc.returncode==0, 'unconfirmed drain: leave armor PENDING for owner')
                sp.run([ARMOR,'--mark-end'],check=True)
                cooldown = time.monotonic()+40
            no_swap()
            if keys is None:
                board()
            else:
                need(provenance['teacher']==teacher_id(ref),'teacher changed')
                report(ref,keys)
        finally:
            if cooldown is not None:
                time.sleep(max(0,cooldown-time.monotonic()))
            else:
                print('STOP: armor PENDING; owner must verify drain and cooldown',file=sys.stderr)
                if proc.poll() is not None:
                    time.sleep(40)
    need(not stopped,'stop requested')
    print('Completed',out)


def self_test():
    # No live path, guard, armor, telemetry, GPU binary or external writes.
    old = Path.cwd()
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    policy = 'DS4.1 policy requested: mode=auto effective: tp=3 ctx=1048576 slots=1 verify=12 cascade=1 head=fast prefill=native draft=dspark\n'
    policy += 'serial prefill, serial verify (VEGAJET_LING_VERIFY=2..6 batches it)\n'
    for i in range(3):
        for kind in ('hybrid batch arena M=12','batched verify M=2..12'):
            policy += f'VEGAJET_DS41_VERIFY: rank {i} {kind}\n'

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('unsafe fixture accepted')

    print('OFFLINE SYNTHETIC FIXTURES ONLY — not GIGA measurements', flush=True)
    for bad in (policy.replace('rank 2','rank 1'), policy.replace('M=12','M=6'), policy+' (serial verify)', policy.replace('head=fast','head=logits')):
        reject(lambda: grants(bad))
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        stack.callback(os.chdir,old)
        os.environ['TMPDIR'] = tmp
        for mode in ('kld',SPEED,'guard-stop'):
            path = Path(tmp)/mode
            path.mkdir()
            os.chdir(path)
            speed = mode!='kld'
            keys = None if speed else inputs(D)  # D is a finite fixture, NOT a real teacher
            cmd, env = launch(SPEED if speed else mode,'pack','binary','base',speed)
            need(('--dump-logits' in cmd)!=speed and ('1048576' in cmd)==speed and ('VJ_DS41_FITQ_T3' in env)==speed,'mode leakage')
            need(env['VJ_ALLOW_GPU']=='1' and cmd[cmd.index('--arena-gib')+1]=='30.2','launch flags')
            LOG.write_text(policy if speed else '')
            seen = []
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(SOCK)
                server.listen(1)

                def serve():
                    with server.accept()[0] as peer, peer.makefile('rb') as stream, LOG.open('a') as log:
                        for line in stream:
                            req = json.loads(line)
                            seen.append(req)
                            r = dict(ok=True)
                            if req['cmd']=='ping':
                                r.update(loaded=True,dspark_p_min_eval=True,s3_ikey_mx4=1)
                            elif req['cmd']=='shutdown':
                                if not speed:
                                    G.write_bytes(D.read_bytes())
                                r.update(shutdown=True)
                            else:
                                mri = req.get('mri',False)
                                r.update(tok_s=25,max_tmem_c=51,swapped=[],completion_tokens=req['n'],output_sha256='a'*64,
                                         prompt_tokens=12 if speed else keys[len(seen)-2][2],decode_ms=45 if mri else 40)
                                if speed:
                                    print('spec_cascade: zero-tax match mode',file=log)
                                    neural = int(req['n']==64)
                                    if mri:
                                        timing = '[ds41-verify-mri] route=verify '+' '.join(k+'=1.5' for k in hot.PHASES)
                                        print(timing,file=log)
                                        r['mri_lines'] = [timing]
                                        if neural:
                                            print('[vj-dspark-mri] submission=2 skipped: no rank-0 stamp buffer',file=log)
                                            print('[vegajet] dspark_prof: total=2.1 ms',file=log)
                                    print(f'spec_cascade: steps=1 accepted=1 verified=1 neural={neural}',file=log,flush=True)
                            peer.sendall((json.dumps(r)+'\n').encode())
                            if r.get('shutdown'):
                                break

                thread = threading.Thread(target=serve,daemon=True)
                thread.start()
                if mode=='guard-stop':
                    reject(lambda: session(cmd,keys,lambda tag: need(False,'mock denial')))
                else:
                    session(cmd,keys,lambda tag: None)
                thread.join(3)
                need(not thread.is_alive() and seen[0]=={'cmd':'ping'} and seen[-1]=={'cmd':'shutdown'}, 'unclean shutdown')
            if mode=='guard-stop':
                need(len(seen)==2,'eval after denial')
            elif speed:
                need(len(seen)==8 and [q['n'] for q in seen[1:-1]]==[64,64,64,64,128,128], 'speed plan')
                board()
                need(all(len(l.split('|'))==6 for l in Path('SCOREBOARD.md').read_text().splitlines()), 'score columns')
                LOG.write_text(LOG.read_text().replace('gpu_wait_ms=', 'missing=',1))
                reject(board)
            else:
                need(len(seen)==18 and all(q['n']==1 for q in seen[1:-1]) and [q['prompt'] for q in seen[1:-1]]==[k[1] for k in keys], 'dump contamination')
                report(D,keys)
                with G.open('ab') as extra:
                    extra.write(bytes(129280*4))
                reject(lambda: suite(G))
    print('PASS CPU only: two mock socket modes, real KLD reader/report (D fixture), ranked board, rank/serial/head/coverage/extra-row refusals, guard-stop shutdown')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('mode',nargs='?',choices=['kld',SPEED])
    p.add_argument('--pack',type=Path)
    p.add_argument('--guard',type=Path,help='owner admission executable: preload / eval TAG')
    p.add_argument('--out',help='fresh directory name under WORK')
    p.add_argument('--teacher',type=Path,default=TEACHER)
    p.add_argument('--label',choices=['E','H','GIGA'],default='GIGA')
    p.add_argument('--binary',type=Path,default=REPO/'build-gpu/vegajet')
    p.add_argument('--base',type=Path,help='pre-gated HSACO directory (default: adjacent hsaco)')
    p.add_argument('--fitq-t3',action='store_true')
    a = p.parse_args()
    if a.self_test:
        if a.mode:
            p.error('self-test is exclusive')
        self_test()
    elif not all((a.mode,a.pack,a.guard,a.out)):
        p.error('owner only: mode, --pack, --guard and --out are required')
    else:
        live(a)


if __name__=='__main__':
    main()
