#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay real Q08 evidence and test the sealed validation packs without loading the model."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).absolute().parent))
import pack_full as P
from pack_full import V, file_sha, require, sha, strict_json

PAIR = 'de90a68fd122953af5e00704b2e926ba432b76936fedc1f744c0371ca11bd991'
PRIOR = '0efc9c517d7714d084b606d4016104269e66a73d4fabed836dcf7bf67812ba80'
CTX = (262144, 524288, 1048576)


def refused(message, fn, *args, error=ValueError, **kwargs):
    try:
        fn(*args, **kwargs)
    except error as ex:
        require(message in str(ex), f'wrong rejection {ex}')
        return
    raise AssertionError('missing rejection ' + message)


def replay(direct, evidence, work, lib):
    """Match both sets of DirectFile records to the pinned source and stock receipts."""
    proof = strict_json(V.frozen(evidence/'proof.json', P.VERIFIED))
    planes, tensors, stock = [V.frozen(evidence/name, proof['evidence'][name]).splitlines()
                             for name in ('planes.jsonl', 'tensors.jsonl', 'stock.stdout')]
    rows = list(map(strict_json, tensors))
    plan = V.instructions(rows)
    cmd = [str(work/'build/consumer'), 'probe', str(V.L.BASE), '-']
    env = V.view(work/'build', lib)
    meta = strict_json((direct/'probe.json').read_bytes())
    V.check_direct(direct, meta, env, cmd, plan)
    request = strict_json((direct/'plan.json').read_bytes())
    require(request['plan'] == sha(plan) and request['cmd'] == cmd and request['env'] == env and
            request['files'] == meta['files'] == proof['files'] and request['start'] == meta['start']
            and request['consumer'] == V.CONSUMER and request['loader'] == V.LOADER, 'probe plan')
    cursor = meta['start']
    for label in ('wrong-table', 'wrong-payload', 'native'):
        child = strict_json((direct/(label + '.json')).read_bytes())
        require(child['start'] > cursor, 'reordered or overlapping probe')
        cursor = child['end']
    hashes = (direct/'native.stdout').read_bytes().splitlines()
    require(len(hashes) == len(stock) == 5202 and len(planes) == 4863 and len(rows) == 339,
            'digest count')
    seen = filled = new_bytes = total = 0
    pins = strict_json((lib/'pins.json').read_bytes())['tensors']
    for i, row in enumerate(rows):
        name = row['name']
        require(row['source_sha256'] == row['direct_sha256'] == pins[name] == hashes[4863+i].decode()
                and row['stock_sha256'] == stock[4863+i].decode() and row['offset'] == total,
                'wrong whole tensor')
        total += row['size']
        for head in range(row['shape'][2]):
            h = strict_json(planes[seen])
            require(h['name'] == name and h['plane'] == head and row['prefix'] == h['bytes']
                    and h['source_sha256'] == h['direct_sha256'] == hashes[seen].decode()
                    and h['stock'] == h['restored_stock'] == stock[seen].decode()
                    and h['stock'] != h['source_sha256']
                    and h['historical'] == (h['stock'] if head else h['source_sha256']),
                    'wrong head')
            if head:
                filled += 1
                new_bytes += h['bytes']
            seen += 1
    require((total, seen, filled, new_bytes) == (V.N, 4863, 4524, 551276544), 'plane coverage')
    require(file_sha(direct/'probe.json') == proof['probe_sha256'], 'unbound external receipt')
    return dict(byte_count=total, planes=seen, whole_tensors=len(rows), additional_heads=filled,
                additional_bytes=new_bytes, reject_sha256=2)


def negative_receipts(work, lib):
    """Re-sign each altered leaf locally to test semantic validation under a changed recorder."""
    src = work/'probe/direct'
    def adjust(key, **overrides):
        return json.dumps({**strict_json((src/key).read_bytes()), **overrides}).encode()

    native = (src/'native.stdout').read_bytes()
    mixed = (src/'native.stderr').read_bytes().replace(b'3783942144', b'3232665600', 1)
    cases = [
        ('native.stderr', (V.START + '\n').encode(), 'missing final complete coverage'),
        ('native.stderr', mixed, 'missing final complete coverage'),
        ('native.stderr', (V.END + '\n' + V.START + '\n').encode(), 'missing final complete coverage'),
        ('native.json', adjust('native.json', env={}), 'unbound probe child'),
        ('native.json', adjust('native.json', returncode=97), 'unbound probe child'),
        ('wrong-payload.json', adjust('wrong-payload.json', start=0), 'unbound probe child'),
        ('wrong-table.stdout', native[:65], 'unexpected output after rejection'),
        ('request.txt', (src/'request.txt').read_bytes().splitlines(keepends=True)[0],
         'unexpected DirectFile controls'),
        ('plan.json', adjust('plan.json', consumer='0'*64), 'probe plan'),
        ('native.stdout', native[65:], 'digest count'),
        ('native.stdout', b'0'*64 + native[64:], 'wrong head'),
        ('native.stdout', native[:-65] + b'0'*64 + b'\n', 'wrong whole tensor'),
    ]
    with tempfile.TemporaryDirectory(dir=work, prefix='test-') as tmp:
        for index, (leaf, data, error) in enumerate(cases):
            direct = Path(tmp)/str(index)
            shutil.copytree(src, direct, copy_function=shutil.copyfile)
            for path in direct.iterdir():
                path.chmod(0o600)
            (direct/leaf).write_bytes(data)
            meta = strict_json((direct/'probe.json').read_bytes())
            meta['digests'][leaf] = sha(data)
            (direct/'probe.json').write_text(json.dumps(meta))
            refused(error, replay, direct, work/'verify/evidence', work, lib)
    return len(cases)


class Captured(Exception):
    pass


def intercept(cmd, *, env, pass_fds, stdin):
    raise Captured(cmd, env, pass_fds, stdin)


def adapter(pack, data, ctx, stock, view, override=None):
    """Use only the two pinned methods. No server, tokenizer, process or device is started."""
    tree = ast.parse(data[P.ADAPTER])
    methods = [m for cls in tree.body if isinstance(cls, ast.ClassDef)
               for m in cls.body if isinstance(m, ast.FunctionDef)
               and (cls.name, m.name) in (('Engine', 'start'), ('Handler', 'do_GET'))]
    cache, = [node for node in tree.body if isinstance(node, ast.Assign)
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'CACHE']
    require(len(methods) == 2 and ast.literal_eval(cache.value) == 'q5', 'adapter interface')
    mod = str(pack/P.REL)
    pipes = iter([(10, 11), (12, 13)])
    g = dict(H=mod, W=view, X=view+'/Hy4.1-flash-IQ3_S', NAME='hy4.1-flash',
             a=NS(engine=mod+'/hy41_flash', mod=mod, ctx=ctx, stock=stock, more=''),
             os=NS(environ=dict(override or {}), path=os.path, pipe=lambda: next(pipes)),
             subprocess=NS(Popen=intercept, DEVNULL=subprocess.DEVNULL),
             time=time, UP=time.time(), E=NS(context=ctx, waiting=0, gone=threading.Event(), last={}))
    exec(compile(ast.Module([cache, *methods], []), str(pack/P.ADAPTER), 'exec'), g)
    return g


def launch(g):
    try:
        g['start'](NS())
    except Captured as record:
        cmd, env, fds, stdin = record.args
        require(fds == (10, 13) and stdin == subprocess.DEVNULL, 'native pipes')
        require(cmd[0] == g['H']+'/hy41_flash' and cmd[cmd.index('--context')+1] == str(g['a'].ctx)
                and cmd[cmd.index('--cache')+1] == ('q8' if g['a'].ctx <= 262144 else 'q5')
                and cmd[cmd.index('--spec-conf')+1] == '0.80'
                and cmd[cmd.index('--arm')+1] == (Path(g['H'])/'arm.txt').read_text().strip(),
                'native controls')
        return [v.replace(g['H'], '$MOD').replace(g['W'], '$VIEW') for v in cmd], env
    raise AssertionError('native launch omitted')


def health(g):
    a = g['a']
    e = g['E']
    g['os'].environ['HY41_PULSE_SOCKET'] = 'test'
    for mode in ('ready', 'absent-frame', 'gone', 'loading'):
        if mode == 'gone':
            e.gone.set()
        else:
            e.gone.clear()
        e.context = 0 if mode == 'loading' else a.ctx
        frame = None if mode == 'absent-frame' else [48, 53, 115, 0, 1]
        g['heat'] = lambda: frame
        result = []
        g['do_GET'](NS(path='/health', reply=lambda code, obj: result.append((code, obj))))
        (code, obj), = result
        require(code == (200 if mode == 'ready' else 503)
                and obj['status'] == {'ready': 'ok', 'loading': 'loading'}.get(mode, 'unavailable')
                and obj['temperature'] == frame and obj['active_slots'] == 1
                and obj['context'] == e.context and obj['parked_slots'] == 0
                and obj['weights'] == ('stock' if a.stock else 'uncensored')
                and obj['overlay_sha256'] == (None if a.stock else V.TRUST['overlay.bin']),
                'health contract')


def reject_cli(pack, old, view):
    env = {'PATH': os.defpath, 'PYTHONDONTWRITEBYTECODE': '1', 'VEGAJET_HOME': str(pack)}
    cases = [(old, [], 'invalid pinned HY41 assets'), (old, ['--stock'], 'invalid pinned HY41 assets'),
             (view, ['--ctx', '1048704'], 'hy41 context must be a multiple'),
             (view, ['--chats', '4'], 'hy41 backend supports one active session')]
    for model, extra, message in cases:
        cmd = [sys.executable, '-IB', str(pack/'vegajet-run'), 'serve', 'hy41', '--dry-run',
               '--model', model, *extra]
        p = subprocess.run(cmd, env=env, capture_output=True, timeout=30)
        require(p.returncode == 1 and not p.stdout and message.encode() in p.stderr,
                f'wrong CLI rejection {p.stderr[:220]!r}')
    return len(cases)


def check_pack(root, work, arm, rec, lib, tier):
    fresh, mirror = [work/f'qa-{suffix}'/arm for suffix in ('a2', 'b2')]
    subpath, pin = P.PARENTS[arm]
    parent = root/subpath
    before = P.read_pack(parent, pin)
    assets = strict_json(before[P.ASSETS])
    old = assets['model']
    view = P.model_view(lib, assets, False)
    refused('', P.model_view, lib, assets, True, error=FileExistsError)
    data = P.read_pack(fresh, rec['seal'])
    require(data == P.read_pack(mirror, rec['seal']) == P.prepare(before, work, lib, tier, view)
            and rec['parent'] == pin and rec['model'] == str(view) and rec['loader'] == V.LOADER,
            'irreproducible QA pack')
    for leaf in data:
        modes = {stat.S_IMODE((p/leaf).stat().st_mode) for p in (parent, fresh, mirror)}
        require(len(modes) == 1, 'pack mode mismatch')
    refused('wrong pack digest', P.read_pack, fresh, pin)
    refused('unknown parent reader', P.prepare, data, work, lib, tier, view)
    refused('unidentified parent adapter', P.adapt, data[P.ADAPTER], lib, tier)
    refused('adapter does not match the pinned base', P.adapt,
            before[P.ADAPTER].replace(b'X = W +', b'X = OTHER +'), lib, tier)
    require(rec['checks'] == P.staged_check(fresh, view), 'dry-run parity')
    ncli = reject_cli(fresh, old, str(view))
    launches = rejects = 0
    for ctx in CTX:
        for stock in (False, True):
            g = adapter(fresh, data, ctx, stock, str(view))
            cmd, env = launch(g)
            baseline, settings = launch(adapter(parent, before, ctx, stock, old))
            require(cmd == baseline, 'native command changed')
            fixed = {k: v for k, v in settings.items() if k.startswith('VJ_')}
            if not stock:
                fixed.update(LD_PRELOAD=str(fresh/P.SO), HY41_OVERLAY_DIR=str(tier),
                             HY41_OVERLAY_NEED='1', HY41_OVERLAY_BASE=str(view/V.L.BASE.name),
                             HY41_OVERLAY_BIN_SHA256=V.TRUST['overlay.bin'],
                             HY41_OVERLAY_TSV_SHA256=V.TRUST['overlay.tsv'])
                require(Path(fixed['HY41_OVERLAY_BASE']).samefile(V.L.BASE), 'wrong base')
            require(env == fixed, 'unplanned preload or VJ controls')
            health(g)
            launches += 1
            for key in ('LD_PRELOAD', 'HY41_OVERLAY_BIN_SHA256', 'HY41_OVERLAY_UNKNOWN'):
                contaminated = adapter(fresh, data, ctx, stock, str(view), {key: 'altered'})
                refused('unexpected inherited weight override', launch, contaminated, error=SystemExit)
                rejects += 1
            if not stock:
                refused('unexpected quality pack identity', launch,
                        adapter(fresh, data, ctx, stock, old), error=SystemExit)
                altered = adapter(fresh, data, ctx, stock, str(view))
                altered['a'].engine = str(parent/P.REL/'hy41_flash')
                refused('unexpected quality pack identity', launch, altered, error=SystemExit)
                rejects += 2
    require(before == P.read_pack(parent, pin) and data == P.read_pack(fresh, rec['seal']),
            'mutation during tests')
    return dict(arm=arm, seal=rec['seal'], reproducible_files=len(data), dry_runs=launches,
                command_comparisons=launches, health_cases=launches*4, weight_rejections=rejects,
                cli_rejections=ncli, pack_rejections=5)


def main(root):
    require(root.is_absolute() and not os.getenv('GPUQ_JOB_ID') and os.getuid(), 'offline user only')
    work = root/'q08-eval'
    lib, tier = P.identity(work)
    proof, mirror = [V.frozen(work/f'qa-{suffix}/proof.json', PAIR) for suffix in ('a2', 'b2')]
    pair = strict_json(proof)
    require(proof == mirror and pair['source_sha256'] == file_sha(Path(P.__file__))
            and pair['validation_only'] is True and pair['device_tested'] is False,
            'invalid pack provenance')
    for suffix in ('a1', 'b1'):
        prior = strict_json(V.frozen(work/f'qa-{suffix}/proof.json', PRIOR))
        require(prior['source_sha256'] == file_sha(work/'source-a1/pack_full.py')
                and {**prior, 'source_sha256': pair['source_sha256']} == pair,
                'different output after pin derivation change')
    record = replay(work/'probe/direct', work/'verify/evidence', work, lib)
    record['receipt_rejections'] = negative_receipts(work, lib)
    refused('use a fresh QA build directory', P.derive, root, work/'qa-a2')
    record['detected_existing_output'] = True
    record['packs'] = [check_pack(root, work, arm, pair['arms'][arm], lib, tier) for arm in P.PARENTS]
    require(P.identity(work) == (lib, tier), 'input identity drift')
    print(json.dumps(dict(record, cpu_only=True, validation_only=True, device_results=False),
                     sort_keys=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('root', type=Path)
    os.umask(0o077)
    main(parser.parse_args().root)
