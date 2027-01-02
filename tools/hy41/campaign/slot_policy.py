# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a private HTTP width to a single stock raw inventory, without changing defaults."""
import hashlib
from pathlib import Path
import re

PIN = 'cce020a878f98a50072985d7964c2172fcfea2d09402530ae333208d5600d576'
HOST = 'ceaa1d3d0fc7d1a6da40b13afc23839905f6e32361e157d10435ed1d05445fc3'
GUARD = 'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
TELEMETRY = '6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973'
RUNTIME = 'a56bd4cb237058b89936f317a0e668ea7beda681e5816653cd704b5886f7ebe1'
ROOT = Path('/srv/dev-bulk/builds/hy41/prod/live')
SEALS = {
    'live.sha256': PIN, 'telemetry.py': TELEMETRY,
    'server.py': 'c31ba0d85a50082dea7e7969830f12ad7b4c4ebee7dd34482fc176f488b6e222',
    'vegajet-run': 'c2f5001661fe9af04ad09ef38131f3acfb0f70939b3ec83e8228b7d48ce6ea72',
    'build/engines/hy41/runtime.sha256': RUNTIME,
    'build/engines/hy41/hy41_flash': HOST,
    'build/engines/hy41/guarded.py': GUARD,
    'build/engines/hy41/hy41_text.py': '94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644',
    'build/engines/hy41/tokenizer.json': '2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83',
    'build/engines/hy41/independent.py': '5e4598413253003e2473e5aa5b9b999769f615f5438bc61d8152b9ff00db2148',
    'build/engines/hy41/hy41_serve.py': 'b9a2ecadf9f8807de783ff7af95effeb3676406f518b6ffbcdc647ec4960046f',
}

def need(ok, detail):
    if not ok:
        raise ValueError(detail)

def is_value(x, y):
    return type(x) is type(y) and x == y

def width_of(a):
    w = getattr(a, 'slot_width', None)
    if getattr(a, 'pin', None) != PIN:
        need(w is None, 'private slots on a different inventory')
        return 1
    need(type(w) is int and w in (2, 4) and type(a.ctx) is int and a.ctx == 262144
         and a.overlay is False and a.reset is True and a.prefix_ram is False
         and type(a.trace) is int and a.trace == 2 and a.stage == 'protocol'
         and getattr(a, 'process', None) is None and getattr(a, 'hy41_decode', None) is None
         and getattr(a, 'g_replay', False) is False, 'invalid private raw mode')
    return w

def inventory(a, root):
    if width_of(a) == 1:
        return
    need(root.resolve() == root and not root.is_symlink(), 'untrusted slot root')
    for rel, expected in SEALS.items():
        p = root / rel
        need(p.resolve() == p and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == expected,
             'wrong private inventory ' + rel)

def health(h, width):
    need(type(width) is int and width in (1, 2, 4) and type(h) is dict
         and is_value(h.get('active_slots'), width), 'invalid active slot count')
    if width == 1:
        need(not {'inflight', 'target_only'}.intersection(h), 'unexpected multi-session health')
        return
    fields = dict(parked_slots=0, inflight=0, target_only=True, waiting=0, context=262144,
                  weights='stock', model='hy4.1-flash', status='ok')
    need(all(is_value(h.get(k), v) for k, v in fields.items()), 'wrong private service health')

def check_launch(a, report, plan, port):
    """Match both commands, including ordering and duplicates, on the optional path."""
    width = width_of(a)
    for record in (report, plan):
        need(type(record) is dict and is_value(record.get('slot_width'), None if width == 1 else width),
             'inconsistent private selector')
    launch = report['launch']
    outer = report['command']
    inner = launch['command']
    for argv in (outer, inner):
        need(type(argv) is list and all(type(arg) is str for arg in argv), 'invalid private command')
    if width == 1:
        need(launch['host'] != HOST and report['pack'] != PIN and 'slot_width' not in report
             and 'slot_width' not in plan and not any(arg.startswith(('--slot-width', '--chats'))
             for arg in outer + inner), 'unbound private selector')
        return
    need(type(port) is int and 1024 <= port <= 65535 and launch['host'] == HOST,
         'slot host or port mismatch')
    for record in (plan, report):
        need(all(is_value(record.get(k),v) for k,v in dict(stage='protocol', context=262144, trace=2,
             stock=True, reset=True, pack=PIN, weight_kind='stock', slot_width=width).items()),
             'wrong private report policy')
    expected = ['/srv/dev/projects/hy41-flash/card.sh','live',str(a.seconds),'30','--',
                str(ROOT/'serve.sh'),str(port),'262144','--stock','--reset-far-padding',
                '--trace-committed','2','--slot-width',str(width)]
    need(outer == plan['command'] == expected, 'wrong outer slot command')
    need(len(inner) == 19 and inner[1:6] == ['-IB',str(ROOT/'vegajet-run'),'serve','hy41','--model']
         and Path(inner[0]).resolve() == Path('/usr/bin/python3').resolve()
         and inner[7:] == ['--port',str(port),'--ctx','262144','--chats',str(width),
                           '--slot-width',str(width),'--stock','--trace-committed','2',
                           '--reset-far-padding'], 'wrong inner slot command')
    need(re.fullmatch('[a-f0-9]{32}', launch['job']) and launch['job'] == report['job'],
         'invalid private job')
