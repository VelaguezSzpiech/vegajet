#!/usr/bin/env python3
"""Build all required HSACO modules from prefill2/src into OUTDIR using -j2 and nice 19, caching unchanged .hsaco files."""
import hashlib, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as TP

S = '/srv/dev/projects/ds41-iq1m/prefill2/src'
D = os.path.abspath(sys.argv[1])
G = os.path.abspath(sys.argv[2])
CACHE = '/srv/dev/projects/ds41-iq1m/prefill2/work/mod_cache'
C = '/opt/rocm-6.4.1/'
W = D + '.tmp'
os.makedirs(D, exist_ok=True)
os.makedirs(W, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
env = dict(os.environ,
           TMPDIR='/srv/dev/projects/ds41-iq1m/prefill2/work/tmp',
           PATH=C + 'bin:' + C + 'lib/llvm/bin:' + os.environ['PATH'],
           ROCM_PATH=C)
os.makedirs(env['TMPDIR'], exist_ok=True)

t = open(S + '/cmake/hsaco_manifest.cmake').read()
M = {}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)', t, re.M):
    f = re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)', m[3], re.S)
    M[m[1]] = (m[2], f[1].split() if f else [])

fs = ['core/ds41_iq1m_kfd_backend.cpp', 'core/ds41_iq1m_runtime.cpp', 'core/ds41_iq1m_prefill_engine.hpp',
      'core/ds41_iq1m_prefill_m6.hpp', 'core/ds41_iq1m_prefill_flow_m6.hpp', 'tools/iq_prefill_decode.cpp',
      'core/ds41_iq1m_tile.hpp']
s = '\n'.join(open(S + '/' + f).read() for f in fs if os.path.exists(S + '/' + f))
mods = set(m[:-6] for m in re.findall(r'([A-Za-z0-9_]+\.hsaco)"', s))
mods.update(n for n in M if n.startswith(('vj_ds41_iq1m_gu_m6s1_f32_', 'vj_ds41_tile_')))
mods.add('vj_ds41_iq1m_prefill_hc8')
sel = sorted((n, M[n]) for n in mods if n in M)
print('building', len(sel), 'modules from manifest', flush=True)

def deps_hash(src, fl):
    h = hashlib.sha256()
    h.update((' '.join(fl) + '\n' + src + '\n').encode())
    seen = set()
    def visit(p):
        if p in seen or not os.path.isfile(p):
            return
        seen.add(p)
        data = open(p, 'rb').read()
        h.update(p.encode() + b'\0' + data + b'\0')
        for inc in re.findall(rb'#include\s+"([^"]+)"', data):
            inc_s = inc.decode('utf-8', 'ignore')
            for base in (S, S + '/include', os.path.dirname(p)):
                cand = os.path.normpath(os.path.join(base, inc_s))
                if os.path.isfile(cand):
                    visit(cand)
                    break
    visit(os.path.join(S, src))
    return h.hexdigest()[:24]

def one(item):
    n, (src, fl) = item
    out = f'{D}/{n}.hsaco'
    key = deps_hash(src, fl)
    cached = f'{CACHE}/{n}.{key}.hsaco'
    if os.path.isfile(cached) and os.path.getsize(cached) > 0:
        shutil.copy2(cached, out)
    else:
        b = f'{W}/{n}.b'
        p = subprocess.run(
            ['nice', '-n19', C + 'bin/hipcc', '--genco', '--offload-arch=gfx906', '-O3', '-fuse-cuid=none',
             '-std=c++17', '-I' + S, '-I' + S + '/include', *fl, '-o', b, S + '/' + src],
            env=env, capture_output=True, text=True)
        if p.returncode:
            return n, 'COMPILE FAIL ' + p.stderr[-500:]
        p = subprocess.run(
            [C + 'lib/llvm/bin/clang-offload-bundler', '--type=o',
             '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', '--input=' + b, '--output=' + out, '--unbundle'],
            env=env, capture_output=True, text=True)
        if p.returncode:
            return n, 'UNBUNDLE FAIL ' + p.stderr[-300:]
        shutil.copy2(out, cached)
    g = subprocess.run([G, out], env=env, capture_output=True, text=True)
    if g.returncode:
        return n, 'gate FAIL ' + (g.stdout + g.stderr)[-300:]
    return n, 'ok'

with TP(2) as ex:
    r = list(ex.map(one, sel))
bad = [(n, st) for n, st in r if st != 'ok']
for n, st in bad[:10]:
    print(n, st)
with open(D + '/SHA256SUMS', 'w') as f:
    for n in sorted(os.listdir(D)):
        if not n.endswith('.hsaco'):
            continue
        b = open(D + '/' + n, 'rb').read()
        f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}\n')
shutil.rmtree(W, ignore_errors=True)
print(len(r), 'kernels,', len(bad), 'failed', flush=True)
sys.exit(1 if bad else 0)
