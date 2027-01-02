#!/usr/bin/env python3
# Build the modules loaded by work/tp3_body.cpp from the manifest flags, gate each
# object, compile the host probe and write SHA256SUMS (one source for list+manifest).
import hashlib, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as TP

W = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(W, '..', 'src'))
OUT = os.path.join(W, 'tp3_hs')
TMP = OUT + '.tmp'
TC = '/srv/dev/opt/therock-7.12'
GATEBIN = os.path.join(W, 'gatebin')

texts = []
for fn in ('tp3_body.cpp', '../src/core/offload/ds41_dspark_body.hpp'):
    p = os.path.join(W, fn)
    if os.path.exists(p):
        texts.append(open(p).read())
mods = []
for text in texts:
    for n in re.findall(r'(vj_[a-z0-9_]+)\.hsaco', text):
        if n not in mods:
            mods.append(n)
manifest = open(os.path.join(SRC, 'cmake/hsaco_manifest.cmake')).read()
info = {}
for m in re.finditer(r'vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)', manifest):
    name, src, rest = m.group(1), m.group(2), m.group(3)
    fm = re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)', rest, re.S)
    info[name] = (src, fm.group(1).split() if fm else [])
missing = [n for n in mods if n not in info]
if missing:
    sys.exit('modules missing from manifest: %s' % missing)

# Strict-gate limits from CMakeLists.txt (same per-module gate as the engine build).
gate = {
    'vj_kfd_base': (48, 512, None),
    'vj_dspark_ultra_v2': (48, 16384, 'vj_dspark_ultra_v2.kernargs'),
    'vj_dspark_v5_moe': (40, 9600, 'vj_dspark_v5_moe.kernargs'),
    'vj_dspark_attn_rp': (40, 1024, 'vj_dspark_attn_rp.kernargs'),
    'vj_dspark_gemv': (40, 512, 'vj_dspark_gemv.kernargs'),
    'vj_dspark_glue': (40, 512, 'vj_dspark_glue.kernargs'),
    'vj_dspark_hc_site': (40, 256, 'vj_dspark_hc_site.kernargs'),
    'vj_dspark_hc_fn': (40, 512, 'vj_dspark_hc_fn.kernargs'),
    'vj_dspark_misc': (40, 512, 'vj_dspark_misc.kernargs'),
    'vj_dspark_tp3_ar': (40, 512, 'vj_dspark_tp3_ar.kernargs'),
    'vj_dspark_tp3_ar_post': (40, 512, 'vj_dspark_tp3_ar_post.kernargs'),
    'vj_dspark_fp8': (40, 6144, 'vj_dspark_fp8.kernargs'),
    'vj_dspark_ring': (40, 256, 'vj_dspark_ring.kernargs'),
}
for n in mods:
    if n not in gate:
        sys.exit('no gate limits for %s' % n)

if os.path.isdir(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP)

def one(n):
    src, flags = info[n]
    bundle = os.path.join(TMP, n + '.bundle')
    out = os.path.join(TMP, n + '.hsaco')
    env = dict(os.environ, TMPDIR=os.path.join(W, 'gtmp'))
    os.makedirs(env['TMPDIR'], exist_ok=True)
    p = subprocess.run(['nice', '-n19', TC + '/bin/hipcc', '--genco', '--offload-arch=gfx906', '-O3',
                        '-fuse-cuid=none', '-std=c++17', '-I' + SRC, '-I' + SRC + '/include', *flags,
                        '-o', bundle, os.path.join(SRC, src)], env=env, capture_output=True, text=True)
    if p.returncode:
        return n, 'COMPILE FAIL ' + p.stderr[-300:]
    p = subprocess.run([TC + '/lib/llvm/bin/clang-offload-bundler', '--type=o',
                        '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', '--input=' + bundle,
                        '--output=' + out, '--unbundle'], env=env, capture_output=True, text=True)
    if p.returncode:
        return n, 'UNBUNDLE FAIL ' + p.stderr[-200:]
    vgpr, lds, km = gate[n]
    cmd = ['python3', '-B', os.path.join(SRC, 'tools/vj_strict_gate.py'), '--max-vgpr', str(vgpr),
           '--max-lds', str(lds), '--gate-bin-dir', GATEBIN, '--skip-manifest', '--src',
           os.path.join(SRC, src)]
    if km:
        cmd += ['--kernarg-map', os.path.join(SRC, 'ops/kernels', km)]
    cmd.append(out)
    g = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if g.returncode:
        return n, 'GATE FAIL ' + (g.stdout + g.stderr)[-300:]
    return n, 'ok'

with TP(2) as ex:
    res = list(ex.map(one, mods))
bad = [(n, s) for n, s in res if s != 'ok']
for n, s in res:
    print('%-24s %s' % (n, s))
if bad:
    sys.exit(1)

# Install the fresh objects and write the three-column manifest (sha, bytes, name).
old = OUT + '.old'
if os.path.isdir(old):
    shutil.rmtree(old)
if os.path.isdir(OUT):
    os.rename(OUT, old)
os.rename(TMP, OUT)
if os.path.isdir(old):
    shutil.rmtree(old)
with open(os.path.join(OUT, 'SHA256SUMS'), 'w') as f:
    for n in mods:
        b = open(os.path.join(OUT, n + '.hsaco'), 'rb').read()
        f.write('%s %d %s.hsaco\n' % (hashlib.sha256(b).hexdigest(), len(b), n))
print('SHA256SUMS: %d modules' % len(mods))

# Host probe
kfdobj = [os.path.join(W, 'kfdobj', x) for x in sorted(os.listdir(os.path.join(W, 'kfdobj')))
          if x.endswith('.o')]
probe_bin = os.path.join(W, 'tp3_body')
for srcn, outn in (('tp3_body.cpp', 'tp3_body'), ('body_card.cpp', 'body_card')):
    srcp = os.path.join(W, srcn)
    if not os.path.exists(srcp):
        continue
    outb = os.path.join(W, outn)
    p = subprocess.run(['g++', '-std=c++17', '-O2', '-I' + SRC, '-I' + SRC + '/include',
                        srcp, *kfdobj, '-o', outb + '.tmp', '-lpthread'],
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit('probe compile FAIL ' + srcn + ': ' + p.stderr[-1000:])
    os.replace(outb + '.tmp', outb)
    print('built', outb)
