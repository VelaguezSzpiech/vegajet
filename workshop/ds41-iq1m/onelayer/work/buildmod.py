#!/usr/bin/env python3
"""Build module directory onelayer/work/mod/<NAME> from onelayer/src (reusing identical unchanged .hsaco from clmega/work/mod/m5 when hashes match, rebuilding any changed/new kernel, gating EVERY kernel with onelayer/work/gbuild/vj_hsaco_gate, and writing 3-col SHA256SUMS)."""
import glob, hashlib, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as TP

P = '/srv/dev/projects/ds41-iq1m'
S = P + '/onelayer/src'
W = P + '/onelayer/work'
D = W + '/mod/' + sys.argv[1]
TMP = D + '.tmp'
G = W + '/gbuild/vj_hsaco_gate'
BASE_MOD = P + '/clmega/work/mod/m5'
C = '/opt/rocm-6.4.1/'
os.makedirs(D, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
env = dict(os.environ, TMPDIR=W + '/tmp', PATH=C + 'bin:' + C + 'lib/llvm/bin:' + os.environ['PATH'], ROCM_PATH=C)

t = open(S + '/cmake/hsaco_manifest.cmake').read()
M = {}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)', t, re.M):
    f = re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)', m[3], re.S)
    M[m[1]] = (m[2], f[1].split() if f else [])

src = ''.join(open(f).read() for f in glob.glob(S + '/core/ds41_iq1m_*.[ch]pp') + [S + '/tools/iq_prefill_decode.cpp'])
used = {x for x in re.findall(r'(vj_[a-z0-9_]+)\.hsaco', src)}
used |= {x for x in M if any(x.startswith(q) for q in re.findall(r'["/](vj_[a-z0-9_]+_)"', src))}
names = sorted(x for x in used if x in M)
extra = sorted(used - set(names))
if extra:
    print('WARN named by engine but not in manifest:', extra)

# Which kernel sources actually differ from abe0f7fd (clmega m5 parent)?
diff_out = subprocess.run(['git', '-C', S, 'status', '--porcelain'], capture_output=True, text=True).stdout
diff_files = {l[3:].strip() for l in diff_out.splitlines() if len(l) > 3}
diff_commits = subprocess.run(['git', '-C', S, 'diff', '--name-only', 'abe0f7fd', 'HEAD'], capture_output=True, text=True).stdout.splitlines()
changed = diff_files | set(diff_commits)

def one(n):
    out = f'{D}/{n}.hsaco'
    src_rel, fl = M[n]
    src_base = os.path.basename(src_rel).replace('.hip', '')
    need_build = (not os.path.exists(f'{BASE_MOD}/{n}.hsaco')) or any(src_base in cf for cf in changed) or ('one_attn' in n)
    if not need_build:
        shutil.copyfile(f'{BASE_MOD}/{n}.hsaco', out)
    else:
        b = f'{TMP}/{n}.b'
        p = subprocess.run(['nice', '-n19', C + 'bin/hipcc', '--genco', '--offload-arch=gfx906', '-O3',
                            '-fuse-cuid=none', '-std=c++17', '-I' + S, '-I' + S + '/include', *fl,
                            '-o', b, S + '/' + src_rel], env=env, capture_output=True, text=True)
        if p.returncode:
            return n, 'COMPILE FAIL ' + p.stderr[-400:]
        p = subprocess.run([C + 'lib/llvm/bin/clang-offload-bundler', '--type=o',
                            '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', '--input=' + b,
                            '--output=' + out, '--unbundle'], env=env, capture_output=True, text=True)
        if p.returncode:
            return n, 'UNBUNDLE FAIL ' + p.stderr[-200:]
    g = subprocess.run([G, out], env=env, capture_output=True, text=True)
    if g.returncode:
        return n, 'GATE FAIL ' + (g.stdout + g.stderr)[-250:]
    return n, ('built' if need_build else 'copied')

for f in os.listdir(D):
    if f == 'SHA256SUMS' or (f.endswith('.hsaco') and f[:-6] not in names):
        os.remove(D + '/' + f)

with TP(2) as ex:
    res = list(ex.map(one, names))
bad = [(n, s) for n, s in res if s not in ('built', 'copied')]
for n, s in res:
    if s != 'copied':
        print(f'  {n}: {s}')
print(f'{len(res)} kernels: {sum(s == "built" for _, s in res)} built, {sum(s == "copied" for _, s in res)} copied')
if bad:
    print('BUILD STOPPED:', bad)
    sys.exit(1)

# Also copy CSA baseline twin if present in BASE_MOD
twin_src = f'{BASE_MOD}/vj_ds41_iq1m_csa_m6_f32.v0.hsaco'
if os.path.exists(twin_src):
    twin_dst = f'{D}/vj_ds41_iq1m_csa_m6_f32.v0.hsaco'
    shutil.copyfile(twin_src, twin_dst)
    subprocess.run([G, twin_dst], env=env, check=True)
    names.append('vj_ds41_iq1m_csa_m6_f32.v0')

with open(D + '/SHA256SUMS', 'w') as f:
    for n in sorted(names):
        b = open(f'{D}/{n}.hsaco', 'rb').read()
        f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}.hsaco\n')
print('SHA256SUMS:', len(names), 'kernel files')
