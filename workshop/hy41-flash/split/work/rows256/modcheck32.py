#!/usr/bin/env python3
"""modcheck.py build SRC MODDIR [CACHE]   builds every module of MODULES from SRC (or takes it from CACHE when source and recipe hash are the same) and writes MODDIR/SOURCES.tsv
modcheck.py check SRC MODDIR            refuses (rc 1) if a module is missing, unlisted, changed, or built from another source, recipe or compiler than SRC has now
modcheck.py probe SRC MODDIR            for folders without SOURCES.tsv: builds everything again and compares byte for byte (found 2 stale modules in engine_v8 to v14)
modcheck.py hash SRC MODULE             source hash of one module
Source hash = sha256 over recipe, compiler version and every file the kernel includes with quotes, found recursively, with its path in the tree."""
import hashlib, os, re, shutil, subprocess, sys
ROCM, ROCK = '/opt/rocm-6.4.1', '/srv/dev/opt/therock-7.12'
FAST = '-ffp-contract=fast -Wno-pass-failed -I{S} -I{S}/ops/kernels -mllvm -disable-machine-licm'
OFF = '-ffp-contract=off -std=c++17 -I{S} -x hip'
MODULES = {'vj_kfd_base': (ROCM, OFF), 'vj_hy41_step': (ROCK, OFF)}
for m in 'pq_cache pq_expert pq_gemm prefill_attn prefill_expert prefill_gemm prefill_moe prefill_rows2 prefill_split prefill_step prefill_tiles prefill_sites_v1 prefill_dense prefill_vals prefill_relay prefill_wide prefill_sites_v2 prefill_score prefill_vals_same prefill_small prefill_rows128 prefill_rows256'.split(): MODULES['vj_hy41_' + m] = (ROCM, FAST)
def sha(b): return hashlib.sha256(b).hexdigest()
def files(S, m):
    seen, todo = {}, ['ops/kernels/%s.hip' % m]
    while todo:
        f = os.path.normpath(todo.pop())
        if f in seen: continue
        b = open(os.path.join(S, f), 'rb').read(); seen[f] = sha(b)
        for i in re.findall(rb'^\s*#\s*include\s*"([^"]+)"', b, re.M):
            i = i.decode(); c = [x for x in (os.path.join(os.path.dirname(f), i), i, 'ops/kernels/' + i) if os.path.exists(os.path.join(S, x))]
            if not c: sys.exit('modcheck: %s includes %s, which is not in the tree' % (f, i))
            todo.append(c[0])
    return seen
def version(comp, memo={}):
    if comp not in memo: memo[comp] = subprocess.run([comp + '/bin/hipcc', '--version'], capture_output=True, text=True).stdout
    return memo[comp]
def source(S, m):
    comp, flags = MODULES[m]; f = files(S, m); return sha(('%s\n%s\n%s\n' % (comp, version(comp), flags) + ''.join('%s %s\n' % x for x in sorted(f.items()))).encode())
def compile(S, m, out):
    comp, flags = MODULES[m]; S = os.path.realpath(S); b = '%s.%d.bundle' % (out, os.getpid()); t = out + '.%d' % os.getpid()
    r = subprocess.run([comp + '/bin/hipcc', '--genco', '--offload-arch=gfx906', '-fuse-cuid=none', '-O3'] + flags.replace('{S}', S).split() + ['-o', b, 'ops/kernels/%s.hip' % m], cwd=S, capture_output=True, text=True)
    if r.returncode: sys.exit('modcheck: %s does not compile\n%s' % (m, r.stderr[-2000:]))
    u = next(p for p in (comp + '/lib/llvm/bin', comp + '/llvm/bin') if os.path.exists(p + '/clang-offload-bundler'))
    subprocess.run([u + '/clang-offload-bundler', '--type=o', '--unbundle', '--input=' + b, '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', '--output=' + t], check=True); os.unlink(b); os.rename(t, out)
def listed(D): return {l.split('\t')[0]: l.rstrip('\n').split('\t') for l in open(D + '/SOURCES.tsv') if not l.startswith('#')}
def main():
    what, S = sys.argv[1:3]
    if what == 'hash': return print(source(S, sys.argv[3]))
    D = sys.argv[3]; here = sorted(f[:-6] for f in os.listdir(D) if f.endswith('.hsaco')) if os.path.isdir(D) else []; bad = 0
    if what == 'build':
        C = sys.argv[4] if len(sys.argv) > 4 else D + '/../modcache'; os.makedirs(D, exist_ok=True); os.makedirs(C, exist_ok=True); rows = []
        for m in MODULES:
            if not os.path.exists('%s/ops/kernels/%s.hip' % (S, m)): sys.exit('modcheck: no source for ' + m)
            h = source(S, m); c = '%s/%s.%s.hsaco' % (C, m, h[:16]); new = not os.path.exists(c)
            if new: compile(S, m, c)
            shutil.copyfile(c, '%s/%s.hsaco' % (D, m)); s = sha(open(c, 'rb').read()); rows.append((m, h, s)); print('%s source %s module %s%s' % (m, h[:8], s[:8], ' built' if new else ''), flush=True)
        with open(D + '/SOURCES.tsv.n', 'w') as f: f.write('#module\tsource\tmodule sha256\n' + ''.join('\t'.join(r) + '\n' for r in rows))
        os.rename(D + '/SOURCES.tsv.n', D + '/SOURCES.tsv'); return check(S, D)
    if what == 'check': return check(S, D)
    if what == 'probe':
        T = D + '/../probe'; os.makedirs(T, exist_ok=True)
        for m in here:
            compile(S, m, '%s/%s.hsaco' % (T, m)); same = open('%s/%s.hsaco' % (T, m), 'rb').read() == open('%s/%s.hsaco' % (D, m), 'rb').read(); bad += not same; print(m, 'matches its source' if same else 'STALE: does not match its source', flush=True)
        shutil.rmtree(T); sys.exit(bool(bad))
    sys.exit(2)
def check(S, D):
    here = {f[:-6] for f in os.listdir(D) if f.endswith('.hsaco')}; bad = []
    if not os.path.exists(D + '/SOURCES.tsv'): sys.exit('MODCHECK REFUSED: %s has no SOURCES.tsv, nobody knows what its modules were built from' % D)
    t = listed(D)
    for m in sorted(here | set(t)):
        if m not in here: bad.append(m + ' is listed but missing'); continue
        if m not in t: bad.append(m + ' is not listed'); continue
        if m not in MODULES: bad.append(m + ' has no recipe'); continue
        if sha(open('%s/%s.hsaco' % (D, m), 'rb').read()) != t[m][2]: bad.append(m + ' is not the file that was built')
        try: h = source(S, m)
        except (SystemExit, OSError) as e: bad.append('%s: %s' % (m, e)); continue
        if h != t[m][1]: bad.append('%s is stale: built from source %s, the source now is %s' % (m, t[m][1][:8], h[:8]))
    for b in bad: print('MODCHECK', b)
    print('MODCHECK %s: %d modules' % ('REFUSED' if bad else 'PASS', len(here))); sys.exit(bool(bad))
main()
