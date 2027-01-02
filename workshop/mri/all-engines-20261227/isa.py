#!/usr/bin/env python3
"""isa.py OUTDIR HSACO_OR_DIR...  Static atomic level of the kernels: kernels_isa.csv (one row per kernel) and isa.csv.gz (one row per instruction)."""
import csv, gzip, os, re, subprocess, sys
OBJDUMP = '/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump'
READELF = '/opt/rocm/llvm/bin/llvm-readelf'
CLASSES = [('vmem_load', r'(global|flat|scratch|buffer|tbuffer|image)_load'), ('vmem_store', r'(global|flat|scratch|buffer|tbuffer|image)_store'),
           ('vmem_atomic', r'(global|flat|buffer)_atomic'), ('lds', r'ds_'), ('smem', r's_(load|buffer|store|dcache|memtime)'), ('wait_sync', r's_(waitcnt|barrier|sleep|sendmsg)'),
           ('branch', r's_(c?branch|setpc|swappc|endpgm)'), ('valu_matrix', r'v_(mac|mad|fma|fmac|dot)'), ('valu', r'v_'), ('salu', r's_'), ('other', r'')]
META = {'.vgpr_count': 'vgpr', '.sgpr_count': 'sgpr', '.group_segment_fixed_size': 'lds_bytes', '.private_segment_fixed_size': 'scratch_bytes',
        '.kernarg_segment_size': 'kernarg_bytes', '.max_flat_workgroup_size': 'max_wg', '.vgpr_spill_count': 'vgpr_spills', '.sgpr_spill_count': 'sgpr_spills'}

def meta(path):
    text = subprocess.run([READELF, '--notes', path], capture_output=True, text=True, check=True).stdout
    out = {}
    for block in re.split(r'^  - ', text, flags=re.M)[1:]:
        name = re.search(r'^    \.name:\s+(\S+)', block, re.M)
        if name:
            out[name.group(1).strip("'\"")] = {v: m.group(1) for k, v in META.items() if (m := re.search(r'^    ' + re.escape(k) + r':\s+(\d+)', block, re.M))}
    return out

def main(out, roots):
    files = sorted({f if os.path.isfile(f) else os.path.join(d, n) for f in roots for d, _, ns in (os.walk(f) if os.path.isdir(f) else [(os.path.dirname(f), [], [os.path.basename(f)])]) for n in ns if (os.path.isfile(f) or n.endswith('.hsaco'))})
    os.makedirs(out, exist_ok=True)
    cols = ['object', 'kernel'] + list(META.values()) + ['code_bytes', 'instructions'] + [c for c, _ in CLASSES]
    rows = []
    with gzip.open(os.path.join(out, 'isa.csv.gz'), 'wt', newline='') as g:
        w = csv.writer(g); w.writerow(['object', 'kernel', 'address', 'mnemonic', 'class', 'operands'])
        for f in files:
            m = meta(f); r = None
            dis = subprocess.run([OBJDUMP, '-d', '--mcpu=gfx906', f], capture_output=True, text=True, check=True).stdout
            for line in dis.splitlines():
                head = re.match(r'[0-9a-f]+ <(.+)>:$', line)
                if head:
                    if head.group(1) in m:
                        r = dict.fromkeys(cols, 0); r.update(object=f, kernel=head.group(1), **m[head.group(1)]); rows.append(r)
                    continue  # branch labels inside a kernel keep r
                ins = re.match(r'\t(\S+)\s*(.*?)\s*// ([0-9A-F]+):((?: [0-9A-F]{8})+)', line)
                if ins and r:
                    op, args, addr, words = ins.groups()
                    cls = next(c for c, rx in CLASSES if re.match(rx, op))
                    r[cls] += 1; r['instructions'] += 1; r['code_bytes'] += 4 * len(words.split())
                    w.writerow([f, r['kernel'], addr.lstrip('0'), op, cls, args])
                    if op == 's_endpgm': pass
    with open(os.path.join(out, 'kernels_isa.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, cols); w.writeheader(); w.writerows(rows)
    print(f'{len(files)} objects, {len(rows)} kernels, {sum(r["instructions"] for r in rows)} instructions -> {out}')

main(sys.argv[1], sys.argv[2:])
