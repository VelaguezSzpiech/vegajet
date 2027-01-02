"""The checks every engine shares before a card run. They read files only: no card, no change. Used by vj and by the engines' card.sh."""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
INPUTS = ('.gguf', '.gguf_file', '.place', '.hsaco', '.co')          # a program cannot create these itself
SETS = {'VJ_ALLOW_GPU', 'VJ_VA_SLIDE', 'VJ_QUEUE_FLUSH', 'VJ_GPU_DEVICES', 'VJ_LANE', 'VJ_HY41_LOAD'}   # set for every run, not every program knows them
BIG = 64 << 20                                                       # larger files: name and size only, hashing a model takes minutes


def _is_elf(path):
    """True for a real ELF file. Synthetic fixture files without the magic are left alone."""
    try:
        with open(path, 'rb') as f:
            return f.read(4) == b'\x7fELF'
    except OSError:
        return False


def _llvm_tool(name):
    """Find llvm-readelf/llvm-objdump without assuming one ROCm checkout layout."""
    explicit = os.environ.get('VJ_LLVM_BIN')
    if explicit:
        p = Path(explicit) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    p = shutil.which(name)
    if p:
        return p
    roots = []
    for key in ('VEGAJET_ROCM_PATH', 'VJ_THEROCK'):
        if os.environ.get(key):
            roots.append(Path(os.environ[key]))
    roots += [Path('/srv/dev/opt/therock-7.12'), Path('/opt/therock-7.12'),
              Path('/opt/rocm'), Path('/usr/lib/llvm')]
    for root in roots:
        for sub in ('lib/llvm/bin', 'llvm/bin', 'bin', 'bin/llvm'):
            p = root / sub / name
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return None


def _parse_amdhsa_metadata(text):
    """Parse the scalar per-kernel fields from llvm-readelf --notes output."""
    at = text.find('amdhsa.kernels:')
    if at < 0:
        return []
    body = text[at + len('amdhsa.kernels:'):]
    nxt = re.search(r'^amdhsa\.', body, re.M)
    if nxt:
        body = body[:nxt.start()]
    fields = {
        'vgpr_count': ('vgpr', int),
        'sgpr_count': ('sgpr', int),
        'private_segment_fixed_size': ('scratch', int),
        'vgpr_spill_count': ('vgpr_spill', int),
        'sgpr_spill_count': ('sgpr_spill', int),
        'wavefront_size': ('wavefront', int),
        'group_segment_fixed_size': ('lds', int),
        'kernarg_segment_size': ('kernarg', int),
    }
    kernels, cur = [], None
    for raw in body.splitlines():
        if re.match(r'^  -\s+', raw):
            if cur and cur.get('name'):
                kernels.append(cur)
            cur = {'name': '', 'vgpr': 0, 'sgpr': 0, 'scratch': 0, 'vgpr_spill': 0,
                   'sgpr_spill': 0, 'wavefront': None, 'lds': 0, 'kernarg': None}
            line = re.sub(r'^  -\s+', '', raw).strip()
            m = re.match(r'^\.([A-Za-z0-9_]+):\s*(.*)$', line)
            if m and m.group(1) == 'name':
                cur['name'] = m.group(2).strip().strip('"\'')
        elif cur is not None:
            if not raw.strip():
                continue
            indent = len(raw) - len(raw.lstrip(' '))
            if indent > 4:
                continue
            m = re.match(r'^\s*\.([A-Za-z0-9_]+):\s*(.*)$', raw)
            if not m:
                continue
            key, val = m.group(1), m.group(2).strip()
            if key == 'name':
                cur['name'] = val.strip('"\'')
            elif key in fields:
                name, typ = fields[key]
                try:
                    cur[name] = typ(val, 0) if typ is int else typ(val)
                except ValueError:
                    pass
    if cur and cur.get('name'):
        kernels.append(cur)
    return kernels


def _parse_symbol_sizes(text):
    sizes = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == 'FUNC':
            try:
                size = int(parts[2], 0)
            except ValueError:
                try:
                    size = int(parts[2], 10)
                except ValueError:
                    continue
            sizes[parts[7]] = size
    return sizes


def _parse_bfe_counts(text):
    counts, cur = {}, None
    for line in text.splitlines():
        m = re.match(r'^[0-9a-fA-F]+\s+<([^>]+)>:', line)
        if m:
            cur = m.group(1)
            counts.setdefault(cur, 0)
            continue
        if cur is not None and re.search(r'\bs_bfe_i64\b', line):
            counts[cur] += 1
    return counts


def _find_strict_gate():
    cands = [os.environ.get('VJ_STRICT_GATE')]
    if os.environ.get('VJ_REPO'):
        cands.append(os.path.join(os.environ['VJ_REPO'], 'tools', 'vj_strict_gate.py'))
    cands.append('/srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py')
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def strict_gate_hsaco(path, max_vgpr=48, warn_vgpr=40, max_code_bytes=24576):
    """Fast (<2 s) CPU-only ISA/ELF gate for a gfx906 .hsaco -> (errors, notes).

    Checks every kernel's AMDHSA metadata (no scratch, no VGPR/SGPR spills, VGPR <= max_vgpr,
    Wave64, .text <= max_code_bytes) and disassembly for s_bfe_i64. Uses llvm-readelf and
    llvm-objdump; falls back to tools/vj_strict_gate.py when those tools are unavailable.
    """
    p = Path(path)
    errors, notes = [], []
    if not p.is_file():
        return [f'{p}: does not exist'], notes
    if p.stat().st_size == 0:
        return [f'{p}: is empty'], notes
    if not _is_elf(p):
        return [f'{p}: not an ELF file'], notes

    readelf = _llvm_tool('llvm-readelf')
    objdump = _llvm_tool('llvm-objdump')
    if not readelf or not objdump:
        gate = _find_strict_gate()
        if gate:
            try:
                r = subprocess.run([sys.executable, '-B', gate, '--skip-manifest',
                                    '--max-vgpr', str(max_vgpr), str(p)],
                                   capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired) as e:
                return [f'{p}: strict gate failed to run: {e}'], notes
            out = (r.stdout or '') + (r.stderr or '')
            if r.returncode:
                hits = [l.strip() for l in out.splitlines() if 'FAIL' in l or 'ERROR' in l]
                errors.extend(hits or [out.strip()[-400:] or f'vj_strict_gate rc={r.returncode}'])
            return errors, notes
        return [f'{p}: neither llvm-readelf/llvm-objdump nor vj_strict_gate.py is available'], notes

    try:
        notes_r = subprocess.run([readelf, '--notes', str(p)], capture_output=True,
                                 text=True, errors='replace', timeout=10)
        syms_r = subprocess.run([readelf, '--symbols', str(p)], capture_output=True,
                                text=True, errors='replace', timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [f'{p}: llvm-readelf failed: {e}'], notes
    if notes_r.returncode:
        return [f'{p}: llvm-readelf --notes failed: {(notes_r.stderr or notes_r.stdout).strip()[-200:]}'], notes
    if syms_r.returncode:
        return [f'{p}: llvm-readelf --symbols failed: {(syms_r.stderr or syms_r.stdout).strip()[-200:]}'], notes

    kernels = _parse_amdhsa_metadata(notes_r.stdout or '')
    if not kernels:
        return [f'{p}: no amdhsa.kernels metadata found'], notes
    sizes = _parse_symbol_sizes(syms_r.stdout or '')

    try:
        dis_r = subprocess.run([objdump, '-d', '--mcpu=gfx906', str(p)], capture_output=True,
                               text=True, errors='replace', timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [f'{p}: llvm-objdump failed: {e}'], notes
    if dis_r.returncode:
        return [f'{p}: llvm-objdump -d failed: {(dis_r.stderr or dis_r.stdout).strip()[-200:]}'], notes
    bfe = _parse_bfe_counts(dis_r.stdout or '')

    for k in kernels:
        name = k['name']
        if k['scratch'] != 0:
            errors.append(f'{name}: private_segment_fixed_size={k["scratch"]} != 0')
        if k['vgpr_spill'] != 0:
            errors.append(f'{name}: vgpr_spill_count={k["vgpr_spill"]} != 0')
        if k['sgpr_spill'] != 0:
            errors.append(f'{name}: sgpr_spill_count={k["sgpr_spill"]} != 0')
        if k['vgpr'] > max_vgpr:
            errors.append(f'{name}: vgpr_count={k["vgpr"]} > max_vgpr={max_vgpr}')
        elif k['vgpr'] > warn_vgpr:
            notes.append(f'{name}: vgpr_count={k["vgpr"]} > warn_vgpr={warn_vgpr}')
        if k['wavefront'] != 64:
            errors.append(f'{name}: wavefront_size={k["wavefront"]} != 64 (Wave64 required)')
        text = sizes.get(name)
        if text is None:
            notes.append(f'{name}: no FUNC symbol size in ELF; .text size not checked')
        elif text > max_code_bytes:
            errors.append(f'{name}: .text={text} > max_code_bytes={max_code_bytes}')
        if bfe.get(name, 0) > 0:
            errors.append(f'{name}: s_bfe_i64={bfe[name]} > 0')
    # Also catch s_bfe_i64 in any disassembled function not matching a metadata kernel name.
    for fn, cnt in bfe.items():
        if cnt > 0 and not any(fn == k['name'] for k in kernels):
            errors.append(f'{fn}: s_bfe_i64={cnt} > 0')
    return errors, notes


def split(cmd):
    """env A=B prog args -> (variables, program and arguments)"""
    env, i = {}, 0
    if cmd and os.path.basename(cmd[0]) == 'env':
        i = 1
        while i < len(cmd) and re.match(r'-|[A-Za-z_]\w*=', cmd[i]):
            if '=' in cmd[i] and not cmd[i].startswith('-'): k, v = cmd[i].split('=', 1); env[k] = v
            i += 1
    return env, cmd[i:]

def folder(d, bad):
    """Every list of checksums in the folder must fit. Both formats in use are read: '<sha256> <path>' and '<sha256> <bytes> <path>'."""
    for f in sorted(d.iterdir()):
        if f.suffix in ('.hsaco', '.co') and f.is_file() and not f.stat().st_size: bad.append(f'{f} is empty')
    for m in ('SHA256SUMS', 'live.sha256'):
        if not (d/m).is_file(): continue
        for line in (d/m).read_text(errors='replace').splitlines():
            p = re.match(r'([0-9a-f]{64})\s+(?:(\d+)\s+)?\*?(\S.*)$', line)
            if not p: continue
            q = d/p[3]
            if not q.is_file(): bad.append(f'{q} is in {m} but missing'); continue
            n = q.stat().st_size
            if p[2] and n != int(p[2]): bad.append(f'{q} has {n} bytes, {m} says {p[2]}')
            elif n <= BIG and hashlib.sha256(q.read_bytes()).hexdigest() != p[1]: bad.append(f'{q} differs from {m}')

def command(cmd, ram_gib=8, cwd=None):
    """-> (reasons to refuse, notes)"""
    bad, notes, cwd = [], [], Path(cwd or os.getcwd()); env, a = split(cmd)
    if os.environ.get('GPUQ_CARDS'): bad.append('already inside a card job: do not nest')
    if not a: return bad + ['no program in the command'], notes
    prog = shutil.which(a[0]) if '/' not in a[0] else str(cwd/a[0])
    if not prog or not os.path.isfile(prog): return bad + [f'program {a[0]} does not exist'], notes
    if not os.access(prog, os.X_OK): bad.append(f'program {a[0]} is not executable')
    script = None
    if re.fullmatch(r'(ba)?sh|python3?(\.\d+)?', os.path.basename(a[0])) and '-c' not in a[1:3]:
        script = next((x for x in a[1:] if not x.startswith('-')), None)
        if script and not (cwd/script).is_file(): bad.append(f'script {script} does not exist')
    shell = (cwd/script if script else Path(prog))
    if shell.is_file() and shell.stat().st_size < 1 << 20 and (shell.suffix == '.sh' or shell.open('rb').read(32).startswith((b'#!/bin/bash', b'#!/usr/bin/env bash'))):
        r = subprocess.run(['bash', '-n', str(shell)], capture_output=True, text=True, timeout=10)
        if r.returncode: bad.append(f'{shell} has a syntax error: {r.stderr.strip()[-160:]}')
    model = False
    for x in a[1:]:
        if re.search(r'[*,;\s]', x) or x.startswith('-') or '/' not in x: continue
        q = cwd/x
        if q.is_dir(): folder(q, bad)
        elif q.suffix in INPUTS:
            model |= q.suffix.startswith('.gguf')
            if not q.is_file(): bad.append(f'{x} does not exist')
            elif not q.stat().st_size: bad.append(f'{x} is empty')
        elif x.startswith('/') and not x.startswith(('/dev/', '/proc/')) and not q.exists():
            if q.parent.is_dir(): notes.append(f'{x} does not exist yet')
            else: bad.append(f'{x}: its folder does not exist')
    for k, v in env.items():
        if re.search(r'MODS?(_DIR)?$|KDIR$', k) and v.startswith('/'):
            if Path(v).is_dir(): folder(Path(v), bad)
            else: bad.append(f'{k}: folder {v} does not exist')
    # Strict gate for real ELF .hsaco files: always on explicit CLI arguments, and on
    # .hsaco files inside folder arguments when --strict-gate / VJ_CHECK_STRICT_GATE=1.
    strict_val = env.get('VJ_CHECK_STRICT_GATE', os.environ.get('VJ_CHECK_STRICT_GATE', ''))
    strict = (str(strict_val).strip().lower() not in ('', '0', 'false', 'no', 'off')
              or any(str(x) == '--strict-gate' for x in cmd))
    gated = set()
    def gate_hsaco(q):
        try:
            q = Path(q)
            if q.suffix != '.hsaco' or not q.is_file() or not _is_elf(q):
                return
            key = q.resolve()
        except OSError:
            return
        if key in gated:
            return
        gated.add(key)
        errs, gnotes = strict_gate_hsaco(q)
        for e in errs:
            msg = f'{e}' if str(e).startswith(str(q)) or str(e).startswith(str(key)) else f'{q}: {e}'
            if msg not in bad:
                bad.append(msg)
        for n in gnotes:
            if n not in notes:
                notes.append(f'strict gate: {n}')
    for x in a[1:]:
        if x.startswith('-'):
            continue
        q = cwd/x
        if q.suffix == '.hsaco':
            gate_hsaco(q)
        if strict and q.is_dir():
            for f in sorted(q.iterdir()):
                if f.suffix == '.hsaco':
                    gate_hsaco(f)
    if strict:
        for k, v in env.items():
            if v.startswith('/') and Path(v).is_dir():
                for f in sorted(Path(v).iterdir()):
                    if f.suffix == '.hsaco':
                        gate_hsaco(f)
    with open(prog, 'rb') as f: elf = f.read(4) == b'\x7fELF'
    if elf and '/' in a[0]:
        b = Path(prog).read_bytes()
        if b'vegajet::kfd' in b and b'VJ_VA_SLIDE' not in b: bad.append(f'{a[0]} has no address slide (VJ_VA_SLIDE): programs without it caused start faults, merge it and rebuild')
        gone = [k for k in env if k.startswith('VJ_') and k not in SETS and k.encode() not in b]
        if gone: notes.append(f'{os.path.basename(prog)} does not contain the switch name {", ".join(gone)}: a typing error or an old build would run WITHOUT the change')
    if model:
        free = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1]) >> 20
        if free < ram_gib: bad.append(f'only {free} GiB of RAM free, loading this model needs {ram_gib}')
    return bad, notes

def check_hold_stop(cards='0,1,2'):
    """Return (is_held, reason) immediately when gpuq reports HOLD / admission_closed.
    Agent retry loops call this before retrying so they halt with exit 75 instead of
    spinning on a closed queue."""
    cards_arg = '0,1,2' if cards == 'any' else str(cards)
    try:
        r = subprocess.run(['gpuq', 'explain', '--cards', cards_arg],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f'the queue does not answer: {e}'
    out = (r.stdout or '') + '\n' + (r.stderr or '')
    d = None
    try:
        d = json.loads(r.stdout)
    except (TypeError, ValueError):
        d = None
    if isinstance(d, dict):
        res = str(d.get('result') or '')
        mode = str(d.get('mode') or d.get('blocked_by') or d.get('reason') or '')
        if res == 'admission_closed' or re.search(r'\bHOLD\b|admission_closed', mode, re.I):
            return True, (mode or res or 'admission_closed')
    if re.search(r'\bHOLD\b|admission_closed', out, re.I):
        m = re.search(r'[^\n]*(?:\bHOLD\b|admission_closed)[^\n]*', out, re.I)
        return True, (m.group(0).strip() if m else 'admission_closed')
    return False, ''


def queue(cards='0,1,2', wait=0):
    """-> None when requests are admitted, else why not. A running or waiting job is no obstacle. Waits once for a card reset or a recovery instead of sending run after run into a closed queue."""
    end, why = time.time() + wait, None
    while True:
        try:
            r = subprocess.run(['gpuq', 'explain', '--cards', '0,1,2' if cards == 'any' else cards], capture_output=True, text=True, timeout=30); d = json.loads(r.stdout)
            why = None if d.get('result') != 'admission_closed' else str(d.get('mode') or d.get('blocked_by') or 'closed')
        except (OSError, ValueError, subprocess.TimeoutExpired) as e: why = f'the queue does not answer: {e}'
        if not why or time.time() >= end: return why
        time.sleep(min(15, max(0, end - time.time())))
