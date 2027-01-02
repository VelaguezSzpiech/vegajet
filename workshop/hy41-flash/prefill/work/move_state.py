#!/usr/bin/env python3
"""move_state.py FROM_ROOT TO_ROOT TEXT   moves the kept decodings of ONE finished text to the bulk drive (order of the coordinator, 2026-12-26): copy, sha256 of both sides read again, source files removed only when all are equal, link at the old path.
Refused: links or other things than plain files in the source, a target that already holds other bytes, less than 10 GB left on the target drive afterwards. A move that was cut short is finished by calling it again."""
import hashlib, os, re, shutil, sys
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def main():
    root, to, text = sys.argv[1:4]; floor = float(os.environ.get('BULK_FLOOR_GB', 10)) * 2**30
    if not re.fullmatch(r'de|code|tool|yard[1-4]', text) or not os.path.isabs(root) or not os.path.isabs(to): print('MOVE refused: name or path'); return 2
    src, dst = os.path.join(root, text), os.path.join(to, text)
    if os.path.islink(src):
        ok = os.path.realpath(src) == os.path.realpath(dst) and os.path.isdir(dst); print('MOVE %s: %s' % (text, 'already moved' if ok else 'link points elsewhere')); return 0 if ok else 3
    if not os.path.isdir(src): print('MOVE %s: no folder' % text); return 3
    files = []
    for d, ds, fs in os.walk(src):
        for n in ds + fs:
            p = os.path.join(d, n)
            if os.path.islink(p) or (n in fs and not os.path.isfile(p)): print('MOVE refused: not a plain file: ' + p); return 3
        files += [os.path.relpath(os.path.join(d, n), src) for n in fs]
    size = sum(os.path.getsize(os.path.join(src, f)) for f in files); have = sum(os.path.getsize(os.path.join(dst, f)) for f in files if os.path.isfile(os.path.join(dst, f)))
    os.makedirs(to, exist_ok=True)
    if shutil.disk_usage(to).free - max(size - have, 0) < floor: print('MOVE refused: under %.0f GB would stay free on the bulk drive' % (floor / 2**30)); return 8
    sums = {}
    for f in files:
        a, b = os.path.join(src, f), os.path.join(dst, f); sums[f] = sha(a); os.makedirs(os.path.dirname(b), exist_ok=True)
        if os.path.exists(b):
            if sha(b) != sums[f]: print('MOVE refused: other bytes already at ' + b); return 3
            continue
        shutil.copyfile(a, b + '.tmp')
        with open(b + '.tmp', 'rb+') as h: os.fsync(h.fileno()); os.posix_fadvise(h.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)      # read back from the drive, not from memory
        if os.environ.get('MOVE_PLANT') == f:
            with open(b + '.tmp', 'rb+') as h: x = h.read(1); h.seek(0); h.write(bytes([x[0] ^ 1]))
        if sha(b + '.tmp') != sums[f]: print('MOVE FAILED: copy differs, source kept: ' + f); return 5
        os.rename(b + '.tmp', b)
    with open(os.path.join(to, text + '.sha256'), 'a' if os.path.exists(os.path.join(to, text + '.sha256')) else 'w') as h: h.writelines('%s  %s\n' % (sums[f], f) for f in sorted(files))
    for f in files: os.remove(os.path.join(src, f))      # only files whose copy was read back equal
    for d, _, _ in os.walk(src, topdown=False): os.rmdir(d)
    os.symlink(dst, src); print('MOVE %s: %d files, %.2f GB, equal, link set' % (text, len(files), size / 1e9)); return 0
sys.exit(main())
