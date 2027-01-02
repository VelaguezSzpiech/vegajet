#!/usr/bin/env python3
"""Guarded read / byte-patch of an AMI setup efivar (Setup, AmdSetup, AMD_PBS_SETUP).

  show : efivar_set.py VAR --size N --get OFF[:LEN] ...
  write: sudo efivar_set.py VAR --size N --set OFF:OLDHEX:NEWHEX ... \
              [--require OFF:HEX ...] --backup-dir DIR --write

VAR is the efivarfs file name (Name-guid). OFF is the IFR VarOffset (data offset, the
4-byte attribute header is added here). OLDHEX/NEWHEX are byte strings in file order
(little-endian for multi-byte fields), same length. Without --write nothing is changed.
Every guard failure is a hard abort before the variable is touched. Never reboots.
"""
import argparse, errno, hashlib, os, subprocess, sys, time

EFI = '/sys/firmware/efi/efivars/'


def die(msg, rc=2):
    print('HARD ABORT:', msg)
    sys.exit(rc)


def num(s):
    return int(s, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('var')
    ap.add_argument('--size', type=num, required=True, help='VarStore Size from the IFR (data bytes)')
    ap.add_argument('--attr', default='07000000')
    ap.add_argument('--get', action='append', default=[])
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--require', action='append', default=[], help='OFF:HEX that must hold and is never written')
    ap.add_argument('--backup-dir')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()

    path = EFI + a.var
    before = open(path, 'rb').read()
    attr, data = before[:4], before[4:]
    print(f'{a.var}: attr {attr.hex(" ")} data {len(data)} bytes sha256 {hashlib.sha256(before).hexdigest()}')
    if len(data) != a.size:
        die(f'data size {len(data)} != IFR VarStore size {a.size}')
    if attr != bytes.fromhex(a.attr):
        die(f'attributes {attr.hex()} != expected {a.attr}')

    for g in a.get:
        off, _, ln = g.partition(':')
        off, ln = num(off), num(ln or '1')
        v = data[off:off + ln]
        print(f'  0x{off:03X} [{ln}] = {v.hex(" ")}  (LE 0x{int.from_bytes(v, "little"):X})')

    for r in a.require:
        off, hx = r.split(':')
        off, want = num(off), bytes.fromhex(hx)
        if data[off:off + len(want)] != want:
            die(f'required 0x{off:X} = {want.hex(" ")} but live is {data[off:off + len(want)].hex(" ")}')

    if not a.set:
        return
    new = bytearray(before)
    touched = set()
    for s in a.set:
        off, old, nw = s.split(':')
        off, old, nw = num(off), bytes.fromhex(old), bytes.fromhex(nw)
        if len(old) != len(nw) or not old:
            die(f'{s}: old/new length mismatch')
        if off + len(old) > len(data):
            die(f'{s}: outside the variable')
        live = data[off:off + len(old)]
        if live != old:
            die(f'0x{off:X}: live {live.hex(" ")} != expected current {old.hex(" ")}')
        rng = set(range(off, off + len(old)))
        if rng & touched:
            die(f'{s}: overlaps another --set')
        touched |= rng
        new[4 + off:4 + off + len(nw)] = nw
        print(f'  plan 0x{off:03X}: {old.hex(" ")} -> {nw.hex(" ")}')
    new = bytes(new)
    if new == before:
        print('already at target, nothing to write')
        return
    if not a.write:
        print('dry run (no --write): nothing changed')
        return
    if os.geteuid() != 0:
        die('--write needs root')
    if not a.backup_dir:
        die('--write needs --backup-dir')
    os.makedirs(a.backup_dir, exist_ok=True)
    bk = os.path.join(a.backup_dir, f'{a.var}.pre-write-{time.strftime("%Y%m%dT%H%M%S")}')
    with open(bk, 'wb') as f:
        f.write(before)
    print('backup:', bk)

    r = subprocess.run(['chattr', '-i', path], capture_output=True, text=True)
    if r.returncode:
        die(f'chattr -i failed: {r.stderr.strip()}', 3)
    result = 'ok'
    try:
        fd = os.open(path, os.O_WRONLY)
        try:
            n = os.write(fd, new)          # one write() = one SetVariable
            if n != len(new):
                result = f'short write {n}/{len(new)}'
        finally:
            os.close(fd)
    except OSError as e:
        result = f'REJECTED by firmware/kernel: {errno.errorcode.get(e.errno, e.errno)} {e.strerror} (not forcing)'
    finally:
        subprocess.run(['chattr', '+i', path], capture_output=True)
    print('write result:', result)

    after = open(path, 'rb').read()
    print(f'sha256 before {hashlib.sha256(before).hexdigest()}')
    print(f'sha256 after  {hashlib.sha256(after).hexdigest()}')
    if len(after) != len(before):
        print(f'LENGTH CHANGED {len(before)} -> {len(after)}')
    diff = [i for i in range(min(len(before), len(after))) if before[i] != after[i]]
    for i in diff:
        print(f'  data 0x{i - 4:03X}: {before[i]:02x} -> {after[i]:02x}')
    ok = after == new
    print(f'{len(diff)} byte(s) differ | read-back matches intended image: {ok}')
    sys.exit(0 if ok else 4)


if __name__ == '__main__':
    main()
