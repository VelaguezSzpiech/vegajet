#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate transport-failure controls and inherited synthetic TP3 integration."""
import json
import os
from pathlib import Path
import select
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import test_driver as driver

FIRST = driver.FIRST
need = driver.need
GEN = b'4f2e79bc940a18d087026b2d8be345ce'
SECOND = b'1411b98340c01e3fdb705ae867ffeea9'
STOP = b'290a072b7342dfc56107389ce20163ea'
OTHER = b'fea59cb88d718209a66f4c3148321b49'


def body(key=FIRST, n=2049, budget=12, last=120025):
    return (f'GEN {key} {budget} 0 120025,120000 {n} 98765 '.encode() +
            b'119999 ' * (n - 2) + f'{last} off'.encode())


def send(fd, payload):
    idx = 0
    while idx < len(payload):
        n = os.write(fd.fileno(), memoryview(payload)[idx:])
        need(n > 0, 'short fixture command')
        idx += n


def atomic(fd, command):
    need(len(command) <= os.fpathconf(fd.fileno(), 'PC_PIPE_BUF') and
         os.write(fd.fileno(), command) == len(command), 'non-atomic fixture command')


def reply(fd):
    need(bool(select.select([fd], [], [], 4)[0]), 'missing native answer')
    item = fd.readline()
    need(item.endswith(b'\n'), 'truncated native answer')
    return item[:-1].split(b' ')


def ready(fd, width):
    need(reply(fd) == [b'READY', b'262144', str(width).encode()], 'tagged READY changed')


def receipt(fd, key=FIRST, tag=GEN, stopped=None):
    item = reply(fd)
    if item[:3] == [b'END', str(key).encode(), b'cancelled']:
        need(stopped is not None and item.pop() == stopped, 'invalid STOP acknowledgement')
    need(item[1] == str(key).encode() and item.pop() == tag, 'wrong request tag')
    return item


def rejection(exe, out):
    stub = b'GEN 100000000000 12 0 120025,120000 0 off'
    bad = [b'STOP 100000000000 ' + STOP, stub, stub + b' ', stub + b' ' + GEN.upper(),
           stub + b' ' + GEN[:-1], stub + b' ' + GEN + b'0', stub + b' ' + GEN[:-1] + b'g',
           stub + b' ' + GEN + b' ', b'STOP 100000000000', stub + b'  ' + GEN,
           b'STOP 100000000000 ' + STOP[:31], b'STOP 100000000000 ' + STOP.upper(),
           b'BAD 1 ' + GEN, stub.replace(str(FIRST).encode(), str(FIRST+1).encode()) + b' ' + GEN,
           stub.replace(b' 0 120025', b' 1 120025') + b' ' + GEN,
           stub.replace(b' off', b' live') + b' ' + GEN]
    for i, malformed in enumerate(bad):
        with driver.process(exe, 2, out / f'bad-{i}.log', 3) as (_, sender, reader):
            ready(reader, 2)
            atomic(sender, malformed + b'\n')
    # Both requests remain outstanding until poll_commands has drained
    # these two complete commands. Neither may share a receipt.
    with driver.process(exe, 4, out / 'duplicate.log', 3) as (_, sender, reader):
        ready(reader, 4)
        one = stub + b' ' + GEN + b'\n'
        atomic(sender, one + one.replace(str(FIRST).encode(), str(FIRST+1).encode()))
    with driver.process(exe, 2, out / 'same-stop.log', 3) as (_, sender, reader):
        ready(reader, 2)
        send(sender, body(n=32768, budget=512))
        atomic(sender, b' ' + GEN + b'\n')
        need(receipt(reader)[0] == b'READ', 'missing admission')
        atomic(sender, f'STOP {FIRST} '.encode() + GEN + b'\n')
    with driver.process(exe, 2, out / 'early-eof.log', 3) as (_, sender, reader):
        ready(reader, 2)
        send(sender, body() + b' ' + GEN)
    return len(bad) + 3


def saturation(exe, out):
    """Direct pipe pressure. The HTTP transport normally caps total jobs at twelve."""
    tags = [f'{100+i:032x}'.encode() for i in range(14)]
    stops = [f'{200+i:032x}'.encode() for i in range(14)]
    with driver.process(exe, 4, out / 'pressure.log') as (_, sender, reader):
        ready(reader, 4)
        send(sender, body(n=258048, budget=4096, last=82))
        atomic(sender, b' ' + tags[0] + b'\n')
        need(receipt(reader, tag=tags[0])[0] == b'READ', 'saturation reader missing')

        def pressure():
            for i in range(1, 14):
                send(sender, body(FIRST+i, last=i))
                atomic(sender, b' ' + tags[i] + b'\n')
            # One reader remains active. All twelve waiters are cancelled.
            # The thirteenth admission fails even though its frame is valid.
            for i in [*range(1, 14), 0]:
                atomic(sender, f'STOP {FIRST+i} '.encode() + stops[i] + b'\n')

        ended = set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            writer = pool.submit(pressure)
            while len(ended) < 14:
                row = reply(reader)
                i = int(row[1])-FIRST
                need(0 <= i < 14 and i not in ended, 'invalid or repeated completion under pressure')
                if row[0] == b'READ':
                    need(i == 0 and row[-1] == tags[0], 'queued work escaped under pressure')
                    continue
                need(row[0] == b'END' and row[3:7] == [b'0', b'0', b'0', b'0.000000'],
                     'unexpected commitment under pressure')
                if i == 13:
                    need(row[2] == b'rejected' and row[7:] == [tags[i]], 'missing queue denial')
                else:
                    need(row[2] == b'cancelled' and row[7:] == [tags[i], stops[i]], 'lost stop receipt')
                ended.add(i)
            writer.result(timeout=5)
        need(ended == set(range(14)), 'missing pressured response')
    raw = (out / 'pressure.log').read_bytes()
    need(raw.count(b'HY41SLOT LOAD ') == 1 and raw.count(b'HY41SLOT END ') == 14 and
         not any(t in raw for t in tags + stops), 'pressure ownership or evidence leak')


def controls(exe, out):
    denied = [body(FIRST, budget=13),
              body(FIRST + 1).replace(b'120025,120000', b'120000,120025'),
              body(FIRST + 2, last=120832), body(FIRST + 3, n=2048),
              body(FIRST + 4, n=258049)]
    with driver.process(exe, 4, out / 'denied.log') as (_, sender, reader):
        ready(reader, 4)
        for i, payload in enumerate(denied):
            send(sender, payload)
            atomic(sender, b' ' + GEN + b'\n')
            need(receipt(reader, FIRST+i) == [b'END', str(FIRST+i).encode(), b'rejected',
                                              b'0', b'0', b'0', b'0.000000'], 'false admission')

    # No completed command exists until the challenge plus newline. Use
    # the maximum 258048-token fragmented six-digit prompt.
    with driver.process(exe, 2, out / 'fragment.log') as (_, sender, reader):
        ready(reader, 2)
        payload = body(n=258048)
        send(sender, payload)
        need(not select.select([reader], [], [], .045)[0], 'early native response')
        atomic(sender, b' ' + GEN + b'\n')
        seen = []
        while not seen or seen[-1] != b'END':
            row = receipt(reader)
            seen.append(row[0])
        need(seen == [b'READ'] * 2016 + [b'START', b'TOK', b'END'] and row[2] == b'stop',
             'incomplete maximum frame')
        # A late STOP cannot recreate state after END.
        for _ in range(60):
            atomic(sender, f'STOP {FIRST} '.encode() + STOP + b'\n')
        send(sender, body(FIRST+1, 32768, 512, 33))
        atomic(sender, b' ' + SECOND + b'\n')
        need(receipt(reader, FIRST+1, SECOND)[0] == b'READ', 'next request not isolated')
        both = f'STOP {FIRST+1} '.encode() + STOP + b'\n'
        both += f'STOP {FIRST+1} '.encode() + OTHER + b'\n'
        atomic(sender, both)
        while True:
            row = receipt(reader, FIRST+1, SECOND, STOP)
            if row[0] == b'END':
                need(row[2] == b'cancelled', 'unexpected cancellation')
                break

    with driver.process(exe, 4, out / 'queued.log') as (_, sender, reader):
        ready(reader, 4)
        # One command occupies the reader, another is cancelled before
        # assignment. Only the first STOP is acknowledged.
        send(sender, body(n=32768, budget=512, last=84))
        atomic(sender, b' ' + GEN + b'\n')
        need(receipt(reader)[0] == b'READ', 'missing first reader')
        send(sender, body(FIRST+1))
        stop = f'STOP {FIRST+1} '.encode() + STOP + b'\n'
        atomic(sender, b' ' + SECOND + b'\n' + stop + stop)
        while True:
            row = reply(reader)
            if row[1] == str(FIRST+1).encode():
                need(row == [b'END', row[1], b'cancelled', b'0', b'0', b'0', b'0.000000',
                             SECOND, STOP], 'invalid queued cancellation')
                break
            need(row[0] == b'READ' and row[-1] == GEN, 'out of order')
        sender.close()
    raw = (out / 'queued.log').read_bytes()
    need(f'case=ask-{FIRST+1}'.encode() not in raw and raw.splitlines()[-1].startswith(b'HY41SLOT DRAIN '),
         'queued cancellation acquired a lease or active EOF could not drain')
    saturation(exe, out)
    malformed = rejection(exe, out)
    for f in out.iterdir():
        if f.suffix in ('.log', '.err'):
            data = f.read_bytes()
            need(not any(t in data for t in (GEN, SECOND, STOP, OTHER)), 'challenge leaked to evidence')
    return dict(malformed=malformed, denied=len(denied), fragmented_bytes=len(payload)+34,
                late_stops=60, queued_stop=True, first_stop_ack=True, active_eof=True,
                saturated=14, queued=12, overflow_denial=True)


if __name__ == '__main__':
    exe, out = map(Path, sys.argv[1:])
    need(driver.BASE in out.resolve().parents and driver.BASE in exe.resolve().parents, 'unexpected CPU outputs')
    out.mkdir(mode=0o700)
    doc = dict(cpu_fixture=True, hardware=False, certified=False, tagged=True,
               controls=controls(exe, out), waves=[driver.exercise(exe, out, width) for width in (2, 4)])
    (out / 'result.json').write_text(json.dumps(doc, sort_keys=True, indent=2) + '\n')
    print('PASS CPU-only private tagged loop', json.dumps(doc, sort_keys=True))
