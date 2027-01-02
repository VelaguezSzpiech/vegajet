#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Private CPU verifier for the optional prefill scheduling patch only."""
import ledger


class Interleaved(ledger.Ledger):
    def __init__(self, expected, width, on_trace, rows, passes):
        super().__init__(expected, width, True, on_trace)
        ledger.need(type(rows) is int and rows in (128,256,512) and
                    type(passes) is int and passes in (1,8,32), 'invalid private schedule')
        self.rows, self.passes, self.burst = rows, passes, 0
        self.boundaries = 0

    def lifecycle(self, kind, event):
        if kind == 'READ':
            ledger.need(not self.pending and self.loader == event['id'], 'reader during leased decode')
            t = self.held[self.loader]
            if (t.n > 65536 and 0 < t.frontier < t.n and t.frontier % self.rows == 0
                    and len(self.slots) > 1):
                ledger.need(self.burst == self.passes, 'skipped or short decode burst')
            self.burst = 0
        if kind == 'LOAD':
            self.burst = 0
        super().lifecycle(kind, event)

    def step(self, event):
        if not self.loader:
            return super().step(event)
        key = self.loader
        reader = self.held[key]
        ledger.need(reader.n > 65536 and not reader.started and 0 < reader.frontier < reader.n and
                    reader.frontier % self.rows == 0 and self.burst < self.passes,
                    'pass outside the authenticated interruption boundary')
        # Remove the lease holder from the required decode set only for this
        # exact transition. The base verifier checks every row/clock/epoch,
        # all history and the unmodified reader receipt on return.
        ledger.need(self.slots.get(reader.slot) is reader, 'stale reader lease')
        del self.slots[reader.slot]
        ledger.need(self.slots and 0 not in self.slots, 'empty decoder or row zero alias')
        self.loader = None
        self.yield_reader = True
        super().step(event)
        self.slots[reader.slot], self.loader, self.yield_reader = reader, key, True
        self.boundaries += int(not self.burst)
        self.burst += 1


def read_interleaved(lines, expected, width, on_trace, rows, passes):
    check = Interleaved(expected, width, on_trace, rows, passes)
    for i, line in enumerate(lines, 1):
        try:
            ledger.need(type(line) is bytes and line.endswith(b'\n') and
                        all(32 <= x <= 126 for x in line[:-1]) and
                        (line == ledger.MARKER.encode() or line.startswith((b'HY41SLOT ', b'HY41V2 '))),
                        'unrecognized CPU fixture record')
            check.feed(line)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as e:
            raise ValueError(f'private mixed ledger line {i}: {e}') from e
    result = check.result()
    result['interrupted_decodes'] = check.boundaries
    return result
