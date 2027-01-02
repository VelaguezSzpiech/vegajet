# SPDX-License-Identifier: AGPL-3.0-only
"""FugueMax for small, local swarm plans. One element is a text block, not a byte.

Independent implementation of Weidner & Kleppmann, arXiv:2305.00583v3,
Algorithm 1 with the right-sibling rule from section V-C. A complete snapshot
carries all structural dependencies; exchanging snapshots does not need FIFO.
"""

from __future__ import annotations

import heapq
import json
import re
from bisect import insort
from collections import defaultdict
from dataclasses import dataclass, replace

MAX_BLOCKS = 1024       # includes tombstones; no unsafe garbage collection
MAX_TEXT = 8192         # UTF-8 bytes per block
MAX_SNAPSHOT = 1 << 20  # canonical UTF-8 JSON bytes per plan
ACTOR = re.compile(r"[0-9a-f]{32}")
ID = re.compile(r"[0-9a-f]{32}:[0-9a-f]{8}")


class PlanError(ValueError):
    """Safe to display: messages must not echo plan text or input JSON."""


def require(condition, message):
    if not condition:
        raise PlanError(message)


def valid_id(value):
    return (isinstance(value, str) and ID.fullmatch(value) is not None and
            0 < int(value[-8:], 16) <= MAX_BLOCKS)


def checked_text(value):
    require(isinstance(value, str) and value, 'supply a nonempty text block on stdin')
    try:
        size = len(value.encode('utf-8'))
    except UnicodeError:
        raise PlanError('text must be valid UTF-8') from None
    require(size <= MAX_TEXT, 'text block exceeds 8192 bytes')
    require(all(c in '\t\n' or (ord(c) >= 32 and not 127 <= ord(c) <= 159)
                for c in value), 'text contains a control character')
    return value


@dataclass(frozen=True)
class Block:
    key: str
    parent: str | None  # None is the invisible start/root
    side: str
    right: str | None   # for R: original successor incl. tombstones; None means end
    text: str | None    # None is a tombstone; anchors and descendants survive

    def anchors(self):
        return self.parent, self.side, self.right


def wire(doc, nodes):
    rows = [[b.key, *b.anchors(), b.text] for b in sorted(nodes.values(), key=lambda b: b.key)]
    data = json.dumps({'v': 1, 'doc': doc, 'blocks': rows}, ensure_ascii=False,
                      separators=(',', ':')).encode('utf-8')
    require(len(data) <= MAX_SNAPSHOT, 'snapshot exceeds 1 MiB; start a new plan')
    return data


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate snapshot field')
    return obj


def unpack(data):
    require(len(data) <= MAX_SNAPSHOT, 'snapshot exceeds 1 MiB')
    try:
        obj = json.loads(data.decode('utf-8'), object_pairs_hook=unique_fields)
    except (UnicodeError, RecursionError, json.JSONDecodeError):
        raise PlanError('invalid UTF-8 JSON snapshot') from None
    require(isinstance(obj, dict) and obj.keys() == {'v', 'doc', 'blocks'} and
            type(obj['v']) is int and obj['v'] == 1, 'unknown snapshot format')
    doc = obj['doc']
    require(isinstance(doc, str) and ACTOR.fullmatch(doc), 'invalid document id')
    rows = obj['blocks']
    require(isinstance(rows, list) and len(rows) <= MAX_BLOCKS, 'invalid block count')
    nodes = {}
    for row in rows:
        require(isinstance(row, list) and len(row) == 5, 'invalid block record')
        b = Block(*row)
        require(valid_id(b.key) and b.key not in nodes, 'duplicate or invalid block id')
        require((b.parent is None or valid_id(b.parent)) and
                (b.right is None or valid_id(b.right)) and b.side in ('L', 'R'),
                'invalid block anchors')
        require(b.side != 'L' or (b.parent is not None and b.right is None),
                'invalid left child')
        require(not (b.side == 'R' and b.right is not None and b.parent is None),
                'root right child must have end origin')
        if b.text is not None:
            checked_text(b.text)
        nodes[b.key] = b
    return doc, nodes


def join(local, remote):
    """Set union by stable ID; deletion wins but never hides contradictory anchors."""
    nodes = local.copy()
    for key, block in remote.items():
        if key in nodes:
            old = nodes[key]
            require(old.anchors() == block.anchors() and
                    (None in (old.text, block.text) or old.text == block.text),
                    'conflicting payload for an existing block id')
            if old.text is None:
                continue
        nodes[key] = block
    require(len(nodes) <= MAX_BLOCKS, 'plan exceeds 1024 blocks; start a new plan')
    return nodes


class Order:
    """Materialize the double-sided Fugue tree with no recursion on a long chain."""

    def __init__(self, nodes):
        self.nodes = nodes
        self.children = defaultdict(list)
        after = defaultdict(list)
        missing = {}
        for key, b in nodes.items():
            deps = {d for d in (b.parent, b.right) if d is not None}
            require(all(d in nodes for d in deps), 'snapshot is missing an anchor')
            missing[key] = len(deps)
            for d in deps:
                after[d].append(key)
        ready = [k for k in nodes if not missing[k]]
        heapq.heapify(ready)
        count = 0
        while ready:
            key = heapq.heappop(ready)
            b = nodes[key]
            sibs = self.children[b.parent, b.side]
            if b.side == 'R' and (b.right is not None or
                                  (sibs and nodes[sibs[-1]].right is not None)):
                order = self.all_keys()
                rank = {k: i for i, k in enumerate(order)}
                rank[None] = len(order)  # end sorts before all other right origins
                if b.right is not None:
                    require(rank[b.parent] < rank[b.right], 'right origin must follow parent')
                    # At creation the parent had no right children. Its successor
                    # could not be in its subtree, even if other inserts arrive first.
                    ancestor = b.right
                    while ancestor is not None:
                        require(ancestor != b.parent, 'right origin inside parent subtree')
                        ancestor = nodes[ancestor].parent
                sibs.append(key)
                sibs.sort(key=lambda k: (-rank[nodes[k].right], k))
            else:
                insort(sibs, key)  # L or all right origins are end; tie by ID
            count += 1
            for child in after[key]:
                missing[child] -= 1
                if not missing[child]:
                    heapq.heappush(ready, child)
        require(count == len(nodes), 'cyclic snapshot anchors')

    def all_keys(self):
        stack = [(None, False)]
        keys = []
        while stack:
            key, emit = stack.pop()
            if emit:
                keys.append(key)
                continue
            stack.extend((k, False) for k in reversed(self.children.get((key, 'R'), ())))
            if key is not None:
                stack.append((key, True))
            stack.extend((k, False) for k in reversed(self.children.get((key, 'L'), ())))
        return keys

    def visible(self):
        return [k for k in self.all_keys() if self.nodes[k].text is not None]

    def insert(self, key, text, left):
        checked_text(text)
        require(len(self.nodes) < MAX_BLOCKS, 'plan exceeds 1024 blocks; start a new plan')
        require(key not in self.nodes, 'block id collision')
        require(left is None or (left in self.nodes and self.nodes[left].text is not None),
                'anchor not visible; refresh the plan')
        sequence = self.all_keys()
        index = 0 if left is None else sequence.index(left) + 1
        right = sequence[index] if index < len(sequence) else None
        if self.children.get((left, 'R')):
            return Block(key, right, 'L', None, text)
        return Block(key, left, 'R', right, text)


def remove(nodes, key):
    require(key in nodes, 'unknown block id')
    nodes[key] = replace(nodes[key], text=None)
