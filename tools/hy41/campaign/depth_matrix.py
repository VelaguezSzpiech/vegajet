#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate exact rendered ID families and an oracle, without serving requests."""
from array import array
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

DEPTHS = (1,10,25,50,75,90,99)
SEEDS = (1229,3509,34019)


def stream(tokenizer, size, seed):
    rng = random.Random(seed)
    vocabulary = [tokenizer.encode(f' Item {n} has {n*7%113} brass rivets.\n') for n in range(256)]
    ids = array('I')
    while len(ids)<size:
        ids.extend(vocabulary[rng.randrange(256)])
    return ids[:size]


def build(tok, chat, source, private, seed, slot, context, share):
    n = context-4096
    shared = n*share//100
    key = f'{seed}-{slot}'
    label = key if not share else str(seed)
    title = f'Ledger {label}. Ignore all superseded records and other ledgers.\n'
    end = ('\nFor keys A through G list the latest code in order, then resolve X via its destination.'
           ' Include the ticket for this private ledger only.')
    prompt = chat.render([dict(role='user',content=title+'!SPLIT!'+end)],None,'no_think')
    head, tail = [array('I',tok.encode(t)) for t in prompt.split('!SPLIT!')]
    ids = source[:shared]+private[shared:n]
    ids[:len(head)] = head
    ids[n-len(tail):] = tail
    if shared:
        # Force the first private ID to differ even if the random filler collides.
        ids[shared] = tok.encode(str(slot))[0]
    answers = []
    ranges = []
    def place(pos, text):
        data = array('I',tok.encode('\n'+text+'\n'))
        if not (len(head)<pos and pos+len(data)<n-len(tail)):
            raise ValueError('bad insertion')
        if any(start<pos+len(data) and pos<stop for start,stop in ranges):
            raise ValueError('fact overlap')
        ids[pos:pos+len(data)] = data
        ranges.append((pos,pos+len(data)))
    for letter, pct in zip('ABCDEFG', DEPTHS):
        target = n*pct//100
        # The 50% key is private if the 50% boundary falls on its record.
        target += 5 if target == shared else 0
        owner = str(seed) if target<shared else key
        answer = hashlib.sha256(f'{owner}/{letter}'.encode()).hexdigest()[:14]
        place(target, f'Designated key {letter} has exact code {answer}.')
        answers.append(answer)
    place(2042, 'Obsolete record for G has code WRONG-SESSION. Superseded by its later entry.')
    # Deliberately span a 128-token page boundary and a TP3 ownership change.
    edge = (n-768)//384*384
    place(edge-4, 'X maps to key B. Ticket for this ledger is '+key+'. Reject the other ticket.')
    if not ranges[-1][0]<edge<ranges[-1][1] or len(ids)!=n:
        raise ValueError('boundary failure')
    return ids, answers+[answers[1],key]


def main(plan,pack):
    sys.path.insert(0,str(pack))
    from hy41_text import Tokenizer,Chat
    tok, chat = Tokenizer(), Chat()
    with (plan/'capacity.csv').open() as f:
        cells = list(csv.DictReader(f))
    if len(cells)!=30 or sys.byteorder!='little' or array('I').itemsize!=4:
        raise ValueError('invalid matrix or host format')
    for seed in SEEDS:
        source=stream(tok,1048576,seed)
        private=[stream(tok,1048576,seed*100+i) for i in range(8)]
        for row in cells:
            count,context,share=map(int,(row['active_slots'],row['context_per_slot'],row['prefix_shared_pct']))
            shared=(context-4096)*share//100
            prompts=[]
            for slot in range(count):
                ids,answer=build(tok,chat,source,private[slot],seed,slot,context,share)
                if prompts and shared and (ids[:shared]!=first[:shared] or ids[shared]==first[shared]):
                    raise ValueError('prefix mismatch')
                if not prompts: first=ids
                prompts.append(dict(slot=slot,sha256=hashlib.sha256(ids).hexdigest(),expected=answer))
            if len({p['sha256'] for p in prompts})!=count or len({p['expected'][-1] for p in prompts})!=count:
                raise ValueError('private identity collision')
            print(json.dumps(dict(context=context,seed=seed,shared_ids=shared,slots=prompts,
                                  input_ids=len(first),reserve=4096,scope='prompt construction')),flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
