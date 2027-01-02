#!/usr/bin/env python3
"""model.py   end of one mixing site at one row, us after the first group begins, with streaming over the links. Peer rates MEASURED (tools/hy41_site_link.py), stages SIMULATED with one thread (stage.py, 12-25),
latency of a trip 1.1 / 1.4 / 2.0 (DERIVED range). f = share of the 16 column blocks (64 columns) that go the relay way: sent only to the card that adds them, which sends the sum.
Card 1 (x8) sends the relayed blocks first, then the direct ones; the adding cards send their direct blocks before they wait."""
ROW,X8,X16=13312,6850.,12980.; SEND,HUB=1.1,0.8
def seen(n,L,first=True):                         # n of 16 blocks relayed
    B=ROW/16; out=0.; part=[]; last=0.
    order=[('r',i) for i in range(n)]+[('d',i) for i in range(16-n)]
    if not first: order=[x for p in zip(order[:n]+[None]*(16-n),order[n:]+[None]*n) for x in p if x]
    t=SEND; dend=0.
    for k,i in order:                              # out of card 1
        t+=B*(1 if k=='r' else 2)/X8
        if k=='r': part.append(t+L)
        else: dend=max(dend,t+L)
    # into card 1: direct parts of both x16 cards from SEND on, sums when ready
    q=SEND+2*(16-n)*B/X8; dend=max(dend,q+L); s=q
    for p in sorted(part): s=max(s,p+HUB)+B/X8; last=max(last,s+L)
    if n==0: last=0
    x16=SEND+(2*(16-n)+n*1.5)*B/X16+L
    return max(dend,last,x16)
for own,after,name in ((4.55,4.28,"today's kernel"),(2.35,3.45,'duo')):
    print(name,': own values ready',own,', after the last line',after)
    for L in (1.1,1.4,2.0):
        base=max(own,seen(0,L))+after
        print(f'  trip {L}: today {base:5.2f} | us a step saved (80 sites) by relayed blocks:',' '.join(f'{n}:{80*(base-max(own,seen(n,L))-after):4.0f}' for n in (2,4,6,8,10,12,16)),'| blocks mixed in time, 4/6/8:',' '.join(f'{80*(base-max(own,seen(n,L,False))-after):4.0f}' for n in (4,6,8)))
