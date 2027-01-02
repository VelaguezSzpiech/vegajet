#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent per-page RAM footprints, reverse promotion and byte pressure."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from driver import Occupancy


def payload(n,kv,mode):
    size=n*4
    def add(part,layer,b):
        nonlocal size
        if not b:
            return
        split=mode=="all" or (mode=="mixed" and
                               ((part=="window" and layer%3==1) or
                                (part=="packed" and layer%2==0)))
        size+=(b+1)*(3 if split else 1)
    for i in range(30):
        add("window",i,1024*1152)
    for i in range(12):
        add("raw",i,64*512)
        add("near",i,2048*1152)
        add("keys",i,n//4*512)
        add("screen",i,n//4*144)
        add("packed",i,max(0,n//4-512)*(2376 if kv==8 else 1608))
    return size


class Faults(unittest.TestCase):
    def reset(self):
        self.target=Occupancy()
        self.slots=[]
        self.events=[]

    def append(self,kv,scope,n,mode,reused=0):
        ids=(scope,)*(n+1)
        turn=SimpleNamespace(q=dict(cache_session=scope),mode="multi",shared=0,
                             expect=reused,ids=ids)
        if reused:
            earlier=next(i for i,s in enumerate(self.slots) if s[:2]==(scope,reused))
            self.slots.append(self.slots.pop(earlier))
        old=len(self.slots)
        self.slots.append((scope,n,payload(n,kv,mode)))
        while len(self.slots)>8 or sum(s[2] for s in self.slots)>805306368:
            self.slots.pop(0)
        row=dict(kind="private",cut=n,entries=len(self.slots),resident=sum(s[2] for s in self.slots))
        # A one-byte difference cannot come from an extra *pair* of private frames.
        with self.assertRaises(ValueError):
            deepcopy(self.target).check(turn,[dict(row,resident=row["resident"]+1)],kv)
        # Even a representable image cannot discard a retained entry gratuitously.
        if len(self.slots)>1:
            altered=dict(row,entries=len(self.slots)-1,resident=row["resident"]-self.slots[0][2])
            with self.assertRaises(ValueError):
                deepcopy(self.target).check(turn,[altered],kv)
        self.target.check(turn,[row],kv)
        actual=[(s,len(t),v) for s,t,v in reversed(self.target.images)]
        self.assertEqual(self.slots,actual)
        self.events.append(old+1-len(actual))

    def test_compression(self):
        for kv in (5,8):
            for cut in (512,1024,1280,2048,2176,2560,2688,3456):
                for mode in ("none","all","mixed"):
                    self.reset()
                    self.append(kv,"private",cut,mode)

    def test_slots(self):
        for kv in (5,8):
            self.reset()
            for i in range(9):
                self.append(kv,str(i),512,"none")
            self.assertEqual(self.events,[0]*8+[1])

    def test_bytes(self):
        for kv in (5,8):
            self.reset()
            for i in range(4):
                self.append(kv,str(i),3456,"all")
            self.assertEqual(self.events,[0,0,0,1])
            self.reset()
            # Touch the oldest key between filling the eighth slot and
            # publishing a large new image. At least two images must leave.
            for i in range(8):
                self.append(kv,str(i),2560,"mixed" if i%2 else "none")
            self.assertEqual(self.events,[0]*8)
            self.append(kv,"0",3456,"all",2560)
            self.assertGreaterEqual(self.events[-1],2)
            self.assertEqual([x[:2] for x in self.slots[-2:]],[("0",2560),("0",3456)])


if __name__=="__main__":
    unittest.main()
