"""One-card jobs side by side ahead of multi-card jobs: rule and starvation limits."""
import random, tempfile, unittest
from pathlib import Path
import broker

T = 100000
def J(i, mask, max_sec=60, lane=None, state='waiting', wait=3600, created=T, **k):
    return dict(id=i, mask=mask, state=state, created=created, max_sec=max_sec, wait=wait, purpose=f'lane-{lane or i}-x', **k)
def go(*rows, now=T): return broker.startable(list(rows), now)

class Rule(unittest.TestCase):
    def test_group(self):
        self.assertEqual(go(J('B',7),J('a',1),J('b',2),J('c',4)), ({'a','b','c'},{'B'}))
        self.assertEqual(go(J('B',7),J('a',1)), ({'B'},set()))                      # no partner
        self.assertEqual(go(J('B',7),J('a',1),J('a2',1)), ({'B'},set()))            # same card is no group
        self.assertEqual(go(J('r',1,state='reserved'),J('B',7),J('b',2)), ({'b'},{'B'}))  # joins a running one
        self.assertEqual(go(J('r',7,state='reserved'),J('B',7),J('a',1),J('b',2)), (set(),set()))
    def test_limits(self):
        self.assertEqual(go(J('B',7),J('a',1,121),J('b',2)), ({'B'},set()))         # too long
        late = J('B',7,overtaken_at=T-100)
        self.assertEqual(go(late,J('a',1,30),J('b',2,30)), ({'B'},set()))
        self.assertEqual(go(late,J('a',1,20),J('b',2,20))[1], {'B'})
        self.assertEqual(go(J('B',7,overtaken_at=T-3),J('a',1,120),J('b',2,120))[1], {'B'})   # still starting
        self.assertEqual(go(J('B',7,wait=50),J('a',1),J('b',2)), ({'B'},set()))     # would expire
    def test_order(self):
        self.assertEqual(go(J('B',7),J('a',1,300),J('a2',1),J('b',2),J('c',4))[0], {'b','c'})  # a2 stays behind a
        self.assertEqual(go(J('B',7,lane='q'),J('a',1,lane='q'),J('b',2)), ({'B'},set()))     # own lane
        self.assertEqual(go(J('B',7),J('a',1,300,lane='q'),J('b',2,lane='q'),J('c',4)), ({'B'},set()))
    def test_unknown_details_keep_fifo(self):
        rows = [dict(id=str(i),mask=m,state='waiting',created=T) for i,m in enumerate((7,1,2))]
        self.assertEqual(broker.startable(rows,T), ({'0'},set()))
    def test_switch(self):
        self.assertEqual(broker.startable([J('B',7),J('a',1),J('b',2)],T,False), ({'B'},set()))
    def test_database(self):
        with tempfile.TemporaryDirectory() as d:
            q = broker.Queue(Path(d)/'j.db')
            add = lambda m,n: q.add(1000,m,dict(op='run',purpose=n,session='',max_sec=60,wait=3600))
            B,a,b = add(7,'lane-p-1'),add(1,'lane-q-1'),add(2,'lane-r-1')
            self.assertFalse(q.claim(B)); self.assertTrue(q.claim(a)); self.assertTrue(q.claim(b)); self.assertFalse(q.claim(B))
            v = {r['id']:r for r in q.describe(1000)}
            self.assertTrue(v[B]['overtaken_at'] and v[a]['moved_up'] and v[b]['moved_up'])
            q.reap(set()); self.assertTrue(q.claim(B)); self.assertNotIn('moved_up', {r['id']:r for r in q.describe(1000)}[B])
    def test_random_queues(self):
        """Every big job starts at most 125 s after the cards were ready for it, nothing overlaps, nothing starves."""
        import os; k,w = map(int,os.environ.get("SHARD","0/12").split("/"))
        for seed in range(k,120,w):
            rnd = random.Random(seed); rows=[]; now=T; n=0; ends={}; ready={}; done=0
            while done<25:
                self.assertLess(now,T+40000)
                if n<25 and rnd.random()<.08:
                    m=rnd.choice((7,7,1,2,4,1,2,4,3)); rows.append(J(str(n),m,rnd.choice((10,60,120,170,300)),lane=rnd.randrange(8),wait=86400,created=now)); n+=1
                for r in [r for r in rows if r['state']=='reserved' and ends[r['id']]<=now]: rows.remove(r); done+=1
                for r in rnd.sample(rows,len(rows)):
                    if r['state']!='waiting': continue
                    ok,held = broker.startable(rows,now)
                    for h in rows:
                        if h['id'] in held: h.setdefault('overtaken_at',now)
                    if r['id'] in ok:
                        self.assertFalse(any(o['state']=='reserved' and o['mask']&r['mask'] for o in rows))
                        i=rows.index(r)
                        self.assertFalse(any(o['state']=='waiting' and o['mask']==r['mask'] for o in rows[:i]))
                        if r['mask'].bit_count()>1:
                            self.assertFalse(any(o['state']=='waiting' and o['mask']&r['mask'] for o in rows[:i]))
                        r['state']='reserved'; ends[r['id']]=now+(r['max_sec'] if rnd.random()<.5 else rnd.randint(1,r['max_sec']))
                for i,r in enumerate(rows):     # the clock of a held-back job never passes 125 s of card use by overtakers
                    if r['state']=='waiting' and 'overtaken_at' in r:
                        for o in rows[i+1:]:
                            if o['state']=='reserved' and o['mask']&r['mask']: self.assertLessEqual(ends[o['id']],r['overtaken_at']+125)
                now+=1
unittest.main()
