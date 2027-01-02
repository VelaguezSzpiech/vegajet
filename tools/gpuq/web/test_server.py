import unittest, server as s
N=iter(range(999))
def J(state, cards, max_sec=300, changed=1000, purpose='lane-a-x'):
    return dict(id=str(next(N)), mask=sum(1<<c for c in cards), state=state, cards=cards, max_sec=max_sec, changed=changed, created=900, wait=1200, purpose=purpose)
H = [dict(n=3, lane='lane-a', sec=x) for x in (100, 140, 180)] + [dict(n=1, lane='lane-b', sec=20)] * 3
class T(unittest.TestCase):
    def test_queue_order(self):
        q = [J('reserved', [0, 1, 2], changed=960), J('waiting', [1]), J('waiting', [2]), J('waiting', [0, 1, 2]), J('waiting', [1])]
        s.schedule(q, H, 1000)
        self.assertEqual(q[0]['eta_end'], 1100)                       # median 140 s
        self.assertEqual((q[1]['eta_start'], q[2]['eta_start']), (1100, 1100))   # side by side
        self.assertEqual(q[3]['eta_start'], 1120)
        self.assertEqual(q[4]['eta_start'], q[3]['eta_end'])          # no overtaking on a shared card
    def test_running_past_median(self):
        self.assertGreater(s.estimate(J('reserved', [0, 1, 2]), H, 170), 170)
        q = [J('reserved', [0, 1, 2], changed=500)]
        s.schedule(q, H, 1000); self.assertGreater(q[0]['eta_end'], 1000)
    def test_limits(self):
        self.assertEqual(s.estimate(J('waiting', [1], 10), H), 10)
        self.assertEqual(s.schedule([J('waiting', [0, 1, 2])] * 1, H, 0, worst=True), 300)
        self.assertEqual(s.expiry(J('waiting', [1])), 2100)
unittest.main()
