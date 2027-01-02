import unittest
import tempfile
from pathlib import Path
import broker


class Coordination(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/'jobs.db'
        self.q = broker.Queue(self.db)

    def test_fifo_intersection(self):
        a, b, c, d = [self.q.add(1000, m) for m in (1, 3, 2, 4)]
        self.assertTrue(self.q.claim(a))
        self.assertFalse(self.q.claim(b))
        self.assertFalse(self.q.claim(c))
        self.assertTrue(self.q.claim(d))
        self.assertFalse(self.q.cancel(a, 1000))
        self.assertFalse(self.q.cancel(b, 1001))
        self.assertTrue(self.q.cancel(b, 1000))
        self.assertTrue(self.q.claim(c))

    def test_restart(self):
        a = self.q.add(1000, 5)
        self.q.claim(a)
        self.q.add(1001, 1)
        q = broker.Queue(self.db)
        q.recover({a})
        b = q.add(1001, 1)
        self.assertFalse(q.claim(b))
        q.reap(set())
        self.assertTrue(q.claim(b))
        with self.assertRaises(RuntimeError):
            q.recover({'unknown'})

    def test_safety(self):
        good = 'ue: 0\nce: 0\nde: 0'
        broker.telemetry(200000000,74999,good)
        for cap in (160000000,165000000,175000000):
            broker.telemetry(cap,74999,good)
        for sample in [(200000001,42000,good),(225000000,42000,good),(159999999,42000,good),(0,42000,good),(155000000,75000,good),(200000000,75000,good),(200000000,0,good),
                       (200000000,42000,'ue: 0'),(200000000,42000,good.replace('de: 0','de: 1')),
                       (200000000,42000,good.replace('ue: 0','ue: 1'))]:
            with self.assertRaises(ValueError):
                broker.telemetry(*sample)

    def test_envelope(self):
        req = dict(cards='0,2',max_sec=600,loads=1,wait=1)
        self.assertEqual(broker.validate(req),5)
        for change in [dict(cards='0,0'),dict(cards='3'),dict(exclusive=True),dict(loads=5),dict(max_sec=1801),dict(campaign=True),dict(wait=-2),dict(override=True)]:
            with self.assertRaises(ValueError):
                broker.validate(req|change)

    def test_metadata_scope_and_restart(self):
        key = self.q.add(1000,5,dict(op='run',purpose='demo',session='local',max_sec=60,
                                     command='secret',reason='private'))
        self.q.claim(key)
        follower = self.q.add(1001,4)
        other = self.q.describe(1001)
        self.assertNotIn('purpose',other[0])
        self.assertEqual(other[1]['blocked_by'],[key])
        own = broker.Queue(self.db).describe(1000)[0]
        self.assertEqual(own['purpose'],'demo')
        self.assertEqual(own['cards'],[0,2])
        self.assertNotIn('reason',own)
        self.assertNotIn('command',own)
        self.q.finish(follower,'timeout')
        self.assertEqual(len(self.q.rows()),1)
        self.assertEqual(self.q.rows(True)[0]['state'],'timeout')

    def test_reject_bad_metadata(self):
        base=dict(cards='1',max_sec=60,loads=1,wait=0)
        for option in [dict(session='a\nb'),dict(progress='1'),dict(purpose='x'*257),
                       dict(campaign=1),dict(loads=True),dict(reason=None)]:
            with self.assertRaises(ValueError):
                broker.validate(base|option)

    def test_populated_cgroup_never_released(self):
        from unittest.mock import patch, Mock
        key='a'*32
        event=Mock()
        event.parent.name=f'gpuq-job-2-{key}.service'
        event.read_text.return_value='populated 1\n'
        with patch.object(broker.sp,'check_output',return_value=''), patch.object(Path,'glob',return_value=[event]):
            with self.assertRaisesRegex(RuntimeError,'populated'):
                broker.units('gpuq-job-')
            event.read_text.return_value='populated 0\n'
            self.assertEqual(broker.units('gpuq-job-'),{})

    def test_stop_flags_remain_latched(self):
        from unittest.mock import patch
        site=self.db.parent
        admit=site/'admit'
        admit.touch()
        with patch.multiple(broker,ADMIT=admit,HOLD=site/'HOLD',SITE=site):
            for flag in ['NO-GPU-STOP','TRIPPED','HOLD']:
                marker=site/flag
                marker.touch()
                with self.assertRaises(ValueError):
                    broker.guarded()
                self.assertTrue(marker.exists())
                marker.unlink()

    def test_stale_guard_closed(self):
        from unittest.mock import patch
        import os
        site=self.db.parent
        beat=site/'heartbeat'
        beat.touch()
        os.utime(beat,(1,1))
        with patch.multiple(broker,ADMIT=beat,HOLD=site/'HOLD',SITE=site):
            with self.assertRaisesRegex(ValueError,'heartbeat'):
                broker.guarded()
