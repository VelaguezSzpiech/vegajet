import tempfile, unittest
from pathlib import Path
import broker
class Drain(unittest.TestCase):
    def test_emptied(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t); used=[]
            for i,b in enumerate(('<pci-0c>','<pci-45>','<pci-48>')):
                d=t/'pci'/b; d.mkdir(parents=True); (d/'vendor').write_text('0x1002\n'); (d/'mem_info_vram_used').write_text('1000'); used.append(d/'mem_info_vram_used')
                r=t/'drm'/f'renderD{130-i}'; r.mkdir(parents=True); (r/'device').symlink_to(d)
            self.assertTrue(broker.emptied(7,t/'drm')); used[1].write_text(str(512<<20))
            self.assertEqual([broker.emptied(m,t/'drm') for m in (1,2,4,5,7)],[True,False,True,True,False])
            used[1].unlink(); self.assertTrue(broker.emptied(7,t/'drm'))
    def test_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            q=broker.Queue(Path(t)/'j.db'); a=q.add(1,1); b=q.add(1,7); c=q.add(1,2); q.claim(a)
            self.assertEqual([q.blocked(k) for k in (b,c)],[True,False])
unittest.main()
