import importlib.util, json, os, socket, subprocess, sys, tempfile, unittest
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
def load(n, f):
    s = importlib.util.spec_from_file_location(n, H/f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
G, W = load('g', 'faultguard.py'), load('w', 'worker.new.py')
L = 'amdgpu <pci-48>:  Process probe pid 77 thread probe pid 77'
class T(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); G.DIR = Path(t.name); W.FAULTS = t.name + '/'
    def test_lane(self):
        for cwd, env in (('/srv/dev/projects/hy41-flash/attn/src/x', {}), ('/srv/dev/projects/hy41-flash', {'VJ_LANE': 'attn'}), (__import__('os').path.expandvars('$HOME b/c'), {}), ('/srv/dev/projects/one', {})):
            G.write('lane-%s.json' % G.lane(cwd, env), dict(blocked=True)); self.assertIn('blocked', W.refusal(cwd, env))
        self.assertIsNone(W.refusal('/srv/dev/projects/hy41-flash/other', {}))
    def test_fault_then_second(self):
        cwd = '/srv/dev/projects/p/a'
        self.assertIsNone(W.refusal(cwd, {}))
        G.fault(L, lambda p: ('j1', 'p@a'), 1000); G.fault(L, lambda p: ('j1', 'p@a'), 1001)
        d = G.read('lane-p@a.json'); self.assertEqual((len(d['faults']), d['repeat']), (1, False)); self.assertIn('blocked', W.refusal(cwd, {}))
        G.fault(L, lambda p: ('j2', 'p@a'), 2000); self.assertTrue(G.read('lane-p@a.json')['repeat'])
        G.fault(L, lambda p: ('j3', 'p@a'), 200000); self.assertFalse(G.read('lane-p@a.json')['repeat'])
    def test_agents_clear(self):
        cwd, f = '/srv/dev/projects/p/a', G.DIR/'proof'; one, two = 'a'*40, 'b'*40
        G.fault(L, lambda p: ('j1', 'p@a')); self.assertRaises(SystemExit, G.clear, 'p@a', 'short'); G.clear('p@a', one); self.assertIsNone(W.refusal(cwd, {}))
        G.fault(L, lambda p: ('j2', 'p@a')); self.assertIn('blocked', W.refusal(cwd, {}))
        self.assertRaises(SystemExit, G.clear, 'p@a', two); f.write_text('PASS'); os.utime(f, (1, 1)); self.assertRaises(SystemExit, G.clear, 'p@a', two, str(f))
        os.utime(f); self.assertRaises(SystemExit, G.clear, 'p@a', one, str(f)); G.clear('p@a', two, str(f)); self.assertIsNone(W.refusal(cwd, {}))
        G.fault(G.BLOCKED); self.assertIn('agent-reboot', W.refusal('/x', {})); G.clear('hang', one); self.assertIsNone(W.refusal('/x', {}))
    def test_not_a_job(self):
        self.assertIsNone(G.fault(L, lambda p: None)); self.assertIsNone(G.fault('amdgpu <pci-48>: something else'))
    def test_hang_until_restart(self):
        G.fault('3,1,1,-;' + G.BLOCKED + ', ...'); self.assertIn('agent-reboot', W.refusal('/x', {}))
        G.write('hang.json', dict(boot='another boot')); self.assertIsNone(W.refusal('/x', {}))
    def test_worker_runs_and_refuses(self):
        for guard, want in ((False, 'exit'), (True, 'error')):
            src = (H/'worker.new.py').read_text().replace("'/var/lib/gpuq-faults/'", repr(W.FAULTS)); f = G.DIR/'w.py'; f.write_text(src)
            G.write('hang.json', dict(boot=G.BOOT.read_text().strip() if guard else 'x'))
            a, b = socket.socketpair(); c, d = socket.socketpair()
            p = subprocess.Popen([sys.executable, '-I', str(f), 'k', '0', '9', 'fixture'], stdin=b); b.close()
            self.assertEqual(a.recv(1), b'R'); socket.send_fds(a, [b'G'], [d.fileno()]); d.close()
            r = c.makefile('rb'); self.assertIn(b'ready', r.readline())
            n = os.open('/dev/null', os.O_RDWR); socket.send_fds(c, [b'F'], [n]*3); os.close(n)
            m = json.dumps([['true'], '/tmp', dict(PATH='/usr/bin:/bin', GUARD_TEST='1')]).encode(); c.sendall(len(m).to_bytes(4, 'big') + m)
            self.assertIn(want, json.loads(r.readline())); p.wait(9); a.close(); c.close()
unittest.main()
