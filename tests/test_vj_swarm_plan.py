# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only: paper examples, disconnected replicas and real multi-process CLI."""

import concurrent.futures
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / 'tools' / 'swarm'
sys.path.insert(0, str(MOD))
import plan_fugue as f  # noqa: E402


def key(actor, seq):
    return f'{actor:032x}:{seq:08x}'


def element(nodes, key_, text, index):
    order = f.Order(nodes)
    left = order.visible()[index - 1] if index else None
    nodes[key_] = order.insert(key_, text, left)
    return key_


def values(nodes):
    return [nodes[k].text for k in f.Order(nodes).visible()]


class Semantics(unittest.TestCase):
    def test_paper_figure_7_reverse_right_origins_before_ids(self):
        # A, B, C concurrent. One writer sees A,C; another sees A,B. Choose
        # Y's ID smaller than X's: ordinary Fugue could yield AYXBC, Max cannot.
        a, b, c = {}, {}, {}
        for i, replica, text in [(1, a, 'A'), (2, b, 'B'), (3, c, 'C')]:
            element(replica, key(i, 1), text, 0)
        x, y = f.join(a, c), f.join(a, b)
        element(x, key(9, 1), 'X', 1)
        element(y, key(4, 1), 'Y', 1)
        for shuffled in itertools.permutations([a, b, c, x, y]):
            doc = {}
            for version in shuffled:
                doc = f.join(doc, version)
            self.assertEqual(''.join(values(doc)), 'AXYBC')

    def test_thirty_independent_runs_stay_contiguous_both_directions(self):
        seed = {}
        element(seed, key(99, 1), 'start', 0)
        element(seed, key(99, 2), 'end', 1)
        for forward in (True, False):
            doc = seed.copy()
            for i in reversed(range(30)):
                fork = seed.copy()
                for j in range(4):
                    element(fork, key(i, j + 1), f'{i}:{j}', 1 + (j if forward else 0))
                doc = f.join(doc, fork)
            body = values(doc)
            self.assertEqual((body[0], body[-1]), ('start', 'end'))
            groups = [body[k:k + 4] for k in range(1, 121, 4)]
            self.assertCountEqual(groups, [[f'{i}:{j}' for j in
                                  (range(4) if forward else reversed(range(4)))] for i in range(30)])

    def test_random_replica_histories_preserve_observed_order_and_converge(self):
        for trial in range(12):
            rng = random.Random(trial)
            replicas = [{} for _ in range(16)]
            for seq in range(1, 221):
                i = rng.randrange(len(replicas))
                local = replicas[i]
                old = f.Order(local).visible()
                if rng.randrange(3) == 0:
                    remote = rng.choice(replicas)
                    merged = f.join(local, remote)
                    now = f.Order(merged).visible()
                    for source in [old, f.Order(remote).visible()]:
                        self.assertEqual([x for x in source if x in now], [x for x in now if x in source])
                    replicas[i] = merged
                elif old and rng.randrange(4) == 0:
                    k = rng.choice(old)
                    f.remove(local, k)
                    self.assertEqual(f.Order(local).visible(), [j for j in old if j != k])
                else:
                    pos = rng.randrange(len(old) + 1)
                    k = element(local, key(i, seq), str(seq), pos)
                    self.assertEqual(f.Order(local).visible(), old[:pos] + [k] + old[pos:])
            def merge(versions):
                doc = {}
                for ver in versions:
                    doc = f.join(doc, ver)
                return doc
            expected = merge(replicas)
            rng.shuffle(replicas)
            self.assertEqual(values(merge(replicas + replicas)), values(expected))
            self.assertEqual(f.wire('f' * 32, merge(replicas)), f.wire('f' * 32, expected))

    def test_disconnected_delete_keeps_child_and_precedes_successor_tombstone(self):
        s = {}
        a = element(s, key(1, 1), 'a', 0)
        b = element(s, key(1, 2), 'b', 1)
        before_delete = s.copy()
        f.remove(s, b)
        c = element(s, key(1, 3), 'c', 1)
        self.assertEqual((s[c].parent, s[c].side), (b, 'L'))
        element(before_delete, key(2, 1), 'd', 2)
        f.remove(before_delete, a)
        self.assertEqual(values(f.join(s, before_delete)), ['c', 'd'])
        self.assertNotIn(b'"b"', f.wire('0' * 32, f.join(s, before_delete)))

    def test_deep_chain_and_capacity(self):
        nodes, parent = {}, None
        for i in range(1, f.MAX_BLOCKS + 1):
            k = key(1, i)
            nodes[k] = f.Block(k, parent, 'R', None, str(i))
            parent = k
        tree = f.Order(nodes)
        self.assertEqual(tree.visible(), list(nodes))
        with self.assertRaises(f.PlanError):
            tree.insert(key(1, f.MAX_BLOCKS + 1), 'too many', parent)
        with self.assertRaises(f.PlanError):
            f.wire('0' * 32, {k: f.Block(k, n.parent, 'R', None, 'a' * f.MAX_TEXT)
                                for k, n in nodes.items()})


class Command(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def cli(self, replica, *args, data=b'', ok=True, name='run'):
        env = dict(os.environ, VEGAJET_PLAN_DIR=str(self.base / replica), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run([str(ROOT/'vegajet-run'), 'swarm', 'plan', name, *args], input=data,
                           capture_output=True, env=env, timeout=30)
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0)
            self.assertNotIn(b'Traceback', p.stderr)
        return p.stdout if ok else p.stderr

    def test_disconnected_cli_edits_merge_in_any_order_and_replay(self):
        self.cli('nano', 'init')
        target = self.cli('nano', 'add', data=b'Run accepted?').decode().strip()
        seed = self.cli('nano', 'export')
        self.cli('qwen', 'merge', data=seed)
        self.cli('hy', 'merge', data=seed)
        self.cli('qwen', 'replace', target, data=b'Check the negative control')
        self.cli('hy', 'replace', target, data=b'Check reconnect behavior')
        x, y = self.cli('qwen', 'export'), self.cli('hy', 'export')
        for msg in (x, y, x, seed):
            self.cli('nano', 'merge', data=msg)
        for msg in (y, seed, x):
            self.cli('observer', 'merge', data=msg)
        self.assertEqual(self.cli('nano', 'export'), self.cli('observer', 'export'))
        self.assertCountEqual(self.cli('nano', 'show').splitlines(),
                              [b'Check reconnect behavior', b'Check the negative control'])
        self.cli('nano', 'add', '--after', target, data=b'stale edit', ok=False)
        self.cli('nano', 'delete', target)  # deleting an observed tombstone is idempotent
        self.assertEqual(self.cli('nano', 'export'), self.cli('observer', 'export'))

    def test_thirty_writer_processes_and_no_default_metrics(self):
        self.cli('same-host', 'init')
        with concurrent.futures.ThreadPoolExecutor(max_workers=30) as pool:
            futures = [pool.submit(self.cli, 'same-host', 'add', data=f'worker {i}'.encode())
                       for i in range(30)]
            receipts = {j.result().decode().strip() for j in futures}
        rows = json.loads(self.cli('same-host', 'show', '--ids'))
        self.assertEqual(len(receipts), 30)
        self.assertEqual(receipts, {r['id'] for r in rows})
        self.assertEqual(set(range(1, 31)), {int(k.split(':')[1], 16) for k in receipts})
        self.assertCountEqual([row['text'] for row in rows], [f'worker {i}' for i in range(30)])
        directory = self.base / 'same-host'
        self.assertEqual([p.name for p in directory.iterdir()], ['run.sqlite'])
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        self.assertEqual((directory / 'run.sqlite').stat().st_mode & 0o777, 0o600)

    def test_uncommitted_process_exit_rolls_back_state_and_sequencer(self):
        self.cli('local', 'init')
        self.cli('local', 'add', data=b'keep')
        baseline = self.cli('local', 'export')
        # Fault injection between updating BOTH fields and the transaction's commit.
        script = """
import os, sys
sys.path.insert(0,sys.argv[1])
from swarm_plan import transaction
with transaction(sys.argv[2], True) as db:
    db.execute("UPDATE plan SET seq=117,snapshot=x'01'")
    os._exit(47)
"""
        p = subprocess.run([sys.executable, '-B', '-c', script, str(MOD),
                            str(self.base/'local'/'run.sqlite')])
        self.assertEqual(p.returncode, 47)
        self.assertEqual(self.cli('local', 'export'), baseline)
        self.assertTrue(self.cli('local', 'add', data=b'next').strip().endswith(b':00000002'))

    def test_restore_then_merge_preserves_sequencer(self):
        self.cli('home', 'init')
        self.cli('home', 'add', data=b'1')
        db = self.base / 'home' / 'run.sqlite'
        backup = db.read_bytes()  # closed cleanly, no live journal
        self.cli('home', 'add', data=b'2')
        updated = self.cli('home', 'export')
        db.write_bytes(backup)
        self.cli('home', 'merge', data=updated)
        self.assertTrue(self.cli('home', 'add', data=b'3').strip().endswith(b':00000003'))

    def test_fanout_actual_entrypoint_updates_only_opted_in_plan(self):
        self.cli('local', 'init')
        cmd = [str(ROOT/'vegajet-run'), 'swarm', 'fanout', '--task', 'private-task-not-in-plan',
               '--out', str(self.base/'out'), '--workers', '4', '--runner', 'cmd',
               '--verify', 'test -s {}', '--worker-cmd',
               'if [ -n "$VJ_SWARM_PLAN" ]; then printf "lane %s" "$VJ_SWARM_WORKER" | '
               '"$VJ_SWARM_PLAN_CLI" swarm plan "$VJ_SWARM_PLAN" add >/dev/null || exit 1; fi; '
               'printf "private-artifact-not-in-plan"']
        env = dict(os.environ, VEGAJET_PLAN_DIR=str(self.base/'local'), SWARM_WORK_ROOT=str(self.base/'ws'),
                   SWARM_STATE_DIR=str(self.base/'metrics'), SCCACHE_DIR=str(self.base/'cache'))
        env['VJ_SWARM_PLAN'] = 'inherited-should-not-be-enabled'  # nested fanout negative control
        def run(*extra):
            return subprocess.run(cmd + list(extra), env=env, capture_output=True, timeout=30)
        no_plan = run()
        self.assertEqual(no_plan.returncode, 0, no_plan.stderr)
        self.assertNotIn('plan_receipt', json.loads(no_plan.stdout))
        self.assertEqual(json.loads(self.cli('local', 'show', '--ids')), [])
        no_such = run('--handoff-plan', 'missing')
        self.assertEqual(no_such.returncode, 2)
        got = run('--handoff-plan', 'run')
        self.assertEqual(got.returncode, 0, got.stderr)
        summary = json.loads(got.stdout)
        rows = json.loads(self.cli('local', 'show', '--ids'))
        notes = {r['id']: r['text'] for r in rows}
        self.assertEqual(notes.pop(summary['plan_receipt']),
                         summary['run_id'] + ': 4/4 workers passed verification.')
        self.assertCountEqual(notes.values(), [f'lane {i}' for i in range(1, 5)])

    def test_full_plan_does_not_turn_partial_fanout_into_success(self):
        rows = [[key(1, i), key(1, i - 1) if i > 1 else None, 'R', None, 'task']
                for i in range(1, f.MAX_BLOCKS + 1)]
        self.cli('local', 'merge', data=json.dumps({'v': 1, 'doc': 'a' * 32, 'blocks': rows}).encode())
        env = dict(os.environ, VEGAJET_PLAN_DIR=str(self.base/'local'), SWARM_WORK_ROOT=str(self.base/'ws'),
                   SWARM_STATE_DIR=str(self.base/'metrics'), SCCACHE_DIR=str(self.base/'cache'))
        p = subprocess.run([str(ROOT/'vegajet-run'), 'swarm', 'fanout', '--task', 'test',
                            '--out', str(self.base/'out'), '--workers', '1', '--runner', 'cmd',
                            '--worker-cmd', 'printf kept', '--handoff-plan', 'run'],
                           env=env, capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn('plan_error', json.loads(p.stdout))
        self.assertEqual((self.base/'out'/'winner.artifact.txt').read_text(), 'kept')
        self.assertEqual(len(json.loads(self.cli('local', 'show', '--ids'))), f.MAX_BLOCKS)

    def test_invalid_merges_and_text_are_atomic_and_do_not_echo_content(self):
        self.cli('one', 'init')
        self.cli('one', 'add', data=b'original')
        orig = self.cli('one', 'export')
        base = json.loads(orig)
        row = base['blocks'][0]
        k, other = key(2, 7), key(3, 5)
        wrong = dict(base, doc='0' * 32)
        badrows = [base['blocks'] * 2, [[row[0], None, 'R', None, 'secret-value']],
                   [[k, other, 'R', None, 'secret-value']],
                   [[k, other, 'R', None, 'x'], [other, k, 'L', None, 'y']],
                   [[k, None, 'L', None, 'x']], [[k, None, 'R', other, 'x']],
                   [[k, None, 'R', None, '\x1b[2J']], [[k, None, 'R', None, 'a' * (f.MAX_TEXT + 1)]]]
        payloads = [json.dumps(dict(base, blocks=z)).encode() for z in badrows]
        payloads += [json.dumps(wrong).encode(), b'{' + b'x' * f.MAX_SNAPSHOT, b'not-json-secret-value']
        for payload in payloads:
            err = self.cli('one', 'merge', data=payload, ok=False)
            self.assertNotIn(b'secret-value', err)
        for bad in (b'', b'\x00', b'\xff'):
            self.cli('one', 'add', data=bad, ok=False)
        self.assertEqual(self.cli('one', 'export'), orig)
        self.cli('one', 'init', name='../escape', ok=False)
        self.cli('one', 'init', ok=False)

    def test_lax_directory_symlink_or_checkout_refused(self):
        wide = self.base / 'wide'
        wide.mkdir(mode=0o755)
        wide.chmod(0o755)
        self.cli('wide', 'init', ok=False)
        self.assertFalse(any(wide.iterdir()))
        (self.base / 'elsewhere').symlink_to(wide, target_is_directory=True)
        self.cli('elsewhere', 'init', ok=False)
        (self.base / '.git').mkdir()
        self.cli('new', 'init', ok=False)
        self.assertFalse((self.base / 'new').exists())


if __name__ == '__main__':
    unittest.main()
