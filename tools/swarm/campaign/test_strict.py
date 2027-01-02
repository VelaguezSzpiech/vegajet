import json
import time
import unittest
from types import SimpleNamespace as Row
from unittest.mock import patch, Mock
from hermes_cli import goals as g
from tools.todo_tool import TodoStore, todo_tool


class Strict(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.rows = []
        self.db.messages.read_transcript.side_effect = lambda sid, opts: [r for r in self.rows if r.id > (opts.after_id or 0)]
        for name, val in [('load_goal', None), ('save_goal', None), ('_get_session_db', self.db)]:
            mock = patch.object(g, name, return_value=val)
            mock.start()
            self.addCleanup(mock.stop)
        self.m = g.GoalManager('offline',default_max_turns=500)
        self.s = self.m.set('[campaign 3d yolo strict] ids=A,B Build and test both changes')
        self.store = TodoStore()

    def emit(self, statuses, paired=True):
        i = len(self.rows)+1
        call = {'id':str(i),'function':{'name':'todo_list','arguments':'{}'}}
        self.rows.append(Row(id=i, role='assistant',tool_calls=[call],timestamp=time.time()))
        items = [{'id':k,'content':'Implement '+k,'status':v} for k,v in statuses.items()]
        self.rows.append(Row(id=i+1,role='tool',tool_call_id=str(i) if paired else 'bogus',timestamp=time.time(),content=todo_tool(items,store=self.store)))

    def done(self,proof='PROOF A: tests/a.log 4 passed\nPROOF B: tests/b.log 5 passed',delegations=0):
        with patch.object(g,'judge_goal',return_value=('done','looks good',False,None,False)):
            return self.m.evaluate_after_turn(proof,active_delegations=delegations)

    def test_missing(self):
        self.assertTrue(self.done()['should_continue'])
        self.assertIn('todo_list',self.m.next_continuation_prompt())

    def test_unpaired(self):
        self.emit({'A':'completed','B':'completed'},False)
        self.assertTrue(self.done()['should_continue'])

    def test_deleted_and_cancelled(self):
        self.emit({'A':'completed','B':'pending','C':'in_progress'})
        self.emit({'A':'completed','B':'cancelled'})
        r=self.done();self.assertTrue(r['should_continue'])
        self.assertIn('C: missing',r['continuation_prompt'])
        self.assertIn('B: cancelled',r['continuation_prompt'])

    def test_restore_and_proof(self):
        self.emit({'A':'completed','B':'pending'})
        self.assertTrue(self.done('PROOF A: tests/a.log 4 passed')['should_continue'])
        self.m._state=g.GoalState.from_json(self.s.to_json())
        self.emit({'A':'completed','B':'completed'})
        self.assertTrue(self.done('done')['should_continue'])
        self.assertEqual('done',self.done('PROOF B: tests/b.log 5 passed')['status'])

    def test_reopened(self):
        self.emit({'A':'completed','B':'pending'});self.done()
        self.emit({'A':'pending','B':'completed'});self.done()
        self.emit({'A':'completed','B':'completed'})
        self.assertTrue(self.done('finished')['should_continue'])

    def test_live_workers(self):
        self.emit({'A':'completed','B':'completed'})
        self.assertNotEqual('done',self.done(delegations=1)['status'])

    def test_missing_required(self):
        self.emit({'A':'completed'})
        self.assertTrue(self.done()['should_continue'])

    def test_pause(self):
        self.m.pause(); self.assertFalse(self.done()['should_continue'])
        self.db.messages.read_transcript.assert_not_called()

    def test_mode(self):
        self.assertIn('strict',self.m.status_line().lower())
        self.assertEqual(self.s.max_turns,1500)
        self.assertIn('YOLO-local',self.m.status_line())
        self.m.set('[campaign 7d strict] Implement all tasks')
        self.assertNotIn('YOLO-local',self.m.status_line())
        self.assertTrue(self.done()['should_continue'])

if __name__=='__main__':unittest.main()
