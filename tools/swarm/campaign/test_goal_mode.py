"""Exercise the shared Hermes goal manager without accessing live user state."""
import unittest
from unittest.mock import patch
from hermes_cli import goals as g


class GoalMode(unittest.TestCase):
    def setUp(self):
        self.state = g.GoalState('[campaign] Complete A and B', max_turns=12)
        with patch.object(g, 'load_goal', return_value=self.state):
            self.m = g.GoalManager('offline')
        save = patch.object(g, 'save_goal')
        save.start()
        self.addCleanup(save.stop)

    def turn(self, *answers):
        with patch.object(g, 'judge_goal', side_effect=[(v, reason, False, None, False) for v,reason in answers]) as j:
            result = self.m.evaluate_after_turn('One item needs authorization.')
            self.assertEqual(len(answers), j.call_count)
            return result

    def test_partial(self):
        result = self.turn(('blocked','A needs permission'),('continue','Run independent B tests'))
        self.assertTrue(result['should_continue'])
        self.assertIn('Run independent B tests',result['continuation_prompt'])
        self.assertIn('Campaign mode',self.m.status_line())
        self.assertEqual(g.GoalState.from_json(self.state.to_json()).campaign_replans,1)

    def test_cap(self):
        for _ in range(2):
            self.assertTrue(self.turn(('blocked','item failed'),('continue','check a different item'))['should_continue'])
        self.assertEqual('paused',self.turn(('blocked','no progress'))['status'])

    def test_no_permission(self):
        self.assertEqual('paused',self.turn(('blocked','approval'),('blocked','all remaining work needs approval'))['status'])

    def test_ordinary_goal(self):
        self.state.goal='normal goal'
        self.assertEqual('paused',self.turn(('blocked','owner'))['status'])

    def test_explicit_stop(self):
        self.m.pause()
        self.assertFalse(self.turn()['should_continue'])

    def test_budget(self):
        self.state.max_turns=1
        self.assertFalse(self.turn(('blocked','end'))['should_continue'])

    def test_done(self):
        self.assertEqual('done',self.turn(('done','verified'))['status'])

    def test_prompt(self):
        for prompt in [self.m.next_continuation_prompt(),g.goal_kick_prompt(self.state.goal,'')]:
            self.assertIn('Campaign mode',prompt)
            self.assertNotIn('say so clearly and stop',prompt)

    def multi(self):
        self.m.default_max_turns = 500
        self.state = self.m.set('[campaign 3d] Implement independent tasks A through Z')

    def test_multi_budget(self):
        self.multi()
        self.assertEqual(self.state.max_turns,1500)
        self.assertIn('Campaign mode',g.goal_kick_prompt(self.state.goal,''))
        self.assertIn('deadline',self.m.status_line())
        self.assertEqual(self.m.set('[campaign 7d] X',max_turns=42).max_turns,42)
        self.assertEqual(self.m.set('ordinary').max_turns,500)

    def test_multi_replan_persistence(self):
        self.multi()
        for i in range(8):
            self.assertTrue(self.turn(('blocked','A blocked'),('continue',f'Run independent test {i}'))['should_continue'])
            self.m._state=g.GoalState.from_json(self.m.state.to_json())
        self.assertFalse(self.turn(('blocked','exhausted'))['should_continue'])

    def test_multi_repeated_action(self):
        self.multi()
        self.turn(('blocked','A'),('continue','Run test B'))
        result=self.turn(('blocked','A'),('continue',' RUN test B. '))
        self.assertFalse(result['should_continue'])

    def test_multi_deadline(self):
        self.multi()
        with patch.object(g.time,'time',return_value=self.state.created_at+3*86400):
            self.assertEqual('paused',self.turn()['status'])
            self.assertIsNone(self.m.resume())
            self.assertIsNone(self.m.next_continuation_prompt())

    def test_multi_checkpoint(self):
        self.multi()
        self.turn(('continue','Task C verified, next D'))
        self.m._state=g.GoalState.from_json(self.state.to_json())
        self.assertIn('Task C verified',self.m.next_continuation_prompt())
        self.m.pause(); self.m.resume()
        self.assertEqual(1,self.m.state.turns_used)

    def test_multi_temporary_judge_failure(self):
        self.multi()
        with patch.object(g,'judge_goal',return_value=('continue','judge error: TimeoutError',False,None,True)):
            result=self.m.evaluate_after_turn('Task A in progress')
        self.assertEqual('wait',result['verdict'])
        self.assertTrue(self.m.is_waiting())
        self.m.pause();self.assertFalse(self.turn()['should_continue'])

    def test_yolo_scope(self):
        for prefix,days in [('[campaign yolo]',1),('[campaign 3d yolo]',3)]:
            self.m.default_max_turns=500
            goal=prefix+' Build and verify the project'
            s=self.m.set(goal)
            self.assertEqual(s.max_turns,500*days)
            self.assertIn('YOLO-local',self.m.status_line())
            self.m._state=g.GoalState.from_json(s.to_json())
            for prompt in [g.goal_kick_prompt(goal,None),self.m.next_continuation_prompt()]:
                self.assertIn('isolated local Git commits',prompt)
                self.assertIn('no push',prompt)

    def test_yolo_judge(self):
        self.m.set('[campaign 7d yolo] Test the harness')
        with patch.object(g,'judge_goal',side_effect=[('blocked','commit',False,None,False),('continue','test in detached clone',False,None,False)]) as j:
            self.assertTrue(self.m.evaluate_after_turn('Need permission to commit')['should_continue'])
            for call in j.call_args_list:
                self.assertIn('isolated local Git commits',' '.join(call.kwargs['subgoals'] or []))
        self.assertFalse(self.m.state.subgoals)

    def test_no_yolo_inheritance(self):
        for goal in ['[campaign 3d] discuss yolo','normal [campaign yolo] X','[campaign] X','[campaign 8d yolo] X']:
            self.m.set(goal)
            self.assertNotIn('YOLO-local',self.m.status_line())
            self.assertNotIn('isolated local Git commits',self.m.next_continuation_prompt())

if __name__ == '__main__':unittest.main()
