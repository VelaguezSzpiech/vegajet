#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
import copy
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('qualify', Path(__file__).resolve().parents[1] / 'tools/q4/lastkv/qualify.py')
Q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Q)


def fixture(stage=250000):
    common = dict(schema=1, run_id='test-only-synthetic', context=stage, slots=16,
                  artifact_sha256='a'*64, fixture_sha256='b'*64)
    api = dict(common, kind='api_capture', max_tokens=128, clients=[dict(
        fixture_id=str(i), start_s=0, first_s=1, last_s=2, end_s=2.1, prompt_tokens=stage-128,
        completion_tokens=100, client_decode_tps=99, recall_pass=True, finish_reason='stop') for i in range(16)])
    tel = dict(common, kind='operator_measured_mi50', tp=3, device='gfx906', active_slots_peak=16,
               evidence_ref='synthetic-test-only', telemetry_covers_entire_run=True,
               mutable_kv_host_bytes=0, routed_expert_host_bytes=0, parked_slots_peak=0,
               rank_peak_bytes=[25*Q.GIB]*3, quality=dict(omp_behavior_pass=True,tool_json_pass=True,
               cache_rollback_pass=True,evidence_ref='synthetic-test-only', reference='lastkv_adapted_checkpoint',
               ref_tokens=640,same_tokens=630,mean_kl=.001))
    return api,tel

class GateTests(unittest.TestCase):
    def test_evidence_passes(self):
        a,t=fixture(); result=Q.evidence_pair(a,t,250000,60,True)
        self.assertEqual(result['min_chat_tps'],99)
    def test_fail_missing_or_spilled(self):
        for field in ('mutable_kv_host_bytes','routed_expert_host_bytes','parked_slots_peak'):
            for v in (None,1,False):
                a,t=fixture(); t[field]=v
                with self.subTest(field=field,v=v), self.assertRaises(ValueError):
                    Q.evidence_pair(a,t,250000,60,True)
    def test_fail_wrong_rank(self):
        a,t=fixture(); t['rank_peak_bytes'][2]=Q.CAP+1
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
    def test_fail_simulator_or_wrong_tp(self):
        for field,value in [('kind','cpu_sim'),('tp',1),('active_slots_peak',15),('telemetry_covers_entire_run',False)]:
            a,t=fixture();t[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
    def test_fail_underfilled_or_slow(self):
        a,t=fixture();a['clients'][0]['prompt_tokens']=1000
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
        a,t=fixture();a['clients'][0].update(last_s=3,end_s=3.1,client_decode_tps=49.5)
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
    def test_reject_reference_and_identity(self):
        a,t=fixture(); t['quality']['reference']='stock_qwen4'
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
        a,t=fixture(); t['artifact_sha256']='c'*64
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
    def test_reject_queued_serial_decode(self):
        a,t=fixture(); a["clients"][15].update(first_s=2.2,last_s=3.2,end_s=3.3)
        with self.assertRaises(ValueError): Q.evidence_pair(a,t,250000,60,True)
    def test_same_context_control_only(self):
        stock, st = fixture()
        cand, ct = fixture()
        cand["run_id"] = ct["run_id"] = "candidate"
        cand["artifact_sha256"] = ct["artifact_sha256"] = "c"*64
        st["rank_peak_bytes"][0] += Q.GIB
        out = Q.matched_250k(stock, cand, st, ct)
        self.assertEqual(out["rank_peak_gib_saved"], [1., 0., 0.])
        self.assertEqual(out["min_chat_tps_delta"], 0.)
        for field, value in (("fixture_sha256", "f"*64), ("run_id", stock["run_id"]),
                             ("artifact_sha256", stock["artifact_sha256"]), ("max_tokens", 64)):
            a, t = copy.deepcopy(cand), copy.deepcopy(ct)
            a[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                Q.matched_250k(stock, a, st, t)

    def test_url_local_only(self):
        self.assertEqual(Q.check_url('http://127.0.0.1:8090/'),'http://127.0.0.1:8090')
        for url in ('https://localhost:8090','http://example.org:8090','http://localhost:8090/other','http://user@localhost:8090'):
            with self.assertRaises(ValueError):Q.check_url(url)

if __name__=='__main__':unittest.main()
