import os, tempfile, unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import warm_arms as warm

class TestNano(unittest.TestCase):
    def test_native(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"joint.plan"
            p.write_text("load 8192\nvariant trial fast 16384 3938\nvariant trial cand 16384 3938\nvariant confirm fast 16384 3938\n")
            def build(spec, **kw):
                return warm.build_plan("nano",warm.parse_arms(spec),["/test/nano-engine"],nano_plan=str(p),**kw)
            plan=build("fast;cand")
            self.assertEqual(plan["arm_sequence"],"fast -> cand -> fast")
            self.assertEqual(plan["runner_script"].count("/test/nano-engine"),1)
            self.assertIn("M5N_FAST_PLAN="+str(p),plan["runner_script"])
            self.assertIn("--stop-on-disconnect",plan["gpuq_command"])
            self.assertIn("--power-cap 175"," ".join(plan["gpuq_command"]))
            for spec in ["fast", "fast;cand;bogus", "fast:FLAG=1;cand"]:
                with self.assertRaises(ValueError):build(spec)
            with self.assertRaises(ValueError):build("fast;cand",max_sec=1801)
            with self.assertRaises(ValueError):build("fast;cand",cards="0")

    def test_sentinel_is_forwarded_to_heat_guard(self):
        import contextlib, io, json
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"joint.plan"
            p.write_text("variant trial fast 16384 3938\n")
            out = io.StringIO()
            args = ["--engine","nano","--dry-run","--json","--arms","fast",
                    "--nano-plan",str(p),"--cmd","/bin/echo","heat-guard","--",
                    "bash","bench-job","--json"]
            with contextlib.redirect_stdout(out):
                self.assertEqual(warm.main(args),0)
            plan=json.loads(out.getvalue())
            self.assertEqual(plan["command"],args[args.index("--cmd")+1:])
