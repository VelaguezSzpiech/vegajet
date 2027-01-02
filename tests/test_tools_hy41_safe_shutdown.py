#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Safety candidate through the staged new HY41 five-field supervisor, CPU only."""
import ast
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from tools.hy41.stage_safe_supervisor import stage
from tools.thermal_process import read_hy41_frame

REPO=Path(__file__).resolve().parents[1]


def module(path):
    spec=importlib.util.spec_from_file_location("staged_guard",path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class SafeShutdown(unittest.TestCase):
    def test_staged_candidate_refuses_bad_source_without_mutating_other_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ("guarded.py","hy41_serve.py"):
                shutil.copyfile(REPO/"tools/hy41"/name,root/name)
            before=(root/"guarded.py").read_bytes()
            (root/"hy41_serve.py").write_text("wrong source")
            with self.assertRaises(ValueError):
                stage(root)
            self.assertEqual((root/"guarded.py").read_bytes(),before)

    def test_staged_server_no_longer_reports_a_stale_five_field_reading(self):
        import time
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ("guarded.py","hy41_serve.py"):
                shutil.copyfile(REPO/"tools/hy41"/name,root/name)
            stage(root)
            node=next(n for n in ast.parse((root/"hy41_serve.py").read_text()).body
                      if isinstance(n,ast.FunctionDef) and n.name=="heat")
            env={"os":os,"time":time,"read_hy41_frame":read_hy41_frame}
            exec(compile(ast.Module(body=[node],type_ignores=[]),"<staged status>","exec"),env)
            path=root/"heat"
            with mock.patch.dict(os.environ, {"HY41_HEAT":str(path)},clear=True):
                t=time.monotonic_ns()
                path.write_text(f"56 70 115 0 {t}\n")
                self.assertEqual(env["heat"](),[56,70,115,0,t])
                path.write_text(f"56 70 115 0 {t-1_000_000_000}\n")
                self.assertIsNone(env["heat"]())

    def test_actual_staged_supervise_stops_owned_child_after_watcher_fault(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ("guarded.py","hy41_serve.py"):
                shutil.copyfile(REPO/"tools/hy41"/name,root/name)
            stage(root)
            sys.path.insert(0,str(REPO/"tools"))
            try:
                guard=module(root/"guarded.py")
            finally:
                sys.path.pop(0)
            children=[]
            snapshots=[]
            paths=[]
            class FakeWatch:
                peaks=[56,70,115]
                def publish(self,path):
                    paths.append(path)
                    if len(paths)>2:
                        raise RuntimeError("synthetic watcher failure")
                    import time
                    t=time.monotonic_ns()
                    path.write_text(f"56 70 115 0 {t}\n")
                    snapshots.append(read_hy41_frame(path))
                    return True
            real_popen=subprocess.Popen
            def spawn(*args,**kwargs):
                child=real_popen(*args,**kwargs)
                children.append(child)
                return child
            real_read=Path.read_text
            def fake_mem(path,*args,**kwargs):
                if str(path)=="/proc/meminfo":
                    return "MemAvailable: 99999999 kB\n"
                return real_read(path,*args,**kwargs)
            with mock.patch.dict(os.environ,GPUQ_JOB_ID="fixture",GPUQ_CARDS="0,1,2"), \
                    mock.patch.object(guard,"Watch",FakeWatch), \
                    mock.patch.object(guard.subprocess,"run"), \
                    mock.patch.object(guard.subprocess,"Popen",side_effect=spawn), \
                    mock.patch.object(guard.signal,"signal"), \
                    mock.patch.object(Path,"read_text",fake_mem):
                with self.assertRaisesRegex(RuntimeError,"synthetic watcher failure"):
                    guard.supervise([sys.executable,"-c","import signal,time; signal.signal(signal.SIGINT,signal.SIG_IGN); time.sleep(60)"])
            self.assertEqual(len(children),1)
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(paths[0].exists())
            self.assertEqual(len(snapshots),2)
            self.assertTrue(all(x and x[:4]==[56,70,115,0] for x in snapshots))


if __name__=="__main__":
    unittest.main()
