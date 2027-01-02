"""CPU-only verification of the watcher and launch lifecycle without opening a device."""
import os,sys,unittest,tempfile,subprocess as sp,time
from unittest.mock import patch
from pathlib import Path
import cert_watch as watch
import certify

class TestWatch(unittest.TestCase):
 def test_no_grant(self):
  with patch.dict(os.environ,{'SPRINT_CERT_TAG':'cert-test'},clear=True),patch.object(sp,'run',side_effect=AssertionError):
   with self.assertRaises(RuntimeError):watch.main()
 def test_child(self):
  # The only payload is a sleeping Python process; all grant and sensor I/O stubbed.
  for fail in (False,True):
   with tempfile.TemporaryDirectory() as d:
    w=Path(d); n=[0]; env={'SPRINT_CERT_TAG':'cert-test','GPUQ_CARDS':'0,1,2','GPUQ_JOB_ID':'offline','GUARD_MEM':'72','GUARD_JUNCTION':'80','HY41_HEAT':'offline','SPRINT_CERT_END':str(int(time.time()+170))}
    def monitor(*_):
     n[0]+=1
     if n[0]==4:
      if fail:raise RuntimeError('missing offline sensor')
      (w/'cert-test.stop').touch()
     return [1,2,3]
    cmd=['unused',sys.executable,'-B','-c','import signal,time,sys; signal.signal(signal.SIGINT,lambda *_:sys.exit(0));time.sleep(5)']
    with patch.dict(os.environ,env,clear=True),patch.object(sp,'run') as check,patch.object(watch.s,'sensors',return_value=monitor),patch.object(watch.s,'WORK',w),patch.object(sys,'argv',cmd):
     if fail:
      with self.assertRaisesRegex(RuntimeError,'missing offline sensor'):watch.main()
     else: watch.main()
     check.assert_called_once_with(['gpuq','verify'],timeout=5,check=True)
     self.assertTrue((w/'cert-test.meter').is_file())
 def test_verify(self):
  import json
  certify.tag='ae8843a5'; data=json.loads((certify.w/'cert-stage-ae8843a5.json').read_text())
  certify.verify(Path(data['live']),data)
  with self.assertRaises(RuntimeError):certify.verify(Path(data['live']),dict(data,sha256='bad'))

if __name__=='__main__':unittest.main()
