"""Execute the full service watchdog against three fake hwmon endpoints and a synthetic child."""
import builtins, contextlib, glob, io, os, runpy, signal, subprocess, sys
from unittest.mock import patch, Mock

def run(j, m, expected, env=None):
    child=Mock()
    child.poll.side_effect=[None,0]
    child.returncode=0
    def globfiles(path):
        if path.endswith('hwmon*'):return [path[:-1]+'0']
        return [path.replace('*',str(i)) for i in [2,3]]
    def sensor(path,*args,**kwargs):
        if not str(path).startswith('/sys/'):return original(path,*args,**kwargs)
        num=2 if 'temp2_' in path else 3
        if path.endswith('label'):return io.StringIO('junction' if num==2 else 'mem')
        value=(j if num==2 else m) if popen.called and '48:' in path else 55
        return io.StringIO(str(value*1000))
    original=builtins.open
    with patch.object(glob,'glob',globfiles), patch.object(builtins,'open',sensor), patch.object(subprocess,'Popen',return_value=child) as popen, patch.object(signal,'signal'), patch.dict(os.environ,env or {},clear=True), contextlib.redirect_stderr(io.StringIO()):
        try: runpy.run_path(sys.argv[1],run_name='__main__')
        except SystemExit as result:code=result.code
        else: raise AssertionError("guard returned without exit")
        if expected=='refuse':
            assert not popen.called and str(code).startswith('REFUSE'),code
        else:
            assert code==expected,(code,expected)
            if code==75: child.send_signal.assert_called_once_with(signal.SIGINT)
            else: child.send_signal.assert_not_called()
run(89,71,0)
run(90,71,75)
run(89,72,75)
run(78,55,75,{'GUARD_JUNCTION':'78'})
run(89,71,'refuse',{'GUARD_JUNCTION':'91'})
run(89,71,'refuse',{'GUARD_MEM':'73'})
print('PASS watchdog 90/72, lower override and ceiling refusal',sys.argv[1])
