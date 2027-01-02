"""One preinstall live regression against an owned golden lease, no restarts."""
from pathlib import Path
import ast,os,sys,json,time,subprocess
w=Path(__file__).absolute().parent
b=w.parent
m=b.parent
driver=b/'wave-3/driver/legacy_regression_driver.py'
stage=w/sys.argv[1]
assert stage.parent==w and stage.is_dir()
proof=w/'legacy'
args=['python3','-IB',str(driver),'--work-dir',str(proof),'--unchanged',str(m/'release/src/tools/m5n/nano_delegate.py'),
      '--staged',str(stage/'client/nano-delegate'),'--profile','q8','--sizes','8,9,10','--timeout','300']
if sys.argv[2:]==['--plan']:
 args+=['--run-id','offline'+stage.name,'--emit-batches-only']
else:
 assert sys.argv[2:]==['--live'] and not os.getenv('VJ_ALLOW_GPU')=='0'
 text=(w/'logs/golden-q8.log').read_text()
 job=ast.literal_eval(next(l.split(' ',1)[1]for l in text.splitlines() if l.startswith('GRANT ')))
 status=json.loads(subprocess.check_output(['gpuq','status']))
 assert status['mode']=='managed'and len(status['jobs'])==1 and job['id'] in json.dumps(status)
 assert job['cards']==[0,1,2] and job['power_cap']==175 and job['mclk_mhz']==1140
 os.environ['NANO_LEASE_END_MS']=str(int((time.monotonic()+1800-max(0,time.time()-job['created'])-2)*1000))
 args+=['--run-id','guarded'+stage.name,'--require-lease-env','--min-lease-sec','360']
subprocess.run(args,check=True)
