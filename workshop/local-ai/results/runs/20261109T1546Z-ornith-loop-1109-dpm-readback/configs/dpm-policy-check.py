import subprocess,json,time
from pathlib import Path
p=Path('/sys/bus/pci/devices/<pci-0b>/power_dpm_force_performance_level')
old=p.read_text().strip()
assert old=='auto',old
try:
 r=subprocess.run(['sudo','-n','tee',str(p)],input='high\n',text=True,capture_output=True,check=True)
 assert p.read_text().strip()=='high'
 out={'before':old,'during':p.read_text().strip(),'samples':[]}
 hw=next(Path('/sys/bus/pci/devices/<pci-0b>/hwmon').glob('hwmon*'))
 for _ in range(5):
  d={k:(hw/k).read_text().strip() for k in ['power1_cap','freq1_input','freq2_input','temp1_input','temp2_input','temp3_input']}
  assert d['power1_cap']=='100000000',d
  out['samples'].append(d);time.sleep(1)
 print(json.dumps(out,indent=2))
finally:
 subprocess.run(['sudo','-n','tee',str(p)],input=old+'\n',text=True,capture_output=True,check=True)
 assert p.read_text().strip()==old
