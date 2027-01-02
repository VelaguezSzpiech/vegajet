# Offline stand-in only; run under replay_pair.sh's environment and model arguments.
import os,sys,subprocess,pathlib
exe=pathlib.Path('/srv/dev-bulk/builds/hy41/s1227b/spc/pair/replay')
assert sys.argv[1]==str(exe) and b'/dev/kfd' not in exe.read_bytes() and 'MODINDEX' in os.environ
ci,co=os.pipe();ei,eo=os.pipe()
p=subprocess.Popen(sys.argv[1:]+['--serve',f'{ci}:{eo}'],pass_fds=(ci,eo));os.close(ci);os.close(eo)
with os.fdopen(co,'w') as send,os.fdopen(ei) as recv:
 assert recv.readline().startswith('READY ')
 for i,n in enumerate([1985,2657,7809,7937]):
  send.write(f'GEN p{i} 1 0 42 {n}'+(' 5'*n)+'\n');send.flush()
  rows=[]
  for line in recv:
   print('PIPE',line.strip(),flush=True)
   if line.startswith('READ '):rows.append(int(line.split()[2]))
   if line.startswith('END '):break
  if i==1:assert rows[0]==2048 and rows[-1]==2657,rows
  if i==2:assert rows[-1]==7809,rows
assert p.wait(timeout=20)==0
print('PASS serve')
