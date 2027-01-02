# bytes read per token from the actual header; dense tensors once, experts 16/512
import subprocess,sys
o=subprocess.run(['python3','-I','/srv/dev/projects/hy41-flash/tools-hy/hdr.py',sys.argv[1]],capture_output=True,text=True).stdout
ex=de=0
for l in o.splitlines():
    if l.endswith('GiB') and ' x' in l:
        z=float(l.split()[-2]);n=l.split()[0]
        if '_exps' in n: ex+=z
        elif 'token_embd' in n: pass
        else: de+=z
G=2**30
r=(ex/32+de)*G
print('experts total %.2f GiB, per token %.3f; dense per token %.3f; read %.3f GB'%(ex,ex/32,de,r/1e9))
kv=(12*2048*576*2+30*512*576*2)          # attention window reads, FP16
idx=1048576/4*128*2*12                     # full index scan at 1M, FP16 keys
for bw in (2.522e12,3*862e9):
    a=(r+kv)/bw*1e3;b=(r+kv+idx)/bw*1e3
    print('bw %.3f TB/s: short %.2f ms = %.0f tok/s; at 1M %.2f ms = %.0f tok/s'%(bw/1e12,a,1e3/a,b,1e3/b))
print('KV 1M FP16 sparse layers %.2f GiB, index keys %.2f GiB, SWA %.3f GiB'%(12*1048576*576*2/G,idx/G,30*512*576*2/G))
act=11.3e9; f=3*60*64*1.725e9*2
print('prefill compute floor FP32 %.0f tok/s, FP16/packed %.0f, int8 dot4 %.0f (peak clocks)'%(f/(2*act),2*f/(2*act),4*f/(2*act)))
