import subprocess,os
# the quiet helper stops busy programs for a while; bash takes that for their end, subprocess does not
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MALLOC_ARENA_MAX='2',MALLOC_MMAP_THRESHOLD_='1000000',MALLOC_TRIM_THRESHOLD_='1000000')
for f in ('boost',):
    with open(f+'.log','w') as o:
        rc=subprocess.run(['./lim.sh','/srv/dev/opt/venvs/rocm-kl-lora/bin/python',f+'.py'],stdout=o,stderr=o).returncode; o.write(f'rc={rc}\n')
    if rc: break
print('end',f,rc)
