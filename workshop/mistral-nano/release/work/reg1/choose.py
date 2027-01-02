import os,json,shutil
for folder in ('tune2','widths'):
 for r in json.load(open(folder+'/autotune_results.json'))['compiled']:
  m=r['macros']['WIDTH']
  if not r['ok'] or r['macros']['ILP']!=(2 if m in (8,10,16) else 1):continue
  name=f'long20_reg{m}.co'
  if not os.path.exists(name) and r['vgpr']<=44 or m>=28 and not os.path.exists(name):
    print(m,r['id'],r['vgpr'])
    shutil.copyfile(r['hsaco'],name)
for m in range(8,31):assert os.path.exists(f'long20_reg{m}.co'),m
