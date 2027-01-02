import re,glob
for f in sorted(glob.glob('sparse/*'),key=lambda x:int(x.split('/')[1])):
    t=open(f).read(); sh=re.search(r'(\d+) experts, (\d+) rows, experts left per token (.*)',t); us=re.findall(r'add=(\d) (x0|rows)@\S+ us=([\d.]+)',t)
    print(f.split('/')[1],sh and sh.groups(),us,'PASS' if 'ALL PASS' in t else 'NOT DONE/FAIL','FAIL' if 'FAIL ' in t else '')
