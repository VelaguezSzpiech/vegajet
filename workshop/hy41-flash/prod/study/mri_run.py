"""mri_run.py PORT [sim]   the texts of a trace: two short ones, raw and with drafts. The long ones come from cert.py"""
import json, struct, sys, time, urllib.request
U = f'http://127.0.0.1:{sys.argv[1]}'; G = '/srv/dev/projects/hy41-flash/ref/work/golden/'
for f, m in (('code', 240), ('en', 240)):
    b = open(G + f + '.i32', 'rb').read(); t = list(struct.unpack(f'<{len(b)//4}I', b))
    for d in (False, True):
        r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/completions', json.dumps({'prompt': t, 'max_tokens': m, 'drafts': d}).encode(), {'Content-Type': 'application/json'}), timeout=600)); print(f, 'drafts' if d else 'raw', r['timings'], flush=True)
        if len(sys.argv) < 3: time.sleep(8)
