"""cool_copy.py PORT [N]: the copy-edit text with drafts and raw, each after 60 s of rest, against the reference run"""
import json, struct, sys, time, urllib.request
U=f'http://127.0.0.1:{sys.argv[1]}'; R='/srv/dev/projects/hy41-flash/'; b=open(R+'ffn/work/copy/copyedit.i32','rb').read(); t=list(struct.unpack(f'<{len(b)//4}I',b))
post=lambda d: json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/completions',json.dumps({'prompt':t,'max_tokens':240,'drafts':d,'return_token_ids':True}).encode(),{'Content-Type':'application/json'}),timeout=600))
post(False)
for k in range(int(sys.argv[2]) if len(sys.argv)>2 else 3):
    for d in (True,False): time.sleep(60); r=post(d); x=r['timings']; print('drafts' if d else 'raw   ',x['tokens_per_second'],'tok/s',x['rounds'],'rounds',x['decode_ms'],'ms',flush=True)
