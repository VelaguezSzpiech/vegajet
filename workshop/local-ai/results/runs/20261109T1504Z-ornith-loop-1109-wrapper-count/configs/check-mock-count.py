import json,pathlib,urllib.request
root=pathlib.Path('$HOME/local-ai/run/ornith-assets')
body={'model':'ornith','messages':[{'role':'user','content':(root/'prompts/depth-65536.txt').read_text()}],'thinking':{'type':'disabled'},'max_tokens':1024}
req=urllib.request.Request('http://127.0.0.1:18102/v1/messages/count_tokens',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=90) as r: result=json.load(r)
(root/'mock-count-result.json').write_text(json.dumps(result,indent=2))
assert result['input_tokens']==65536,result
print('PASS: CPU-only mock wrapper independently counted',result['input_tokens'],'tokens; no model inference')
