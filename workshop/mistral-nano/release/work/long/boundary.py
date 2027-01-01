import sys,json,time
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER,encode
tok=Tekken(TOKENIZER)
for lane in range(8):
    msgs=[dict(role='system',content='Write clear prose.'),dict(role='user',content='Lane '+str(lane)),dict(role='assistant',content='Ready.'),dict(role='user',content='')]
    base=len(encode(tok,msgs,'low'))
    msgs[-1]['content']=' river'*(250000-base)
    t=time.perf_counter()
    ids=encode(tok,msgs,'low')
    assert len(ids)==250000 and len(json.dumps(dict(id=lane,ids=ids,max_new=880))) < 8<<20
    print(lane,len(ids),round(time.perf_counter()-t,3),flush=True)
