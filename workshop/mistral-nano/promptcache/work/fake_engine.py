#!/usr/bin/env python3
import json,sys
print('VJ_M5N_READY {"lanes":4,"positions":8192}',flush=True)
for l in sys.stdin:
    q=json.loads(l)
    if q['max_new']==7: sys.exit(1)
    print('VJ_M5N_RESULT '+json.dumps(dict(id=q['id'],prompt_tokens=len(q['ids']),prefill_ms=1.0,decode_ms=2.0,ids=[5000,5001,2],drafted=0,accepted=0,cached_tokens=32)),flush=True)
