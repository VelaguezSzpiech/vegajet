gpuq status | python3 -c "
import json,sys
d=json.load(sys.stdin);print(d['mode'])
for j in d['jobs']: print(j['state'],j.get('cards'),j.get('purpose'))"
