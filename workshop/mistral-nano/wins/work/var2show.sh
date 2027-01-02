cd /srv/dev-bulk/builds/m5n/wins/work
for k in v26 v28 k28_b2; do echo "$k"; python3 - $k <<'P'
import json,sys
print(' '.join(f"{d['id']}:{d['decode_ms']/(len(d['ids'])-1) if len(d['ids'])>9 else d['prefill_ms']:.3f}" for l in open(f'var2_{sys.argv[1]}.log') if l.startswith('VJ_M5N') for d in [json.loads(l.split(' ',1)[1])]))
P
done
python3 cmpn.py d_v26_1 d_v28_1 40; python3 cmpn.py d_v28_1 d_v28_4 40; python3 cmpn.py ../../mtp-prefill/work/ref40 d_v28_1 40; python3 cmpn.py ../../mtp-prefill/work/ref40 d_v26_1 40; grep draft-test sixmtp.log | sort | uniq -c
for k in v26 v28; do for p in p1 p4; do echo "-- $k"; python3 stages.py var2_$k.log $p | head -14; done; done
