cd /srv/dev/projects/qwen4-race/claude/src; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for b in build3 build4; do rm -f ../work/tie_$b.bin; Q4_EMU_THREADS=8 nice ../$b/vj_q4_engine_emu --main $W --prompts ../work/one.ids --chats 1 --layers 1 -n 8 --dump ../work/tie_$b.bin > ../work/tie_$b.log 2>&1; done
python3 - <<'P'
import numpy as np
t=np.dtype([("slot","<u4"),("pos","<u4"),("logits","<f4",248320),("h","<f4",8192)])
a,b=(np.fromfile(f"../work/tie_{x}.bin",t) for x in("build3","build4"))
for i in range(min(len(a),len(b))):
    x,y=a[i]["logits"],b[i]["logits"]; o=np.argsort(-x)[:2]; h=a[i]["h"]; g=b[i]["h"]
    print(a[i]["pos"],b[i]["pos"],"best",o,y.argmax(),"gap old %.5f new %.5f"%(x[o[0]]-x[o[1]],y[o[0]]-y[o[1]]),"largest score change %.5f"%np.abs(x-y).max(),"residual rel %.1e"%(np.linalg.norm(h-g)/np.linalg.norm(h)))
P
