import json,subprocess
from pathlib import Path
root=Path('$HOME/local-ai');ids=json.loads((root/'run/ornith-smoke/prompt-ids.json').read_text())
cmd=['sudo','-n','docker','run','--rm','--name','ornith-correctness-pack','--memory','44g','--device=/dev/kfd','--device=/dev/dri','--group-add','992','--group-add','44','-e','HSA_OVERRIDE_GFX_VERSION=9.0.6','-e','STRATA_Q36_VERIFY=1','-e','STRATA_Q36_PACK=1','-e','STRATA_Q36_PACK_FILE=/pack/ornith-iq3xxs-b.q36pack','-v','$HOME/LocalAI-models/ornith-q36pack:/pack:rw','-v',str(root/'engines/strata-ornith-iq-candidate/build-gfx906/strata')+':/engine/strata:ro','-v','$MNT/d/LocalAI/models:/models:ro','--entrypoint','/engine/strata','sha256:1aec659664d0386b8442f3050e4ef4618ba2a942c87d27afeb94d961f9b55185','--model','$AI_MODELS/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf','--max-context','73728','--cpu-threads','12','--expert-slots','0','--mtp','0','--tokens',','.join(map(str,ids)),'--n','256']
(root/'run/ornith-smoke/command-pack.json').write_text(json.dumps(cmd,indent=2))
r=subprocess.run(cmd)
raise SystemExit(r.returncode)
