"""Generate proposed docs from the owner's current files. No live writes."""
import hashlib,json,re
from pathlib import Path
w=Path(__file__).resolve().parent;b=w.parent
m=b.parent
i=b/'integration'
p=Path('/srv/dev/projects/m5n-fast/tools/m5n')
h=Path('$HOME')
s=h/'.agents/skills'
stage=i/'docs'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
changes=[]
def replace(text,a,b):
    if text.count(a)!=1: raise RuntimeError(a)
    return text.replace(a,b)
def emit(path,text):
    if path.is_symlink() and (path!=m/'SWARM.md' or path.resolve()!=(m/'release/src/tools/m5n/SWARM.md').resolve()):raise RuntimeError('review doc link '+str(path))
    name=path.parent.name+'-'+path.name
    (stage/name).write_text(text)
    changes.append(dict(target=str(path),source=str(stage/name),before=sha(path)))
note=(stage/'bug-note.md').read_text().strip()
rule='Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo only on request.'
run='Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. For Fast use `nano-delegate --profile fast`, `pi-nano --profile fast` or `pi-swarm --profile fast`. For Fast Turbo use `--profile fast-turbo`. For the ten-slot server keep the original commands, adding `--turbo` for Turbo.'
link='[Nano operating guide](/srv/dev-bulk/builds/m5n/SWARM.md)'
sub='\n\n## Local Nano workers\n\n'+rule+' '+run+' See the '+link+'.\n\n'+note+'\n'
for n in ('nano-swarm','agent-cli','vegajet','nano-loop','agent-audit-loop'):
    path=s/n/'SKILL.md'
    t=path.read_text().rstrip()
    assert '<!-- nano-bug-hunt:begin -->' not in t
    if n=='nano-swarm':
        t=t[:t.index('1. Check')] + rule+' '+run+'''

1. In a local shell, including either Antigravity profile, use `export PATH="$HOME/.local/bin:$PATH"` if necessary. Preserve the profile’s HOME. Check `gpuq status` and follow [/etc/workstation/GPUQ.md](/etc/workstation/GPUQ.md).
2. If offline and authorized, run the matching launcher in a persistent terminal. `nano-fast`, `nano-fast-turbo`, `nano-swarm` and `nano-swarm-turbo` handle their own GPUQ reservations at 175 W. The 30-minute lease includes loading, prefilling and generation. Wait for readiness with `nano-delegate --status --wait 300`. Stop your own server with Ctrl+C and confirm release with `gpuq explain --cards 0,1,2`.
3. Send text on stdin or a task batch. Examples for the default Fast server follow.

''' +t[t.index('```bash'):]
        t=t.replace('\nnano-delegate --','\nnano-delegate --profile fast --')
        t=replace(t,'The batch takes 1–10 unique integer lanes 1–10.','Use distinct integer lanes 1–4 on Fast, or 1–10 on Swarm. For five or more workers start the ten-slot launcher and drop the Fast profile option.')
        t=t.replace('pi-nano --long --no-session','pi-nano --profile fast --no-session').replace('started via `pi-swarm`','started via `pi-swarm --profile fast`')
        t=replace(t,'Leave room inside 250,880 tokens','The Fast limits are 1,048,576 positions each at one or two active chats, 524,288 at three and 262,144 at four. Swarm allows 250,880 per slot. Leave room inside the applicable limit')
        t+='\n\n'+note
    elif n=='agent-cli':
        t=re.sub('For one local Mistral 5 Nano helper or the ten-worker swarm,.*',rule+' Read [nano-swarm](../nano-swarm/SKILL.md) and the '+link+'. '+run,t,count=1)
        t+='\n\n'+note
    elif n=='vegajet':
        t=replace(t,'`nano-swarm` for 1–10 helpers on port 8137, optional `nano-swarm-turbo`','`nano-fast` for 1–4 fast or very long chats, `nano-swarm` for 5–10 parallel chats. Both have opt-in Turbo on port 8137')
        t+='\n\n'+run+'\n\n'+note
    else:
        t+=sub
        if n=='nano-loop': t+='\nThe `nano-loop` command itself uses its dedicated ten-slot Turbo backend. Use the Fast commands above for smaller direct batches.\n'
    emit(path,t.rstrip()+'\n')
emit(s/'nano-swarm/BUG-HUNT.md',(p/'NANO_BUG_HUNT.md').read_text())
path=h/'.agents/AGENTS.md'
t=path.read_text()
a=t.index('<!-- workstation-nano:begin -->')
z=t.index('<!-- workstation-nano:end -->')
t=t[:a]+'''<!-- workstation-nano:begin -->
## Local Nano subagents
When asked to use Mistral 5 Nano, read `$HOME/.agents/skills/nano-swarm/SKILL.md`. '''+rule+' '+run+'''
From Antigravity (both agy profiles), Gemini, Codex, Claude Code, Pi or another local shell, send one prompt or use `--batch` with a task list. Pi’s `pi-swarm` supplies the `nano_swarm` tool. Workers see only supplied text. The parent reads files, checks replies, edits and tests. See the '''+link+'.\n\n'+note+'\n'+t[z:]
emit(path,t)
path=h/'AI-MODELS.md'
t=path.read_text().rstrip()
t=replace(t,'Run `nano-swarm` for one to ten helpers or `nano-swarm-turbo` for INT8 exchange.',rule)
x=t.splitlines()
idx=next(j for j,r in enumerate(x) if r.startswith('| `mistral/nemochonk-nano-95b-q8-mxfp4`'))
x.insert(idx+1,'| `mistral/nemochonk-nano-95b-heretic-q8-mxfp4` | 51.39 | Separate [Heretic Q8_0 GGUF](https://huggingface.co/fzcfweasdferttgg/NemoChonk-Nano-95B-A7B-Heretic-GGUF/tree/9259a9ac304dab791aa09bf467b35ab1a8ffd574). SHA-256 `1971383a77280c16f420eda514e1a31118e99f8d5e55c1afb0784ab74cd00518` verified. Structural checks only. The live profiles still use the original Nano. |')
emit(path,'\n'.join(x)+sub)
path=m/'SWARM.md'
t=path.read_text()
assert t==(m/'release/src/tools/m5n/SWARM.md').read_text()
t=replace(t,'**One server, one to ten local text workers.**','**'+rule+'**')
t=replace(t,'The terminal command `nano-swarm` starts the server.','The skill applies to Fast and the ten-slot Swarm. The launcher selects the server.')
t=replace(t,'Use nano-delegate with three parallel workers','Use nano-delegate --profile fast --batch with three parallel workers')
t=replace(t,'open run `nano-swarm`.','open run `nano-fast` for the example below, or the appropriate launcher in the table.')
t=replace(t,'Wait for `10 chat(s) at once, 250880 tokens each`.','Wait for the expected profile and slot count.')
t=replace(t,"nano-delegate 'Give one example", "nano-delegate --profile fast 'Give one example")
t=replace(t,'| Default Q8, FP16 exchange |',"""| Fast Q8 for 1–4 | `nano-fast` | `nano-delegate --profile fast '…'` | `nano-delegate --profile fast --batch` |
| Fast Turbo for 1–4 | `nano-fast-turbo` | `nano-delegate --profile fast-turbo '…'` | `nano-delegate --profile fast-turbo --batch` |
| Swarm Q8 for 5–10 |""")
t=t.replace('Optional Turbo, row-scaled INT8 exchange','Swarm Turbo for 5–10').replace('Pi as parent, either profile','Pi on Swarm').replace('Use either launcher above','Use either Swarm launcher').replace('Both servers use','All profiles use')
t=t.replace('The five installed commands live in that directory.','The Fast launchers are under `$HOME/.local/bin`.')
t=replace(t,'## One helper, with or without memory','''## Fast chats and long documents

Fast has four private slots. `GET /v1/models` advertises the limits in `context_limits`. They include the full template, earlier messages, reasoning and output.

| Active chats | Positions per chat |
| --- | ---: |
| 1 or 2 | 1,048,576 |
| 3 | 524,288 |
| 4 | 262,144 |

An existing chat keeps its reservation, even when a new one arrives. Each chat above 524,288 occupies two adjacent slots. Wait for space on HTTP 503. A cold read of nearly a million tokens can take most of the 30-minute lease. Check the launch terminal for the estimate. The server refuses requests that cannot fit. Use a fresh lease, fewer tokens or an exact cached prefix. Each Fast profile has separate session storage under `/srv/ai/work/nano-fast/sessions-<profile>`.

Use the same commands in an `agy` or `agy1` shell, Codex, Claude Code, `dsh` or `prime-agent`. Gemini has no installed CLI here. Use the local shell route. Keep the parent in its current profile.

```bash
export PATH="$HOME/.local/bin:$PATH"
nano-delegate --status
nano-delegate --profile fast --batch <<'JSON'
{"tasks":[{"lane":1,"prompt":"What is 17 plus 2? Give digits only."},{"lane":2,"prompt":"What is 18 plus 2? Give digits only."}]}
JSON
printf '%s\\n' 'What is 17 plus 2? Give digits only.' | pi-nano --profile fast --no-session
pi-swarm --profile fast
```

In Pi call `nano_swarm` with the same JSON task list. To use Fast Turbo, start `nano-fast-turbo` and replace `--profile fast` with `--profile fast-turbo`. Fast keeps the original 16,384-token response allowance and the optional 65,536 ceiling in the client. A visible reply after capped thinking uses the existing recovery path. Old named histories remain separate by profile. HTTP callers should pass the matching `nano_profile` in the body.

'''+note+'''

## Swarm examples for the original ten-slot server

The remaining examples keep their original commands and session layout. For Fast, add `--profile fast` to each client command before other options and use at most four distinct lanes. The Fast limits above replace the Swarm slot limit.

### One helper, with or without memory''')
t=t.replace('## Context, speed and recovery','## Swarm context, speed and recovery')
emit(path,t)
(i/'tools/m5n/SWARM.md').write_text(t)
(stage/'plan.json').write_text(json.dumps(changes,indent=2))
print('Staged',len(changes),'documents')
