"""Local-shell route from the owner guide. No model call to a parent provider."""
import subprocess,os,json,pathlib,shutil,re,sys
profile=sys.argv[1]
assert profile in ("fast","fast-turbo")
root=pathlib.Path(__file__).resolve().parent
h=pathlib.Path('$HOME')
guide=(root.parents[1]/'SWARM.md').read_text()
q=next(line for line in guide.splitlines() if line.startswith('{"tasks":[{"lane":1,"prompt":"What is 17 plus 2?'))
assert len(json.loads(q)['tasks'])==2
for cli,home in [('agy',h/'.agui/agui1/home'),('agy1',h/'.agui/agui2/home'),('codex',h),('claude',h),('dsh',h),('prime-agent',h),('pi',h),('Gemini-shell',h)]:
    env={**os.environ,'HOME':str(home),'PATH':'$HOME/.local/bin:'+os.environ['PATH'],'VJ_ALLOW_GPU':'0'}
    if home!=h:
        env.update(XDG_CONFIG_HOME=str(home/'.config'),XDG_DATA_HOME=str(home/'.local/share'),XDG_CACHE_HOME=str(home/'.cache'),XDG_STATE_HOME=str(home/'.local/state'))
        assert (home/'.gemini/config/skills/nano-swarm/SKILL.md').samefile(h/'.agents/skills/nano-swarm/SKILL.md')
    binary=shutil.which(cli,path=env['PATH'])
    if cli!='Gemini-shell': assert binary
    cmd=f'set -eu; nano-delegate --status; nano-delegate --profile {profile} --batch'
    p=subprocess.run(['/bin/bash','--noprofile','--norc','-c',cmd],cwd=root/'tmp',env=env,input=q+'\n',text=True,capture_output=True,timeout=90,check=True)
    head,rest=p.stdout.split('\n',1)
    model=json.loads(head)
    result=json.loads(rest)
    assert model['profile']==result['profile']==profile
    assert [r['text'].strip()for r in result['replies']]==['19','20']
    assert all(r['finish_reason']=='stop' for r in result['replies'])
    print('PASS local shell',cli,home,binary or 'shell only','2/2 answers',flush=True)
