import gzip,re,sys
from pathlib import Path
from tokenizers import Tokenizer
from ram_t1_compare import export
t=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json')
eng=Path('$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214')
P=Path('/usr/lib/python3.12') if Path('/usr/lib/python3.12').exists() else sorted(Path('/usr/lib').glob('python3.*'))[-1]
S=Path('/srv/dev/projects/ds41-iq1m/main/src'); H=Path('$HOME/src/strata-0.2.12')
def pick(files,want,per):
    ids=[]
    for f in files:
        f=Path(f)
        if not f.exists(): print('missing',f); continue
        raw=gzip.open(f).read() if f.suffix=='.gz' else f.read_bytes()
        s=raw.decode('utf-8','replace'); s=re.sub(r'(?m)^\.\S*.*\n','',s) if '/man/' in str(f) else s
        k=len(s)//3; x=t.encode(s[k:k+per*8],add_special_tokens=False).ids[:per]
        ids+=x; print(f.name,len(x),end='; ')
        if len(ids)>=want: break
    return ids[:want]
C=lambda *a:[Path(x) for x in a]
sets={
 'fit-code':(C(P/'heapq.py',S/'core/ds41_iq1m_runtime.cpp',P/'json/decoder.py',S/'tests/test_iq_prefix.cpp',P/'asyncio/tasks.py',P/'statistics.py',S/'CMakeLists.txt',P/'argparse.py',S/'ops/kernels/vj_ds41_csa_common.hpp',P/'sqlite3/dump.py'),2000,250),
 'fit-prose':(C(H/'README.md',H/'README.de.md','/usr/share/man/man1/tar.1.gz','/usr/share/man/de/man1/apropos.1.gz','/usr/share/common-licenses/GPL-3','/usr/share/man/man7/regex.7.gz',P/'decimal.py','/usr/share/man/de/man1/man.1.gz','/usr/share/gnupg/help.de.txt','/usr/share/perl/5.38/pod/perlfunc.pod','/usr/share/man/man1/bash.1.gz','/usr/share/man/man1/git.1.gz','/usr/share/man/man1/find.1.gz'),2000,250),
 'test-code':(C(P/'textwrap.py',S/'core/ds41_iq1m_kfd_backend.cpp',P/'csv.py',S/'tools/iq_kv_probe.cpp',P/'threading.py',P/'fractions.py'),1200,240),
 'test-prose':(C(*sorted(H.glob('docs/*.md'))[:3],'/usr/share/common-licenses/Artistic','/usr/share/gnupg/help.txt','/usr/share/man/de/man1/whatis.1.gz','/usr/share/man/de/man8/mandb.8.gz','/usr/share/man/man1/less.1.gz','/usr/share/man/man1/ls.1.gz','/usr/share/man/man1/openssl.1.gz'),1200,240)}
n=sys.argv[1]; ids=pick(*sets[n]); print('\nDERIVED',n,len(ids),'tokens')
export(Path('in26')/(n+'.in'),eng,ids)
