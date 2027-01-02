"""Eight held-out texts of 1,264 tokens (1,200 prompt + 64 forced) for the check of the encoder-decoder shortcut. Two written for this test, the rest public texts from this PC."""
import sys
sys.argv=['x','none'];src=open('/srv/dev/projects/ds41-iq1m/clprefill/work/mkin.py').read();exec(src[:src.index("hay=")])
OUT=Path('ced/in');OUT.mkdir(exist_ok=True);N=1264
P=Path('/usr/lib/python3.12')
S={'story-en':'ced/txt/story-en.txt','story-de':'ced/txt/story-de.txt','code-py':P/'mailbox.py','code-py2':P/'ipaddress.py','code-cpp':'/srv/dev/projects/ds41-iq1m/main/src/core/gguf_reader.cpp','man-de':'/usr/share/man/de/man1/xz.1.gz','licence-en':'/usr/share/common-licenses/GFDL-1.3','errors-en':'/usr/share/perl/5.38/pod/perldiag.pod'}
for n,f in S.items():
    ids=enc(text(f));k=0 if n.startswith('story') else len(ids)//4;ids=ids[k:k+N]
    if len(ids)<N: print('SHORT',n,len(ids));continue
    export(n,ids)
