"""16 new texts for the verdict on 1fe: 8 German, 8 technical (4 documentation, 4 code). Public texts only: Project Gutenberg and files of installed packages. 1,200 prompt words + 160 that follow. None was used in qual1 to qual4."""
import sys
sys.argv=['x','none'];src=open('/srv/dev/projects/ds41-iq1m/clprefill/work/mkin.py').read();exec(src[:src.index("hay=")])
OUT=Path('ced/in16');OUT.mkdir(exist_ok=True);N=1360;M='/usr/share/man/'
S={'g-verwandlung':'ced/pg/22367.txt','g-briest':'ced/pg/5323.txt','g-werther':'ced/pg/2407.txt','g-dpkgsource':M+'de/man1/dpkg-source.1.gz','g-man':M+'de/man1/man.1.gz','g-ps':M+'de/man1/ps.1.gz','g-aptconf':M+'de/man5/apt.conf.5.gz','g-vim':M+'de/man1/vim.1.gz',
 't-systemd':M+'man5/systemd.exec.5.gz','t-rsync':M+'man1/rsync.1.gz','t-rebase':M+'man1/git-rebase.1.gz','t-nodefs':'/usr/share/doc/nodejs/api/fs.md','c-argparse':'/usr/lib/python3.12/argparse.py','c-tarfile':'/usr/lib/python3.12/tarfile.py','c-zlibh':'/usr/include/zlib.h','c-stltree':'/usr/include/c++/13/bits/stl_tree.h'}
for n,f in S.items():
    s=text(f).replace('\r\n','\n');ids=enc(s);k=len(ids)//4;ids=ids[k:k+N]
    if len(ids)<N: print('SHORT',n,len(ids));continue
    export(n,ids)
