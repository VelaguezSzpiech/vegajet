from pathlib import Path
src=Path('harness.inc').read_text()
src=src.replace('down[k][0]=q.load(base+"down"+t+".co"', 'down[k][0]=q.load("rowdown"+t+".co"').replace('down[k][1]=q.load("rowdown"+t+".co"', 'down[k][1]=q.load("pairrows.co"')
src=src.replace('        a.m=m;', '        if(m<=17)continue;\n        a.m=m;')
Path('pairbench.inc').write_text(src)
Path('pairbuild').write_text(Path('build').read_text().replace('probe','pairbench').replace('harness.inc','pairbench.inc'))
Path('pairwatch.py').write_text(Path('watch.py').read_text().replace('./probe','./pairbench'))
Path('pairjob.sh').write_text(Path('run.sh').read_text().replace('watch.py','pairwatch.py'))
