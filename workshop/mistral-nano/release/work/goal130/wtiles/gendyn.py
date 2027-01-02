from pathlib import Path
src=Path('../k/wp.hip').read_text()
assert 'const unsigned qs = K + K / 8;' in src and '*(const float*)(xq+r*qs+K+u*4)' in src
src=src.replace('const unsigned qs = K + K / 8;', 'const unsigned qs = K;').replace('*(const float*)(xq+r*qs+K+u*4)','g.xd[(from+r)*nb+u]').replace('u < start + chunks; u++','u < min(start+chunks,nb); u++')
assert 'min(start+chunks,nb)' in src and 'K = GENERIC ? g.cols' in src
Path('dyn.hip').write_text(src)
