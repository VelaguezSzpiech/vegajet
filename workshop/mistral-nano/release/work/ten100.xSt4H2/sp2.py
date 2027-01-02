exec(open('spsrc.py').read())
s=s.replace('if(from+r>=m0){','if(from+r>=m0&&n0+l<g.rows){')
s=s.replace('if(idx>=stride)return;', 'if(idx>=g.rows)return;\n    unsigned y=blockIdx.y; unsigned col=y*g.rows;').replace('idx*4,j*stride*4','idx*4,(col+j*stride)*4').replace('g.y[idx]=v[0];','g.y[y*g.y_stride+idx]=v[0];')
Path('spart.hip').write_text(s)
