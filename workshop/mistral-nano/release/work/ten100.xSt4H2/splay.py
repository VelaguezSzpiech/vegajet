exec(open('sp2.py').read())
s=s.replace('constexpr unsigned K=3072, R=ROWS;', 'constexpr unsigned R=ROWS;\n    const unsigned K=GENERIC?g.cols:3072u,nb=K/32;')
s=s.replace('    constexpr unsigned chunks=96/SPLIT_K;','    const unsigned chunks=(nb+SPLIT_K-1)/SPLIT_K;')
s=s.replace('    const unsigned from=min(m0,m-R);','    const unsigned from=m>=R?min(m0,m-R):0;')
s=s.replace('    const unsigned qs=3456;','    const unsigned qs=g.xd?K:K+K/8;')
s=s.replace('    const auto* xq=g.xq+from*qs;', '''    const auto* xq=g.xq+from*qs;
    const auto* xd=g.xd?g.xd+from*nb:(const float*)(xq+K);
    const unsigned ds=g.xd?nb:qs/4;
''')
s=s.replace('const auto* x=(const uint4*)(xq+r*qs+u*32);','const auto* x=(const uint4*)(xq+r*qs+u*32);').replace('xs[r]=*(const float*)(xq+r*qs+3072+u*4);','xs[r]=*(xd+r*ds+u);')
s=s.replace('for(unsigned u=start;u<start+chunks;u++)','for(unsigned u=start;u<min(start+chunks,nb);u++)')
s=s.replace('if(from+r>=m0&&n0+l<g.rows){','if(from+r>=m0&&from+r<m&&n0+l<g.rows){')
s=s.replace('g.y_xd[(split*m+from+r)*g.rows+n0+l+j*64]=TWODOT?aux[j][r]+acc[j][r]:acc[j][r];','''if constexpr(SPLIT_K==1) g.y[(from+r)*g.y_stride+n0+l+j*64]=acc[j][r];
            else g.y_xd[(split*m+from+r)*g.rows+n0+l+j*64]=acc[j][r];''')
s=s.replace('auto* x=(const uint4*)(xq+r*qs+u*32);','auto* x=(const uint4*)(xq+((from+r<m)?r:0)*qs+u*32);').replace('xs[r]=*(xd+r*ds+u);','xs[r]=*(xd+((from+r<m)?r:0)*ds+u);')
Path('splay.hip').write_text(s)
grid=dict(GENERIC=[0,1],ROWS=[4,5,6],SPLIT_K=[1,2,4,8],PIPE=[0],TWODOT=[0],RB=[8],LOW=[1],COLS=[1])
Path('tsplay').write_text(re.sub(r"--grid '[^']+'", "--grid '"+json.dumps(grid,separators=(',',':'))+"'",Path('tspart').read_text().replace('spart.hip','splay.hip').replace('--jobs 2','--jobs 4')))
