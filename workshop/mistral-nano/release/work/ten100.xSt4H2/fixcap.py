from pathlib import Path
src=Path('cbench.cpp').read_text()
assert 'q.alloc(8*30*N*4)' in src
src=src.replace('int main(','''static constexpr size_t partial_bytes(unsigned n){return size_t(16)*30*n*sizeof(float);}
static_assert(partial_bytes(87392)==167792640);
int main(''')
src=src.replace('q.alloc(8*30*N*4)','q.alloc(partial_bytes(N))')
src=src.replace('      if(a.seg[0].rows>87000', '''      if (variant<200 || variant>219 || mode!=1 || rows!=5+(variant-200)/10 ||
          splits!=(1u<<((variant%10)/2)) || rows>m || m>30 ||
          name!="ax3/v"+std::string(variant<210?"00":"0")+std::to_string(variant-200)+".hsaco")die("axis tile metadata");
      if(a.seg[0].rows>87000''')
src=src.replace('          unsigned n=seg.rows;', '''          unsigned n=seg.rows;
          if (!n || n%32 || n>87392 || seg.cols!=3072 || seg.xd || !S || S>16 ||
              S*m*size_t(n)*sizeof(float)>partial_bytes(n) || !R || R>m ||
              seg.y_stride<n || 96%S) die("split scratch or input bounds");''')
Path('cbench.cpp').write_text(src)
