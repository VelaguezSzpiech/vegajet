exec(open('ib.py').read())
s=s.replace(' auto tmp=', ' auto tmp=')
s=s.replace('a.xq=qx;a.xd=dx;', 'a.xq=(int8_t*)xnorm;a.xd=nullptr;')
s=s.replace('v:{30,31,34,35,38,39,42}', 'v:{5,11,14,17,21,23,29,34}').replace('long20_b','long20_a')
s=s.replace('2+(v-24)/4,S=1u<<(v&3)','4+v/12,S=v%12>=6?8:4')
s=s.replace('for(int fused:{0,1}){','''for(int fused:{0,1,2,3,4,5}){
      if(m!=20&&m!=30&&fused!=1)continue;
      auto norm=q.load("inl2/v00"+std::to_string(fused)+".hsaco","norm3072",mods);''')
s=s[:s.index('        if(fused)q.dispatch(lq,')]+'''        q.dispatch(norm,la,true,m);
'''+s[s.index('        q.dispatch(tile,z,true'):]
Path('ilin.cpp').write_text(s)
