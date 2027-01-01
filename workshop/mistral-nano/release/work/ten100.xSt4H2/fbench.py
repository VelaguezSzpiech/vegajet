from pathlib import Path
src=Path('sbench.cpp').read_text()
src=src.replace('if(xd||a.seg[0].cols!=3072)continue;', 'if(!xd&&a.seg[0].cols!=3072)continue;')
src=src.replace('if(a.seg[0].rows>87000&&splits>4)continue;','''if(a.seg[0].rows>87000&&splits>4)continue;
      if(xd!=(variant>=16))continue;''')
src=src.replace('      std::string basefile=', '''      if(xd)v=g.cols==1536?(m<=10?35:m<=16?34:38):
                g.cols==4096?(m>=12&&m<=16?42:m>24||m<=8?35:34):
                m<=4?30:m<=10?35:m<=16?38:m<=23?39:42;
      std::string basefile=''').replace('id?rows:2+v/4','id?rows:2+v%24/4')
src=src.replace('if(S>1)q.dispatch','if(S>1 && !(id&&mode==2))q.dispatch')
Path('fbench.cpp').write_text(src)
