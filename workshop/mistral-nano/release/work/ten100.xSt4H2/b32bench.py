from pathlib import Path
src=Path('splaybench.cpp').read_text()
s=src.replace('p.data()+(u*N+n)*16','p.data()+((n>>5)*K*32+(u*32+(n&31))*16)').replace('r[u*N+n]=','r[(n>>5)*K+u*32+(n&31)]=')
s=s.replace('{1,4,8,10,12,16,18,20,24,30}', '{2,3,4,6,8,10,12,14,16,17,18,19,20,24,25,28,30}').replace('variant<24','variant<48').replace('(variant>=12)','(variant>=24)')
s=s.replace('if(m<16&&a.seg[0].rows<87000&&m!=10)continue;', '''if(getenv("BRIEF")&&!(m==2||m==6||m==8||m==10||m==16||m==20||m==30))continue;
      if(getenv("WIDE")&&(m%2==0&&(m!=14 &&m!=12)||m==3))continue;
      if(a.seg[0].rows>87000&&((variant&3)==3||m<4||m==28||m==17||m==25||m==19||m==14))continue;
      if(m>=10&&variant%24<4)continue;
      if(m>=14&&variant%24<8)continue;
      if(m>6&&m<=10&&(variant%24)/4>3)continue;
      if(m<=6&&(variant%24)/4>2)continue;
      if(m>10&&!(variant&3)&&a.seg[0].rows<87000)continue;
      if(a.seg[0].rows<80000&&m>=14&&!((variant&2)||a.seg[0].rows==4096))continue;''')
s=s.replace('unsigned rows=variant%12/4+4','unsigned rows=(variant%24/4==5?8:variant%24/4+2)')
s=s.replace('sply1/','blk1/')
s=s.replace('      if(m==1&&a.seg[0].rows<87000)continue;','')
s=s.replace('if(!std::ifstream(name))continue;','if(!std::ifstream(name)||!std::ifstream(name+".gate"))continue;')
s=s.replace('unsigned i=0;i<(getenv("PMC")?3:41);','unsigned i=0;i<(getenv("PMC")?3:41);')
Path('b32bench.cpp').write_text(s)
