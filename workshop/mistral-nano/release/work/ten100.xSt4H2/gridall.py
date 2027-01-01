from pathlib import Path
p=Path('gridscreen.cpp').read_text().replace('variant<16;','variant<32;')
p=p.replace('if((variant&1)&&a.seg[0].xd)continue;', '''if((variant&1)&&a.seg[0].xd)continue;
      if(variant>=16&&!(variant&1)&&!a.seg[0].xd)continue;''')
p=p.replace('unsigned width=variant<4?8:variant<8?6:variant<12?5:4;', 'unsigned width=variant>=24?6:variant>=16||variant<4?8:variant<8?6:variant<12?5:4;')
p=p.replace('auto name=std::string(variant<10?"grid2/v00":"grid2/v0")+std::to_string(variant)+".hsaco";','''unsigned jg=variant%16;
      auto name=std::string(variant<16?"grid2/":"grid3ok/")+(jg<10?"v00":"v0")+std::to_string(jg)+".hsaco";''')
Path('gridall.cpp').write_text(p)
