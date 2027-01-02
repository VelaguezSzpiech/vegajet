# CPU-only MockBackend harness; trap on every unlinked runtime dependency.
from pathlib import Path
import subprocess,os
os.environ['TMPDIR']=os.getcwd()
objs=sorted(map(str,Path('obj').glob('*.o')))
symbols={l.split()[-1] for l in subprocess.check_output(['nm','-u',*objs],text=True).splitlines() if ' U _ZN' in l and '7vegajet' in l}
with open('traps.cpp','w') as f:
 print('#include <cstdio>\n#include <cstdlib>',file=f)
 for i,s in enumerate(sorted(symbols)):
  print(f'extern "C" __attribute__((weak)) void trap{i}() asm("{s}"); void trap{i}() {{std::fprintf(stderr,"unexpected call: {s}\\n");std::exit(99);}}',file=f)
subprocess.run(['clang++','-std=c++17','-Wl,--gc-sections','-ffunction-sections',*objs,'traps.cpp','-o','parity'],check=True)
subprocess.run(['./parity'],check=True)
