# answers.py LOG : the written answers of a chat run as text. Python of /srv/dev/opt/venvs/ds41-ref
import re,sys
from tokenizers import Tokenizer
src=open(__file__.replace('answers.py','mkchat.py')).read(); tk=Tokenizer.from_file(re.search(r"from_file\(['\"]([^'\"]+)",src)[1])
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'MEASURED CHAT (\d+) answer (\d+): (.*); words((?: -?\d+)+)',l)
    if m: print(f'== chat {m[1]} answer {m[2]}: {m[3]}\n'+tk.decode([int(x) for x in m[4].split()],skip_special_tokens=False)+'\n')
