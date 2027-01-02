from pathlib import Path
from collections import Counter
import re
root=Path(__file__).resolve().parent
want={'16_16_18','22_22_18','22_22_21','22_18_21','18_18_21','21_21_23','23_23_23','22_18_18'}
checked=cases=0
for fmt in sorted(want):
    p=root/('test_'+fmt+'.log'); log=p.read_text()
    assert '-fsanitize=address,undefined' in log and '-O2' in log and '-DHY41_EMU' in log
    assert not re.search('ERROR|WARNING|runtime error|failed|Sanitizer|differs at byte',log),p
    g,u,d=fmt.split('_')
    result=re.findall(rf'^PASS GU={g}/{u} down={d} M=(\d+) D=(\d+) .*memcmp=0$',log,re.M)
    hist=Counter(int(m) for m,_ in result)
    assert hist==Counter([*range(1,13),12,12]),(fmt,hist)
    assert {int(D) for m,D in result if m=='12'}=={126,16,192}
    total=int(re.search(r'HY41_EMU PASS bytes=(\d+) differing_bits=0\n?\Z',log).group(1))
    assert total==67492584
    print(f'{fmt}: M=1..12 plus M=12 shared/disjoint, {total} bytes equal')
    checked+=total;cases+=len(result)
assert 'PASS: 4900 lists' in (root/'rows.log').read_text()
assert 'PASS route patterns=1048320 take4 passes=1970176 (M,D) grids=1068' in (root/'routes.log').read_text()
print(f'PASS {cases} MoE cases, {checked} bytes, 0 differing bits; rows/list and exhaustive mask/grid tests PASS')
