"""Original, fixed smoke tasks (NOT official benchmark problems).
Mock programs and hidden expected outputs are independent and never sent to a model.
"""
import json
from fractions import Fraction
from pathlib import Path


# Each task: slug, one-line case description, cases, hand-computed answers, mock program body.
ARRAYS = '7|0|1 2 3 4|4 3 2 1|2 2 2|-3 4 -1 4 -5|3 -2 0 -2 3|0 0 -1 1 0|5 1 5 1 5'
WORDS = 'a|aa|ab|abba|abcabc|aaaaa|banana|racecar|abcbaab|abacabad'
CODE = [
    ('inversions', 'Count pairs i<j with a[i]>a[j].', ARRAYS, '0 0 0 6 0 5 4 3 3',
     'return sum(x>y for i,x in enumerate(a) for y in a[i+1:])'),
    ('zero-sums', 'Count nonempty contiguous subarrays summing to zero.', ARRAYS, '0 1 0 0 0 1 1 10 0',
     'return sum(sum(a[i:j])==0 for i in range(len(a)) for j in range(i+1,len(a)+1))'),
    ('rob', 'Maximize the sum of a subset of nonadjacent positions. Empty is allowed.', ARRAYS, '7 0 6 6 4 8 6 1 15',
     'u=v=0\nfor x in a: u,v=v,max(v,u+x)\nreturn v'),
    ('consecutive', 'Length of the longest run of consecutive distinct integer values present, in any order.', ARRAYS+'|10 4 1 3 2 3 7', '1 1 4 4 1 1 1 3 1 4',
     's=set(a); best=0\nfor x in s:\n y=x\n while y in s: y+=1\n best=max(best,y-x)\nreturn best'),
    ('profit', 'Largest possible a[j]-a[i] for i<j; return 0 if no positive difference.', ARRAYS, '0 0 3 0 0 7 5 2 4',
     'return max(x-min(a[:i+1]) for i,x in enumerate(a))'),
    ('mex', 'Smallest nonnegative integer absent from the line.', ARRAYS+'|1 0 3 2 4|0 2', '0 1 0 0 0 0 1 2 0 5 1',
     'return next(i for i in range(len(a)+1) if i not in a)'),
    ('inc', 'Length of a longest strictly increasing subsequence, not necessarily contiguous.', ARRAYS, '1 1 4 1 1 3 3 2 2',
     'd=[]\nfor i,x in enumerate(a): d.append(1+max([d[j] for j in range(i) if a[j]<x] or [0]))\nreturn max(d)'),
    ('balance', 'Smallest 0-based index where sums strictly left and right agree, else -1.', ARRAYS+'|1 7 3 6 5 6', '0 0 -1 -1 1 -1 2 0 2 3',
     'return next((i for i in range(len(a)) if sum(a[:i])==sum(a[i+1:])), -1)'),
    ('rain', 'Units of water trapped between unit-width bars of these nonnegative heights after rain.',
     '1|0 0|2 0 2|3 1 2 1 4|4 2 0 3 2 5|0 1 0 2 1 0 1 3 2 1 2 1|5 4 3 2', '0 0 2 5 9 6 0',
     'return sum(min(max(a[:i+1]),max(a[i:]))-x for i,x in enumerate(a))'),
    ('majority', 'Value occurring strictly more than half the time, or NONE if absent.',
     '9|0 0|1 1 2 2|1 1 2|3 1 3 1 3|-2 -2 0 0 -2|1 2 3 4 4', '9 0 NONE 1 3 -2 NONE',
     'return next((x for x in a if a.count(x)*2>len(a)), "NONE")'),
    ('unique-span', 'Length of the longest contiguous substring without a repeated character.', WORDS, '1 1 2 2 3 1 3 4 3 3',
     'return max(j-i for i in range(len(a)) for j in range(i+1,len(a)+1) if len(set(a[i:j]))==j-i)'),
    ('pal-count', 'Number of palindromic nonempty contiguous substrings, counting occurrences.', WORDS, '1 3 2 6 6 15 10 10 11 13',
     'return sum(a[i:j]==a[i:j][::-1] for i in range(len(a)) for j in range(i+1,len(a)+1))'),
    ('period', 'Length of the shortest nonempty block whose exact repetitions form the string (one repetition allowed).',
     WORDS+'|abababa|xyzxyzxyz', '1 1 2 4 3 1 6 7 7 8 7 3',
     'return next(i for i in range(1,len(a)+1) if a[:i]*(len(a)//i)==a)'),
    ('min-rotation', 'Lexicographically smallest cyclic rotation of the string.', WORDS, 'a aa ab aabb abcabc aaaaa abanan acecarr aababcb abacabad',
     'return min(a[i:]+a[:i] for i in range(len(a)))'),
    ('border', 'Length of the longest proper prefix also a suffix; overlap allowed, empty counts.', WORDS, '0 1 0 1 3 4 0 1 2 0',
     'return max(i for i in range(len(a)) if a[:i]==a[len(a)-i:])'),
    ('edit', 'Two lowercase words separated by one space. Find the minimum number of single-letter insertions, deletions and replacements to turn the first into the second.',
     'a a|ab ba|kitten sitting|flaw lawn|apple apply|sunday saturday|abc a|train rain', '0 2 3 2 1 3 2 1',
     'x,y=a.split(); d=list(range(len(y)+1))\nfor i,c in enumerate(x,1):\n r=[i]\n for j,b in enumerate(y,1): r.append(min(r[-1]+1,d[j]+1,d[j-1]+(c!=b)))\n d=r\nreturn d[-1]'),
    ('brackets', 'A string of ()[]{} brackets. Print YES if correctly balanced and nested, otherwise NO.',
     '()|([)]|{}[]()|((|]|[{()}]|[[]]]|(()[])|}{', 'YES NO YES NO NO YES NO YES NO',
     'while any(b in a for b in ("()","[]","{}")):\n for b in ("()","[]","{}"): a=a.replace(b,"")\nreturn "NO" if a else "YES"'),
    ('coins', 'First integer is a target >=0; the rest are positive coin denominations. Fewest unlimited coins for exact target, or -1.',
     '0 3|7 2 4|6 1 3 4|11 1 2 5|23 4 7 9|9 9 9|13 2 5 6', '0 -1 2 3 3 1 3',
     't,*coins=a; d=[0]\nfor i in range(1,t+1): d.append(min([d[i-c]+1 for c in coins if c<=i] or [t+1]))\nreturn d[t] if d[t]<=t else -1'),
    ('jumps', 'Each nonnegative entry is the maximum forward jump from its index. Fewest jumps from first to last, or -1.',
     '0|1 0|0 1|2 3 1 1 4|3 2 1 0 4|2 0 2 0 1|1 1 1 1 1|9 0 1', '0 1 -1 2 -1 2 4 1',
     'd=[0]+[999]*len(a)\nfor i,x in enumerate(a):\n for j in range(i+1,min(i+x+1,len(a))): d[j]=min(d[j],d[i]+1)\nreturn -1 if d[len(a)-1]==999 else d[len(a)-1]'),
    ('meetings', 'Even-length list of alternating start,end times (start<end). Maximum number of nonoverlapping meetings. Touching is OK.',
     '1 2|1 4 2 3 3 5|0 2 2 4 4 6|1 9 2 8 3 7|4 8 1 4 0 2 2 3|0 1 0 1 1 2|-4 -2 -3 0 -2 1', '1 2 3 1 3 2 2',
     'end=-10**9; n=0\nfor y,x in sorted(zip(a[1::2],a[::2])):\n if x>=end: n+=1; end=y\nreturn n'),
]

MATH = [
    ('paths', 'How many shortest east/north lattice paths from (0,0) to (6,4) avoid (3,2)?', '110'),
    ('series', 'Find the sum of the first 12 terms of the geometric sequence 3, 6, 12, ...', '12285'),
    ('dice', 'Two fair six-sided dice are rolled. Given an even sum, what is the probability the sum is at least 10?', '2/9'),
    ('triangle', 'What is the area of a triangle with sides 13, 14 and 15?', '84'),
    ('abs', 'Find the sum of all real solutions of |2x-5| + |x+1| = 14.', '8/3'),
    ('coeff', 'Find the coefficient of x^4 in (2x-3)^6.', '2160'),
    ('digits', 'How many four-digit positive integers have strictly increasing digits from left to right?', '126'),
    ('rates', 'Two pipes fill a tank individually in 6 and 8 hours. A drain empties it in 12 hours. Starting empty, hours to fill with all three open?', '24/5'),
    ('tangent', 'A circle is inscribed in a square of area 144. What is the square of the radius of the circle?', '36'),
    ('poly', 'If r+s+t=6, rs+rt+st=9 and rst=2, find r^3+s^3+t^3.', '60'),
    ('urn', 'A bag contains 4 white, 3 red and 2 blue balls. Three balls are drawn without replacement. Probability of exactly one of each color?', '2/7'),
    ('arrange', 'How many distinct arrangements of the letters in BALLOON have the two Ls separated (not adjacent)?', '900'),
    ('factorial', 'How many trailing zero digits are in the decimal representation of 250!?', '62'),
    ('average', 'A car travels equal distances at 45, 60 and 90 km/h with no stops. Find the average speed in km/h.', '60'),
    ('integer', 'How many integer pairs (x,y) satisfy |x|+|y| <= 7?', '113'),
    ('quadratic', 'The minimum of 3x^2-12x+c over real x is -7. Find c.', '5'),
    ('floor', 'Evaluate the sum of floor(k/4) for integer k from 1 through 31 inclusive.', '112'),
    ('recurrence', 'Given a_1=2 and a_(n+1)=3a_n-1, find a_6.', '365'),
    ('polygon', 'A convex polygon has 77 diagonals. How many sides does it have?', '14'),
    ('clock', 'At exactly 3:40, how many degrees are in the smaller angle between the hands of an analog clock?', '130'),
]

# Pairs of available tool schemas include distractors. All arguments required.
SCHEMAS = {
    'convert': {'amount':'integer','source':'string','target':'string'},
    'stock': {'sku':'string','warehouse':'string'},
    'remind': {'title':'string','minutes':'integer'},
    'route': {'origin':'string','destination':'string','avoid_tolls':'boolean'},
    'search': {'query':'string','limit':'integer'},
    'tag': {'id':'integer','labels':'array'},
    'translate': {'text':'string','language':'string'},
    'reserve': {'room':'string','seats':'integer','projector':'boolean'},
}
TOOLS = [
    ('json','convert stock','Convert 75 EUR to JPY.', [('convert',dict(amount=75,source='EUR',target='JPY'))]),
    ('json','remind reserve','Remind me in an hour and a quarter. Title: Tea break', [('remind',dict(title='Tea break',minutes=75))]),
    ('json','search tag','Set labels on record 42 to bug and ui, in that order.', [('tag',dict(id=42,labels=['bug','ui']))]),
    ('json','reserve route','Book room A3 for eight people without a projector.', [('reserve',dict(room='A3',seats=8,projector=False))]),
    ('json','stock search','Check stock for SKU 0017 at both LAX and SEA independently.', [('stock',dict(sku='0017',warehouse=w)) for w in ('LAX','SEA')]),
    ('dsml','route reserve','Plan a route from Oslo to Bergen avoiding toll roads.', [('route',dict(origin='Oslo',destination='Bergen',avoid_tolls=True))]),
    ('dsml','translate search','Translate the text "A quiet morning" into French. Use the English language name.', [('translate',dict(text='A quiet morning',language='French'))]),
    ('dsml','search stock','Find the top three results for the exact query: red oak', [('search',dict(query='red oak',limit=3))]),
    ('dsml','tag remind','Add labels ["urgent","docs"] in order to item 19 and independently set a 20 minute reminder titled Review.', [('tag',dict(id=19,labels=['urgent','docs'])),('remind',dict(title='Review',minutes=20))]),
    ('dsml','convert route','Convert 150 USD to CAD and separately 20 GBP to CHF. Issue parallel calls.', [('convert',dict(amount=150,source='USD',target='CAD')),('convert',dict(amount=20,source='GBP',target='CHF'))]),
]


def schema(name):
    fields = SCHEMAS[name]
    props = {k: ({'type':t,'items':{'type':'string'}} if t=='array' else {'type':t}) for k,t in fields.items()}
    return dict(type='function',function=dict(name=name,parameters=dict(type='object',properties=props,required=list(fields),additionalProperties=False)))


def builtin():
    tasks = []
    for key, desc, samples, expected, body in CODE:
        lines = samples.split('|')
        assert len(lines) == len(expected.split())
        numeric = lines[0][0] in '0123456789-'
        kind = ('1 to 100 space-separated integers in [-1000,1000], no length prefix. ' if numeric
                else ('' if key in ('brackets','edit') else 'One nonempty lowercase English word. '))
        prompt = ('First line T (1..100). Then T independent cases, one line per case. '+kind+desc+
                  ' Print exactly one answer per case on its own line.')
        mock = 'def f(a):\n    '+body.replace('\n','\n    ')+'\nfor _ in range(int(input())):\n    print(f(' + ('list(map(int,input().split()))' if numeric else 'input()')+'))'
        tasks.append(dict(id='code-'+key,domain='Python',prompt=prompt,tests=[(str(len(lines))+'\n'+'\n'.join(lines)+'\n','\n'.join(expected.split()))],mock=mock))
    tasks.extend(dict(id='math-'+k,domain='Math',prompt=q,answer=a) for k,q,a in MATH)
    return tasks


def local_benchmarks(directory):
    """Fixed first 20 eligible rows per input in file order. Plain JSON only; never unpickle LCB cases."""
    def records(name):
        with (Path(directory)/name).open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    code, math = [], []
    for row in records('livecodebench.jsonl'):
        cases = []
        for field in ('public_test_cases', 'private_test_cases'):
            raw = row[field]
            if isinstance(raw, str):
                if not raw.lstrip().startswith('['):
                    raise ValueError('LCB needs pre-exported JSON tests; compressed/pickled records are not loaded')
                raw = json.loads(raw)
            if not isinstance(raw, list) or not raw:
                raise ValueError('LCB requires both public and private case arrays')
            cases.extend(raw)
        if any(c['testtype'] != 'stdin' for c in cases):
            continue
        tests = [(c['input'], c['output']) for c in cases]
        if any(not isinstance(x,str) or not isinstance(y,str) or len(y.encode())>60000 for x,y in tests):
            continue
        code.append(dict(id='lcb-'+str(row['question_id']),domain='Python',prompt=row['question_content'],tests=tests))
        if len(code)==20:
            break
    for row in records('math500.jsonl'):
        try:
            answer = str(Fraction(str(row['answer']).strip()))
        except (ValueError, ZeroDivisionError):
            continue
        math.append(dict(id='m500-'+str(row['unique_id']),domain='Math',prompt=row['problem'],answer=answer))
        if len(math)==20:
            break
    return code+math


def suite(directory=None):
    tasks = local_benchmarks(directory) if directory else builtin()
    for mode, names, prompt, expected in TOOLS:
        tasks.append(dict(id=mode+'-'+names.split()[0],domain=mode.upper(),prompt=prompt,
                          tools=[schema(n) for n in names.split()],calls=[dict(name=n,arguments=a) for n,a in expected]))
    if ([t['domain'] for t in tasks] != ['Python']*20+['Math']*20+['JSON']*5+['DSML']*5 or
            len({t['id'] for t in tasks})!=50 or len({t['prompt'] for t in tasks})!=50):
        raise ValueError('need 20 distinct Python, 20 distinct rational math, 5 JSON and 5 DSML tasks')
    return tasks
