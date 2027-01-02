"""Private fixture factory. Never send this module, controls or test vectors to a client."""
from dataclasses import dataclass, field
from itertools import permutations, combinations
from math import comb, gcd, lcm, prod
import random
from queries import repo


@dataclass
class Case:
    id: str
    kind: str
    prompt: str
    reference: object
    failure: object
    tests: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    steps: list = field(default_factory=list)


def puzzles():
    return [
        ('Smallest integer above 130 congruent to 3 mod 7 and 2 mod 9?', next(i for i in range(131,200) if i%7==3 and i%9==2)),
        ('How many distinct arrangements of the letters in BALLOON have adjacent Ls?', 720//2),
        ('A tank fills in 8 hours but a leak empties it in 20. Minutes to fill from empty with both running?', 60*40//3),
        ('Count subsets of {2,3,5,7,11,13} summing to 18.', sum(sum(s)==18 for k in range(7) for s in combinations([2,3,5,7,11,13],k))),
        ('Last two digits of 17 raised to power 43 as a number?', pow(17,43,100)),
        ('On a grid take 6 east and 4 north unit steps. How many paths avoid (3,2) from (0,0)?',comb(10,4)-comb(5,2)**2),
        ('Three bells ring together at noon then every 14, 18 and 21 minutes. Minutes to next simultaneous ring?', lcm(14,18,21)),
        ('A 5 by 6 checkerboard has how many axis-aligned squares of all sizes?',sum((6-i)*(7-i) for i in range(1,6))),
        ('With 7 red and 5 green distinct balls, how many unordered draws of 4 include both colors?',comb(12,4)-comb(7,4)-5),
        ('Tree has only binary (two-child) and leaf nodes. With 83 total nodes how many leaves?',42),
        ('From A to D edges AB=7 AC=4 CB=1 BD=4 CD=8 AD=10. Minimum total cost?',9),
        ('Starting at 3 iterate x <- (3x+2) mod 101 nine times. Final x?',(4*3**9-1)%101),
        ('How many positive divisors of (2^6 times 3^4 times 5^2) are perfect squares?',4*3*2),
        ('From 1 to 923 inclusive how often is the decimal digit 7 written?',sum(str(i).count('7') for i in range(1,924))),
        ('Four different books A B C D lined up: A before C and B not beside D. Count orders.',sum(p.index('A')<p.index('C') and abs(p.index('B')-p.index('D'))!=1 for p in permutations('ABCD'))),
        ('Two fair six-sided dice. Given at least one 4, how many ordered outcomes have sum at least 8?',5),
        ('The arithmetic progression starts 11,18,25. Sum of terms below 200?',sum(range(11,200,7))),
        ('How many trailing decimal zeros does 231 factorial have?',sum(231//d for d in (5,25,125))),
        ('A ferry goes 24 km downstream in 2 hours and upstream in 3. Current speed in km/h?',2),
        ('Smallest number of standard 9- and 14-unit packs totaling exactly 135 units?',min(i+j for i in range(16) for j in range(11) if i*9+j*14==135)),
        ('How many integers 1 through 900 are divisible by 8 or 15 but not both?',900//8+900//15-2*(900//120)),
        ('Point (3,-2) rotated counterclockwise 90 degrees about (1,1). Sum of new coordinates?',7),
        ('Each week retain half the stock, then add 12. Start with 152. After five weeks?',24+(152-24)//32),
        ('How many ways to tile a 2 by 9 rectangle with identical 1 by 2 dominoes, rotations allowed?',55),
    ]


# A remote-looking workflow is a local two-state transducer. No dynamic dispatch.
WORK = [
    ('parcel','dispatch','weight','double the weight',lambda x:x*2),
    ('library','renew','days','days plus a week',lambda x:x+7),
    ('invoice','settle','cents','cents less a tenth rounded down (subtract floor(cents/10))',lambda x:x-x//10),
    ('station','alert','celsius','boolean indicating celsius exceeds 35',lambda x:x>35),
    ('roster','reserve','people','number of full or partial groups of six',lambda x:(x+5)//6),
    ('shipment','label','aisle','string A followed by aisle padded to four digits',lambda x:f'A{x:04}'),
    ('basket','order','units','units rounded up to a multiple of eight',lambda x:(x+7)//8*8),
    ('meter','record','ticks','array [whole dozens, remainder]',lambda x:list(divmod(x,12))),
    ('ticket','triage','age','string late if age >= 48, otherwise open',lambda x:'late' if x>=48 else 'open'),
    ('budget','approve','spent','unspent portion of 100',lambda x:100-x),
    ('clinic','schedule','minute','object with integer values named hour and minute for elapsed time since midnight',lambda x:dict(hour=x//60,minute=x%60)),
    ('crate','allocate','mass','smaller of mass and 40',lambda x:min(x,40)),
    ('sensor','calibrate','raw','raw squared minus one',lambda x:x*x-1),
    ('badge','activate','zone','last digit as a string',lambda x:str(x%10)),
    ('route','assign','distance','boolean indicating distance is a multiple of 3',lambda x:x%3==0),
    ('locker','unlock','pin','reverse the two decimal digits as a string',lambda x:str(x)[::-1]),
    ('stock','replenish','level','units needed to reach at least 70',lambda x:max(70-x,0)),
    ('shift','publish','start','next hour modulo 24',lambda x:(x+1)%24),
    ('batch','split','size','array of two halves with any extra in first',lambda x:[(x+1)//2,x//2]),
    ('pump','regulate','pressure','pressure clipped to 30 through 60 inclusive',lambda x:max(30,min(60,x))),
    ('vote','certify','total','strict majority threshold',lambda x:x//2+1),
    ('furnace','convert','degrees','degrees Celsius converted to Fahrenheit rounded down',lambda x:x*9//5+32),
    ('cart','quote','price','price after adding 15 percent rounded up',lambda x:(115*x+99)//100),
    ('arena','seat','row','object with row unchanged and section equal to row modulo 4',lambda x:dict(row=x,section=x%4)),
]


def schema(value):
    if isinstance(value,dict):
        return dict(type='object',properties={k:schema(v) for k,v in value.items()},required=list(value),additionalProperties=False)
    if isinstance(value,list):
        return dict(type='array',items=schema(value[0]),minItems=len(value),maxItems=len(value))
    return dict(type={int:'integer',bool:'boolean',str:'string'}[type(value)])


def workflow(uid, i, rng):
    noun, action, fieldname, rule, fn = WORK[i]
    key = f'Å-{rng.randrange(100000):06d}'
    token, receipt = [f'{rng.getrandbits(64):016x}' for _ in range(2)]
    value = rng.randint(12,96)
    lookup = 'lookup_'+noun
    steps = [(lookup,dict(key=key),{fieldname:value,'version':token}),
             (action,dict(version=token,value=fn(value)),dict(receipt=receipt))]
    tools = [dict(type='function',function=dict(name=name,parameters=schema(args))) for name,args,_ in steps]
    prompt = (f'Call {lookup} once for key {key}, then {action} once with the returned version and '
              f'value computed from {fieldname}: {rule}. One call per turn. Finish with only JSON '
              '{"receipt":"..."} from the second result.')
    return Case(uid,'tool',prompt,dict(receipt=receipt),dict(receipt='wrong'),tools=tools,steps=steps)


RULES = [
    ('a+b-c',lambda a,b,c:a+b-c),('max(a,b,c) minus min(a,b,c)',lambda *x:max(x)-min(x)),
    ('median',lambda *x:sorted(x)[1]),('sum of the two largest',lambda *x:sum(sorted(x)[1:])),
    ('a times b plus c',lambda a,b,c:a*b+c),('floor of mean',lambda *x:sum(x)//3),
    ('units short of a target of 300 after adding all three',lambda *x:300-sum(x)),
    ('a plus twice b plus three times c',lambda a,b,c:a+2*b+3*c),
    ('absolute change a to b plus absolute change b to c',lambda a,b,c:abs(a-b)+abs(b-c)),
    ('ceil of total divided by 7',lambda *x:(sum(x)+6)//7),('largest pair product',lambda *x:prod(sorted(x)[1:])),
    ('a minus smaller of b and c',lambda a,b,c:a-min(b,c)),
    ('a*b*c',lambda *x:prod(x)),('sum of squares',lambda *x:sum(v*v for v in x)),
    ('minimum of all three',min),('a+b modulo c (apply modulo last)',lambda a,b,c:(a+b)%c),
    ('a plus positive part of b-c',lambda a,b,c:a+max(0,b-c)),('sum after capping each at 50',lambda *x:sum(min(v,50) for v in x)),
    ('a times (b+c)',lambda a,b,c:a*(b+c)),('sum of two smallest',lambda *x:sum(sorted(x)[:2])),
    ('largest value',max),('total after removing floor of 10% of total',lambda *x:sum(x)-sum(x)//10),
    ('absolute difference of a+b and c',lambda a,b,c:abs(a+b-c)),('greatest common divisor of all three',gcd),
]


def dossier(uid,i,rng):
    rule, formula = RULES[i]
    site = f'P{rng.getrandbits(32):08x}'
    rows = [f'R{j}: region P{rng.getrandbits(32):08x} unit U{rng.randrange(90000)} status final reading {rng.randrange(100)}.' for j in range(1600)]
    ids = rng.sample([16,160,400,800,1200,1440,1584],5)
    units = rng.sample(range(10000,99999),3)
    values = rng.sample(range(11,97),3)
    rows[ids[0]] = f'R{ids[0]}: region {site} active mapping a,b,c respectively '+','.join(f'U{x}' for x in units)
    rows[ids[1]] = f'R{ids[1]}: region {site} withdrawn mapping a,b,c respectively U1,U2,U3.'
    for unit,v,j in zip(units,values,ids[2:]):
        rows[j] = f'R{j}: region {site} unit U{unit} status final reading {v}.'
        rows[j-1] = f'R{j-1}: region {site} unit U{unit} status draft reading {v+1}.'
    prompt = (f'Reconcile the active mapping for {site} with final readings from that region only. '
              f'Compute {rule}. Return JSON only: readings (array in a,b,c order), result (integer), '
              'citations (array of integer row numbers for active mapping then a,b,c evidence in order).\n'+'\n'.join(rows))
    answer = dict(readings=values,result=formula(*values),citations=ids[:1]+ids[2:])
    return Case(uid,'document',prompt,answer,dict(answer,citations=ids[1:]))


def suite(split):
    start = {'pilot':0,'confirmation':12}[split]
    for kind in ('fix','feature','tool','reason','document'):
        for i in range(start,start+12):
            uid = f'{split}-{kind}-{i:02}'
            rng = random.Random('heldout-v1:'+uid)
            if kind in ('fix','feature'):
                yield Case(uid,kind,*repo(kind,i,rng))
            elif kind == 'reason':
                question, answer = puzzles()[i]
                yield Case(uid,kind,question+' Return just a JSON integer.',answer,answer+1)
            elif kind == 'tool':
                yield workflow(uid,i,rng)
            else:
                yield dossier(uid,i,rng)
