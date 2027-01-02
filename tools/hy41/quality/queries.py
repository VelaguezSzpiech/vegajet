"""Original SQLite micro-repositories. Oracles use Python, not the submitted SQL."""
from collections import Counter
from itertools import accumulate
from math import prod

# Each account has a nonempty chronological sequence x. First and last use seq, not value.
FIX = [
    ('net of all debits (negative values), as a positive magnitude or zero', 'sum(v<0)', 'sum(max(-v,0))', lambda x: -sum(min(v,0) for v in x)),
    ('number of distinct positive amounts', 'count(distinct v)', 'count(distinct case when v>0 then v end)', lambda x: len({v for v in x if v>0})),
    ('spread between largest and smallest amount', 'max(v)+min(v)', 'max(v)-min(v)', lambda x: max(x)-min(x)),
    ('last amount minus first amount', 'max(v)-min(v)', 'last_v-first_v', lambda x: x[-1]-x[0]),
    ('number of strict increases from the preceding event', 'sum(v>0)', 'sum(case when v>prev then 1 else 0 end)', lambda x: sum(b>a for a,b in zip(x,x[1:]))),
    ('peak cumulative balance including opening zero', 'sum(v)', 'max(max(balance,0))', lambda x: max(accumulate(x,initial=0))),
    ('smallest strictly positive amount or zero', 'min(v)', 'coalesce(min(case when v>0 then v end),0)', lambda x: min((v for v in x if v>0), default=0)),
    ('count of amounts appearing exactly once', 'count(distinct v)', 'sum(freq=1)', lambda x: list(Counter(x).values()).count(1)),
    ('sum of amounts at odd chronological positions (one-based)', 'sum(v*(seq%2))', 'sum(v*(pos%2))', lambda x: sum(x[::2])),
    ('absolute size of the biggest single movement', 'abs(max(v))', 'max(abs(v))', lambda x: max(map(abs,x))),
    ('integer count of amounts strictly above account mean', 'sum(v>0)', 'sum(v>av)', lambda x: sum(v*len(x)>sum(x) for v in x)),
    ('sum of the two largest amounts including ties, or the only amount', 'max(v)', 'sum(case when rn<=2 then v else 0 end)', lambda x: sum(sorted(x)[-2:])),
    ('count of adjacent equal pairs, including overlaps', 'count(*)-count(distinct v)', 'sum(case when v=prev then 1 else 0 end)', lambda x: sum(a==b for a,b in zip(x,x[1:]))),
    ('second largest distinct amount, zero if absent', 'max(v)', 'coalesce(max(case when dr=2 then v end),0)', lambda x: sorted(set(x))[-2] if len(set(x))>1 else 0),
    ('minimum starting deposit to avoid any negative balance', 'abs(sum(v))', '-min(min(balance,0))', lambda x: -min(accumulate(x,initial=0))),
    ('number of changes of sign between adjacent nonzero values (zero breaks adjacency)', 'sum(v<0)', 'sum(case when prev*v<0 then 1 else 0 end)', lambda x: sum(a*b<0 for a,b in zip(x,x[1:]))),
    ('sum of the distinct negative amounts only', 'sum(distinct v)', 'coalesce(sum(distinct case when v<0 then v end),0)', lambda x: sum(v for v in set(x) if v<0)),
    ('number of later repeats of the first amount', 'count(*)-1', 'sum(v=first_v)-1', lambda x: x.count(x[0])-1),
    ('one-based position of the earliest maximum', 'max(seq)', 'min(case when dr=1 then pos end)', lambda x: x.index(max(x))+1),
    ('total travel between adjacent amounts, excluding opening movement', 'sum(abs(v))', 'coalesce(sum(abs(v-prev)),0)', lambda x: sum(abs(a-b) for a,b in zip(x,x[1:]))),
    ('amount at lower median position after sorting ascending', 'cast(avg(v) as int)', 'max(case when rn=n/2+1 then v end)', lambda x: sorted(x)[(len(x)-1)//2]),
    ('count of negative cumulative balances after events', 'sum(v<0)', 'sum(balance<0)', lambda x: sum(v<0 for v in accumulate(x))),
    ('largest multiplicity of any amount', 'count(*)', 'max(freq)', lambda x: max(Counter(x).values())),
    ('weighted sum, each amount multiplied by its chronological position starting at one', 'sum(seq*v)', 'sum(pos*v)', lambda x: sum(i*v for i,v in enumerate(x,1))),
]
WINDOW = '''with w as (select *,
 lag(v) over t prev, first_value(v) over t first_v,
 first_value(v) over(partition by acct order by seq desc) last_v,
 sum(v) over t balance, row_number() over t pos,
 count(*) over(partition by acct,v) freq, avg(v) over(partition by acct) av,
 count(*) over(partition by acct) n,
 row_number() over(partition by acct order by v desc) rn,
 dense_rank() over(partition by acct order by v desc) dr
 from events window t as (partition by acct order by seq)) '''

# Feature files have separately tested contracts; report also runs against unseen stage data.
FEATURE = [
    ('net balance','sum(v)',sum, 'count insolvent accounts (negative)', 'sum(m<0)',lambda y:sum(m<0 for m in y)),
    ('event count','count(*)',len,'largest event count','max(m)',max),
    ('gross turnover','sum(abs(v))',lambda x:sum(map(abs,x)),'total above per-account deductible 5 (sum of excesses)','sum(max(m-5,0))',lambda y:sum(max(m-5,0) for m in y)),
    ('largest credit, floor zero','max(max(v,0))',lambda x:max(0,max(x)),'number tied for largest','sum(m=(select max(m) from stage))',lambda y:y.count(max(y))),
    ('number of zeros','sum(v=0)',lambda x:x.count(0),'count accounts without zeros','sum(m=0)',lambda y:y.count(0)),
    ('sum of squares','sum(v*v)',lambda x:sum(v*v for v in x),'difference between largest and smallest metric','max(m)-min(m)',lambda y:max(y)-min(y)),
    ('distinct amount count','count(distinct v)',lambda x:len(set(x)),'count accounts with at least three','sum(m>=3)',lambda y:sum(m>=3 for m in y)),
    ('amount of earliest event','first_v',lambda x:x[0],'sum only positive metrics','sum(max(m,0))',lambda y:sum(max(m,0) for m in y)),
    ('number of odd amounts','sum(abs(v)%2)',lambda x:sum(v%2 for v in x),'total pairs within accounts, discarding leftovers','sum(m/2)',lambda y:sum(m//2 for m in y)),
    ('minimum amount','min(v)',min,'sum distinct metrics','sum(distinct m)',lambda y:sum(set(y))),
    ('count of amounts divisible by three','sum(v%3=0)',lambda x:sum(v%3==0 for v in x),'sum capped at two per account','sum(min(m,2))',lambda y:sum(min(m,2) for m in y)),
    ('last event amount','last_v',lambda x:x[-1],'count metrics below their mean','sum(m<(select avg(m) from stage))',lambda y:sum(m*len(y)<sum(y) for m in y)),
    ('sum of positive amounts','sum(max(v,0))',lambda x:sum(v for v in x if v>0),'sum of per-account ceilings after division by 4','sum((m+3)/4)',lambda y:sum((m+3)//4 for m in y)),
    ('amount count minus distinct amount count','count(*)-count(distinct v)',lambda x:len(x)-len(set(x)),'count accounts with repeats','sum(m>0)',lambda y:sum(m>0 for m in y)),
    ('absolute net balance','abs(sum(v))',lambda x:abs(sum(x)),'sum except one largest metric','sum(m)-max(m)',lambda y:sum(y)-max(y)),
    ('negative event count','sum(v<0)',lambda x:sum(v<0 for v in x),'sum squared counts','sum(m*m)',lambda y:sum(m*m for m in y)),
    ('largest amount','max(v)',max,'minimum of the maxima','min(m)',min),
    ('sum of even amounts','sum(v*(v%2=0))',lambda x:sum(v for v in x if v%2==0),'number of distinct metrics','count(distinct m)',lambda y:len(set(y))),
    ('net sign (+1,0,-1)','(sum(v)>0)-(sum(v)<0)',lambda x:(sum(x)>0)-(sum(x)<0),'absolute difference of positive and negative account counts','abs(sum(m))',lambda y:abs(sum(y))),
    ('sum of amounts excluding one smallest','sum(v)-min(v)',lambda x:sum(x)-min(x),'sum metrics strictly above 3','sum(m*(m>3))',lambda y:sum(m for m in y if m>3)),
    ('positive event count','sum(v>0)',lambda x:sum(v>0 for v in x),'number of unordered pairs of positive events within accounts, summed','sum(m*(m-1)/2)',lambda y:sum(m*(m-1)//2 for m in y)),
    ('count of amounts in [-2,2]','sum(abs(v)<=2)',lambda x:sum(abs(v)<=2 for v in x),'count accounts tied for smallest','sum(m=(select min(m) from stage))',lambda y:y.count(min(y))),
    ('sum of amounts clamped individually to [-3,3]','sum(min(max(v,-3),3))',lambda x:sum(min(3,max(-3,v)) for v in x),'sum absolute metrics','sum(abs(m))',lambda y:sum(map(abs,y))),
    ('last cumulative balance minus opening event','sum(v)-first_v',lambda x:sum(x[1:]),'largest absolute metric','max(abs(m))',lambda y:max(map(abs,y))),
]


def repo(kind, i, rng):
    spec = ('SQLite. events(acct INTEGER,seq INTEGER,v INTEGER), no NULLs. Unique increasing '
            'but gapped seq within each acct gives chronology. Signed amounts v. Return only a JSON '
            'object mapping each listed file to a complete single SELECT (WITH allowed). Integer '
            'results, no extensions. Allowed functions: sum, min, max, count, avg, abs, coalesce, '
            'ifnull, lag, lead, rank, dense_rank, row_number, first_value, last_value, nth_value, round. '
            'First query returns (acct,m) for every present account in ascending acct order. ')
    if kind == 'fix':
        goal, bug, expr, oracle = FIX[i]
        spec += 'Fix metric.sql to compute per account: '+goal+'.'
        file = 'metric.sql'
        start = {file: 'select acct,'+bug+' as m from events group by acct order by acct'}
    else:
        goal, expr, oracle, report, aggregate, combine = FEATURE[i]
        spec += ('Implement stage.sql on events: per account '+goal+'. Its output becomes stage(acct,m). '
                 'Implement report.sql using only nonempty stage: one integer row, one column: '+report+'.')
        file = 'stage.sql'
        start = {file:'select acct,0 as m from events group by acct order by acct', 'report.sql':'select -999'}
    answer = {file: WINDOW+'select acct,'+expr+' as m from w group by acct order by acct'}
    if kind == 'feature':
        answer['report.sql'] = 'select '+aggregate+' from stage'
    tests = []
    groups = [[[0],[-7],[6],[1,1,-2,1],[9,-4,9,0,-4],[-3,0,2,2]], [[-2,-2,5]], [[0,0],[0]],
              *[[[rng.randrange(-9,10) for _ in range(rng.randint(1,14))]
                 for _ in range(rng.randint(2,8))] for _ in range(7)]]
    if kind == 'fix':
        groups.append([])
    for group in groups:
        records, expected = [], []
        for a,x in zip(sorted(rng.sample(range(1,100),len(group))),group):
            seq = sorted(rng.sample(range(1,200),len(x)))
            records.extend([a,s,v] for s,v in zip(seq,x))
            expected.append([a,oracle(x)])
        rng.shuffle(records)
        tests.append([file,records,expected])
        if kind == 'feature':
            tests.append(['report.sql',expected,[[combine([m for _,m in expected])]]])
    return spec+'\nCurrent files: '+str(start), answer, start, tests
