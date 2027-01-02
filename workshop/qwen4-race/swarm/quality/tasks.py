#!/usr/bin/env python3
"""tasks.py write FILE | score OUTFILE: 24 small programs (run against tests, no network, no files) and 6 calculations, answered freely at 118K."""
import sys,re,subprocess,json,concurrent.futures as cf
C=[
("merge_intervals(xs): list of [start,end] pairs, any order; merge overlapping or touching ones and return them sorted as lists","merge_intervals([[5,7],[1,3],[3,4],[10,11],[6,9]])==[[1,4],[5,9],[10,11]] and merge_intervals([])==[]"),
("roman(n): integer 1..3999 to a Roman numeral string","[roman(x) for x in (4,9,1994,3999,48)]==['IV','IX','MCMXCIV','MMMCMXCIX','XLVIII']"),
("eval_rpn(tokens): evaluate a list of strings in reverse Polish notation with + - * / on integers, division truncates toward zero","eval_rpn(['4','13','5','/','+'])==6 and eval_rpn(['7','-3','/'])==-2 and eval_rpn(['2','1','+','3','*'])==9"),
("lcs(a,b): length of the longest common subsequence of two strings","lcs('abcbdab','bdcaba')==4 and lcs('','x')==0 and lcs('aaaa','aa')==2"),
("topo(n, edges): order of nodes 0..n-1 in which u comes before v for every edge (u,v), always taking the smallest available node; return None if there is a cycle","topo(4,[(3,1),(1,0),(2,0)])==[2,3,1,0] and topo(2,[(0,1),(1,0)]) is None and topo(3,[])==[0,1,2]"),
("spiral(m): elements of a matrix (list of rows) in clockwise spiral order from the top left","spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5] and spiral([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3] and spiral([[1,2,3]])==[1,2,3]"),
("parse_duration(s): text like '1h30m5s' (any subset of h, m, s in that order) to seconds, ValueError for anything else including the empty string","parse_duration('1h30m5s')==5405 and parse_duration('45m')==2700 and all(bad(parse_duration,x) for x in ('','5','3s1h','1x'))"),
("edit_distance(a,b): Levenshtein distance","edit_distance('kitten','sitting')==3 and edit_distance('','abc')==3 and edit_distance('flaw','lawn')==2"),
("kth_smallest_pair(a,b,k): k-th smallest sum (k starts at 1) of one element from sorted list a and one from sorted list b","kth_smallest_pair([1,7,11],[2,4,6],3)==7 and kth_smallest_pair([1,1,2],[1,2,3],4)==3"),
("balanced(s): True if the brackets ()[]{} in s match, all other characters are ignored","balanced('a(b[c]{d})') and not balanced('(]') and not balanced('((') and balanced('')"),
("flatten(d): nested dict to a flat dict with keys joined by '.', empty dicts are kept as values","flatten({'a':{'b':1,'c':{'d':2}},'e':{}})=={'a.b':1,'a.c.d':2,'e':{}}"),
("coins(amount, values): smallest number of coins that give amount, -1 if impossible","coins(11,[1,2,5])==3 and coins(3,[2])==-1 and coins(0,[7])==0 and coins(6,[1,3,4])==2"),
("rle(s) and unrle(s): run-length encoding, count before each character, count always written, and its inverse","rle('aaabcc')=='3a1b2c' and unrle('12x1y')=='x'*12+'y' and unrle(rle('zzq'))=='zzq'"),
("islands(g): number of 4-connected groups of 1 in a matrix of 0 and 1, the input must not be changed","(lambda g:(islands(g),g))([[1,1,0],[0,0,1],[1,0,1]])==(3,[[1,1,0],[0,0,1],[1,0,1]])"),
("next_perm(a): the next permutation in lexicographic order as a new list, the smallest one after the largest","next_perm([1,3,2])==[2,1,3] and next_perm([3,2,1])==[1,2,3] and next_perm([1,1,5])==[1,5,1]"),
("class LRU with __init__(cap), get(key) (None if missing) and put(key,value): least recently used cache, get and put count as use","(lambda c:[c.put(1,1),c.put(2,2),c.get(1),c.put(3,3),c.get(2),c.get(1),c.get(3)])(LRU(2))==[None,None,1,None,None,1,3]"),
("window_max(a,k): maximum of every window of k neighbours, in linear time","window_max([1,3,-1,-3,5,3,6,7],3)==[3,3,5,5,6,7] and window_max([9],1)==[9]"),
("dijkstra(g,s): g maps node to {neighbour: weight}; dict of the shortest distances of all reachable nodes","dijkstra({'a':{'b':7,'c':2},'c':{'b':3},'b':{},'d':{'a':1}},'a')=={'a':0,'b':5,'c':2}"),
("wrap(text,width): greedy word wrap to a list of lines, words longer than width are cut into pieces of width","wrap('the quick brown fox',10)==['the quick','brown fox'] and wrap('abcdefgh ij',3)==['abc','def','gh','ij']"),
("base_convert(s,a,b): number text s in base a to base b (2..36), lower case, may start with '-'","base_convert('ff',16,2)=='11111111' and base_convert('-z',36,10)=='-35' and base_convert('0',10,7)=='0'"),
("median_stream(xs): list of the medians after each element, as float","median_stream([5,2,8,1])==[5.0,3.5,5.0,3.5]"),
("tool_call(s): s contains one JSON object between <tool_call> and </tool_call>; return (name, arguments) from its keys 'name' and 'arguments', None if the tags are missing or the JSON is invalid","tool_call('x <tool_call>\\n{\"name\":\"ls\",\"arguments\":{\"p\":\"/a\"}}</tool_call> y')==('ls',{'p':'/a'}) and tool_call('none') is None and tool_call('<tool_call>{</tool_call>') is None"),
("queens(n): number of ways to place n queens so that none attack each other","[queens(i) for i in (1,2,4,6,8)]==[1,0,2,4,92]"),
("glob_match(p,s): whole string match, '?' is one character, '*' any number of characters","glob_match('a*c?','abbcd') and not glob_match('a*c?','abc') and glob_match('*','') and glob_match('*a*b','xayazb') and not glob_match('a','ab')"),
]
Q=[("A tank holds 840 litres. Pump A fills it in 6 hours, pump B in 4 hours, and a leak empties a full tank in 12 hours. All three run together from empty. How many minutes until it is full?","180"),
("A train leaves at 09:40 at 80 km/h, a second one follows on the same track at 10:25 at 110 km/h. How many kilometres from the start does the second one catch up?","220"),
("How many integers from 1 to 1000 are divisible by 3 or 5 but not by 15?","401"),
("A price is raised by 20 %, then lowered by 25 %, then raised by 10 %. The final price is 247.50. What was the original price?","250"),
("Three boxes hold 96 balls in all. The second has twice as many as the first, the third has 16 more than the second. How many are in the third?","48"),
("What is the last digit of 7^222 + 3^333 ?","2")]
def tasks(): return ["Forget the material. Write Python: "+c+". Only the code in one ```python block, standard library, no explanation, no examples." for c,_ in C]+["Forget the material. Solve step by step, briefly, and end with a line 'ANSWER: number'. "+q for q,_ in Q]
def run(code,test):
    prog=code+"\ndef bad(f,x):\n    try: f(x)\n    except ValueError: return True\n    return False\nassert "+test+"\nprint('ALLGOOD')\n"
    try: r=subprocess.run(["bwrap","--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--symlink","usr/bin","/bin","--proc","/proc","--dev","/dev","--tmpfs","/tmp","--unshare-all","--die-with-parent","--clearenv","/usr/bin/python3","-I","-"],input=prog,capture_output=True,text=True,timeout=10)
    except subprocess.TimeoutExpired: return False
    return "ALLGOOD" in r.stdout
def score(text,i):
    if i>=len(C):
        m=re.findall(r"ANSWER:\W*([\d.,]+)",text); return bool(m) and float(m[-1].replace(',','').rstrip('.') or -1)==float(Q[i-len(C)][1])
    m=re.search(r"```(?:python)?\n(.*?)(```|$)",text,re.S); return run(m[1] if m else text,C[i][1])
if sys.argv[1]=="write": open(sys.argv[2],"w").write("\n===\n".join(tasks()))
elif sys.argv[1]=="score":
    rows=[json.loads(l) for l in open(sys.argv[2],errors="replace")]
    with cf.ThreadPoolExecutor(12) as ex: good=list(ex.map(lambda r:score(r["text"],r["task"]),rows))
    modes={}
    for r,g in zip(rows,good): modes.setdefault(r["mode"],{})[r["task"]]=g
    for m,d in modes.items(): print(f"TASKS programs {sum(d[i] for i in d if i<len(C))}/{len(C)} calculations {sum(d[i] for i in d if i>=len(C))}/{len(Q)} failed {[i for i in sorted(d) if not d[i]]} | {m}")
