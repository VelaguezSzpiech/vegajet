# (name, prompt, check). Code: check is a Python test run in a sandbox. Maths: the final number.
PY=' Answer with one Python code block and nothing else.'
M=' Think in a few short steps, then end with a line "Answer: N" where N is the number.'
P=[
('c01','Write a Python function merge(a) that takes a list of [start, end] intervals and returns the merged intervals sorted by start. Touching intervals such as [1,2] and [2,3] are merged.'+PY,'assert merge([[5,6],[1,2],[2,3]])==[[1,3],[5,6]]; assert merge([])==[]; assert merge([[1,9],[2,3]])==[[1,9]]'),
('c02','Write a Python function roman(n) that converts an integer from 1 to 3999 to a Roman numeral.'+PY,'assert roman(1994)=="MCMXCIV"; assert roman(3999)=="MMMCMXCIX"; assert roman(4)=="IV"'),
('c03','Write a Python function lis(a) that returns the length of the longest strictly increasing subsequence in O(n log n).'+PY,'assert lis([10,9,2,5,3,7,101,18])==4; assert lis([])==0; assert lis([7,7,7])==1'),
('c04','Write a Python function calc(s) that evaluates an arithmetic expression string with +, -, *, /, parentheses, spaces and unary minus. Do not use eval. Division is float division.'+PY,'assert calc("2*(3+4)-5")==9; assert calc("-3 + 10/4")==-0.5; assert calc("-(2-5)*2")==6; assert calc("8/2/2")==2'),
('c05','Write a Python class LRU with __init__(self, cap), get(self, k) returning -1 when missing, and put(self, k, v). The least recently used key is evicted.'+PY,'c=LRU(2);c.put(1,1);c.put(2,2);assert c.get(1)==1;c.put(3,3);assert c.get(2)==-1;c.put(1,5);c.put(4,4);assert c.get(3)==-1;assert c.get(1)==5'),
('c06','Write a Python function dist(a, b) that returns the Levenshtein edit distance of two strings.'+PY,'assert dist("kitten","sitting")==3; assert dist("","abc")==3; assert dist("flaw","lawn")==2'),
('c07','Write a Python function topo(n, edges) that returns a topological order of nodes 0..n-1 for directed edges (u, v), meaning u comes before v, or None if there is a cycle. Among available nodes always take the smallest.'+PY,'assert topo(4,[(3,1),(1,0),(3,2)])==[3,1,0,2]; assert topo(2,[(0,1),(1,0)]) is None; assert topo(3,[])==[0,1,2]'),
('c08','Write a Python function rle(s) that run-length encodes a string as character followed by count, for example "aaab" gives "a3b1", and a function unrle(t) that reverses it. Counts may have several digits; the input contains only letters.'+PY,'assert rle("aaab")=="a3b1"; assert unrle(rle("z"*12+"ab"))=="z"*12+"ab"; assert rle("")=="" and unrle("")==""'),
('c09','Write a Python function queens(n) that returns the number of ways to place n non-attacking queens on an n x n board.'+PY,'assert queens(6)==4; assert queens(8)==92; assert queens(1)==1; assert queens(3)==0'),
('c10','Write a Python function window_max(a, k) that returns the maximum of every contiguous window of size k in O(n).'+PY,'assert window_max([1,3,-1,-3,5,3,6,7],3)==[3,3,5,5,6,7]; assert window_max([2],1)==[2]; assert window_max([4,3,2,1],2)==[4,3,2]'),
('m01','A shop sells pens in packs of 7 for 5 euros and single pens for 1 euro. What is the lowest price in euros for exactly 45 pens?'+M,33),
('m02','How many positive integers below 1000 are divisible by 6 or by 10 but not by both?'+M,199),
('m03','A tank fills through pipe A in 6 hours and through pipe B in 4 hours, and a drain empties a full tank in 12 hours. All three are open and the tank starts empty. After how many hours is it full?'+M,3),
('m04','What is the remainder when 7^100 is divided by 13?'+M,9),
('m05','A bag has 5 red and 3 blue balls. Two are drawn without replacement. The probability that they have different colours is p/q in lowest terms. What is p + q?'+M,43),
('m06','Anna is three times as old as Ben. In 12 years she will be twice as old as Ben. How old is Anna now?'+M,36),
('m07','How many different arrangements do the letters of the word BANANA have?'+M,60),
('m08','The sum of the first n odd numbers is 2025. What is n?'+M,45),
('m09','A train 180 metres long crosses a bridge 420 metres long in 24 seconds at constant speed. What is its speed in km/h?'+M,90),
('m10','How many trailing zeros does 125! have?'+M,31),
]
