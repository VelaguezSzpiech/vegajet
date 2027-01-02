import gzip, re, struct, sys, hashlib
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/main/src/tools')
from ram_t1_compare import export
ROOT=Path('/srv/dev/projects/ds41-iq1m')
OUT=ROOT/'dsdense/work/qual6/in'
tok=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json')
ENG=Path('$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214')
N=800
def enc(text):
    ids=tok.encode(text,add_special_tokens=False).ids
    if len(ids)<N: raise SystemExit(f'short text {len(ids)}')
    return ids[:N]
def write_in(name, ids):
    p=OUT/(name+'.in')
    if p.exists(): print('exists',name); return
    print('export',name,len(ids),flush=True)
    export(p,ENG,ids)
    print(' done',p.stat().st_size,flush=True)
def read_in(p):
    b=p.read_bytes(); magic,n=struct.unpack_from('<II',b,0)
    assert magic==0x31415456
    ids=list(struct.unpack_from('<%di'%n,b,8))
    rows=b[8+4*n:]
    assert len(rows)==n*2*6144*4
    return magic,n,ids,rows
# code: reuse existing fit-code input, first 800 tokens and exact matching engram rows
m,n,ids,rows=read_in(ROOT/'main/work/t26/in26/fit-code.in')
assert n>=N
p=OUT/'code.in'; p.write_bytes(struct.pack('<II',m,N)+struct.pack('<%di'%N,*ids[:N])+rows[:N*2*6144*4])
print('code from fit-code first',N)
# prose: English technical docs from strata source and licenses
base=Path('$HOME/src/strata-0.2.12')
parts=[]
for f in ['README.md','CONTRIBUTING.md','docs/README.md']:
 q=base/f
 if q.exists(): parts.append(q.read_text(errors='replace'))
for f in ['/usr/share/common-licenses/GPL-3','/usr/share/common-licenses/Apache-2.0','/usr/share/man/man1/bash.1.gz','/usr/share/man/man1/git.1.gz']:
 q=Path(f)
 if q.exists(): parts.append(gzip.open(q).read().decode('utf-8','replace') if q.suffix=='.gz' else q.read_text(errors='replace'))
s='\n\n'.join(parts); k=len(s)//3; prose=enc(s[k:k+N*8])
write_in('prose',prose)
# German: German man pages and GnuPG help
parts=[]
for f in ['apropos.1.gz','man.1.gz','whatis.1.gz','mandb.8.gz','ls.1.gz','find.1.gz','grep.1.gz']:
 q=Path('/usr/share/man/de/man1')/f
 if q.exists(): parts.append(gzip.open(q).read().decode('utf-8','replace'))
for f in ['/usr/share/gnupg/help.de.txt']:
 q=Path(f)
 if q.exists(): parts.append(q.read_text(errors='replace'))
s='\n\n'.join(parts); k=len(s)//3; de=enc(s[k:k+N*8])
write_in('german',de)
# maths corpus: mathematics worked examples (written here, local)
math=r'''Mathematics worked examples.
Problem 1. Compute the derivative of f(x) = x^3 sin(x) + ln(x^2 + 1). By the product and chain rules,
f'(x) = 3 x^2 sin(x) + x^3 cos(x) + 2x/(x^2+1).
Problem 2. Evaluate the integral from 0 to 1 of (3x^2 + 2x + 1) dx.
An antiderivative is x^3 + x^2 + x, so the value is 1 + 1 + 1 = 3.
Problem 3. Solve the linear system 2x + y - z = 5, x - y + 2z = 1, 3x + 2y + z = 8.
Eliminating z yields 5x + y = 11 and 5x + 3y = 15, hence 2y = 4, y = 2, x = 9/5, and z = 8/5.
Check: 2(9/5)+2-8/5 = 5 and 3(9/5)+4+8/5 = 27/5+28/5 = 11? Verify carefully.
Problem 4. Find the eigenvalues of A = [[4,1],[2,3]]. The characteristic polynomial is
det(A - lambda I) = (4-lambda)(3-lambda) - 2 = lambda^2 - 7 lambda + 10 = (lambda-5)(lambda-2).
The eigenvalues are 5 and 2 with eigenvectors (1,1) and (1,-2), respectively.
Problem 5. A fair die is rolled twice. What is the probability that the sum is 8?
There are 36 equally likely ordered pairs; favorable pairs are (2,6),(3,5),(4,4),(5,3),(6,2), five outcomes,
so the probability is 5/36 = 0.138888...
Problem 6. Compute the sum of the geometric series 1 + 1/2 + 1/4 + 1/8 + ... .
The ratio is r = 1/2, so the sum is 1/(1-r) = 2.
Problem 7. Prove by induction that 1+2+...+n = n(n+1)/2.
Base case n=1: 1 = 1*2/2. If true for n, then adding n+1 gives n(n+1)/2 + (n+1) = (n+1)(n+2)/2.
Problem 8. Maximize x y subject to x + y = 10 and x,y >= 0. Substituting y=10-x gives f(x)=x(10-x)=10x-x^2.
The derivative is 10-2x=0, x=5, y=5, and f=25. The second derivative is negative, so this is a maximum.
Problem 9. Compute the Taylor series of e^x around 0: sum_{k>=0} x^k/k! = 1 + x + x^2/2 + x^3/6 + ...
Problem 10. If A and B are independent events with P(A)=1/3 and P(B)=1/4, then
P(A and B)=1/12 and P(A or B)=1/3+1/4-1/12=1/2.
Problem 11. Solve dy/dx = 2y with y(0)=3. Separation of variables gives dy/y = 2 dx,
ln|y| = 2x + C, so y = 3 e^{2x}.
Problem 12. Compute the determinant of the 3x3 matrix [[1,2,3],[0,1,4],[5,6,0]].
Expanding along the first column: 1*(1*0-4*6) - 0 + 5*(2*4-3*1) = -24 + 5*5 = 1.
Problem 13. Find the limit as x tends to infinity of (3x^2 + 2x + 1)/(5x^2 - x + 4).
Divide numerator and denominator by x^2: the limit is 3/5.
Problem 14. The binomial coefficient C(10,3) equals 10*9*8/(3*2*1) = 120.
Problem 15. The variance of a Bernoulli random variable with parameter p is p(1-p), and its mean is p.
Problem 16. On the interval [0, pi/2], sin(x) is increasing from 0 to 1 and cos(x) is decreasing from 1 to 0.
Problem 17. The dot product of u=(2,-1,3) and v=(4,5,-2) is 8 - 5 - 6 = -3.
The cross product u x v equals (-13, 16, 14). Check: 2*5 - 3*(-1)=13.
Problem 18. Solve the quadratic equation x^2 - 6x + 5 = 0: (x-1)(x-5)=0, so x=1 or x=5.
Problem 19. The area of a circle of radius r is pi r^2 and its circumference is 2 pi r.
Problem 20. For a normal distribution with mean mu and variance sigma^2, the density is
(1/(sigma sqrt(2 pi))) exp(-(x-mu)^2/(2 sigma^2)).'''
write_in('maths',enc(math))
# thinking: chain-of-thought reasoning style text
think=r'''Let me think through this problem step by step carefully.
First, I need to identify what is being asked and what information is given. The question asks for the total number of ways to arrange a small set of objects under a restriction. I should not jump to an answer; I will list the cases and check each one.
Step 1: understand the structure. There are three positions and three distinct objects. Without restrictions there are 3! = 6 arrangements.
Step 2: apply the restriction. Suppose object A cannot be in the first position. If A is in the first position, the remaining two objects can be arranged in 2! = 2 ways. Therefore the valid count is 6 - 2 = 4.
Step 3: verify by enumeration. The arrangements are B A C, B C A, C A B, and C B A. Yes, all four place A away from the first position, and no other arrangement works.
Wait, let me double-check whether the restriction says first or last. The condition is only about the first position, so the last position is unrestricted. Good. If it had said neither first nor last, I would subtract two cases separately and add back the overlap.
Therefore the answer is four.
Next, consider a second question: find the smallest positive integer divisible by 3, 4, and 5. One approach is to list multiples, but that is slow. Better: since the numbers are pairwise coprime, the least common multiple is simply 3 * 4 * 5 = 60. Let me check divisibility: 60/3=20, 60/4=15, 60/5=12. None of 30, 40, 50 works for all three, because 40 is not divisible by 3, 30 is not divisible by 4, and 50 is not divisible by 3. So 60 is minimal.
Hmm, could there be a smaller positive integer? Multiples of 5 below 60 are 5,10,15,20,25,30,35,40,45,50,55. Multiples of 4 among these are20,40; 20 is not divisible by 3, 40 is not divisible by 3. So indeed 60.
Now let's examine whether the reasoning generalizes. The key idea is to decompose the problem into independent constraints, test boundary cases, and verify the proposed answer against the original condition. This is often more reliable than guessing.
Another example: a train travels 120 km at 60 km/h and then 120 km at 80 km/h. What is the average speed? A common mistake is to average 60 and 80 to get 70. Instead, compute time: first leg 120/60 = 2 hours, second leg 120/80 = 1.5 hours, total distance 240 km, total time 3.5 hours, so average speed is 240/3.5 = 480/7 ≈ 68.57 km/h. Why is it less than 70? Because more time is spent at the slower speed. That makes sense.
I should check the arithmetic again: 3.5 = 7/2, and 240 divided by 7/2 equals 240*2/7 = 480/7 = 68.5714. Correct.
So the method is: convert rates into times, add carefully, and only then divide. Avoid shortcuts that treat unequal time intervals as if they were equal.
Let me summarize the general strategy. First, restate the problem in my own words. Second, choose a representation that makes the constraints explicit. Third, compute each case systematically and avoid double counting. Fourth, verify the result by a different route when possible. Fifth, write the final answer clearly and mention any assumptions.
I will keep this reasoning in mind when solving later parts.'''
write_in('thinking',enc(think))
# tool calls: structured API/function call transcripts
tools=r'''[{"type":"function","function":{"name":"search_notes","description":"Search local study notes for a topic and return matching passages.","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}},{"type":"function","function":{"name":"read_file","description":"Read a UTF-8 file from the workspace.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},{"type":"function","function":{"name":"run_tests","description":"Run the unit test suite and return pass or fail counts.","parameters":{"type":"object","properties":{"pattern":{"type":"string"}}}}}]
USER: Please look up the notes about gradient checkpointing, read the configuration file, and run the math tests.
ASSISTANT: <tool_call>{"name":"search_notes","arguments":{"query":"gradient checkpointing","limit":5}}</tool_call>
TOOL: {"matches":[{"path":"notes/transformers.md","score":0.91,"snippet":"Gradient checkpointing trades extra compute for lower activation memory by recomputing selected blocks during the backward pass."},{"path":"notes/memory.md","score":0.88,"snippet":"Store only block boundaries and recompute attention and feed-forward activations inside each block."}]}
ASSISTANT: I found two relevant notes. Next I will read the workspace configuration before running any tests.
ASSISTANT: <tool_call>{"name":"read_file","arguments":{"path":"config/training.json"}}</tool_call>
TOOL: {"path":"config/training.json","content":{"batch_size":8,"gradient_checkpointing":true,"sequence_length":2048,"optimizer":"adamw","learning_rate":0.0001}}
ASSISTANT: The configuration confirms gradient checkpointing is enabled with sequence length 2048. Now let me run the targeted tests.
ASSISTANT: <tool_call>{"name":"run_tests","arguments":{"pattern":"math"}}</tool_call>
TOOL: {"status":"passed","passed":42,"failed":0,"skipped":1,"duration_ms":1830}
ASSISTANT: All math tests passed: 42 passed, 0 failed, 1 skipped.
USER: Now search for the distributed optimizer notes and summarize them.
ASSISTANT: <tool_call>{"name":"search_notes","arguments":{"query":"distributed optimizer sharded state"}}</tool_call>
TOOL: {"matches":[{"path":"notes/optimizer.md","score":0.95,"snippet":"Sharded optimizer state partitions moments across ranks and gathers updated parameters after the local step."}]}
ASSISTANT: <tool_call>{"name":"read_file","arguments":{"path":"notes/optimizer.md"}}</tool_call>
TOOL: {"path":"notes/optimizer.md","content":"Sharded optimizer state partitions moments across ranks. Each rank updates its shard, then all ranks gather the updated parameters before the next forward pass. Checkpointing must save both the local shard metadata and the global parameter layout."}
ASSISTANT: The note says optimizer moments are partitioned across ranks and a gather follows each local update. Checkpoints need the shard metadata and global layout. I will run the optimizer tests as a final check.
ASSISTANT: <tool_call>{"name":"run_tests","arguments":{"pattern":"optimizer"}}</tool_call>
TOOL: {"status":"passed","passed":17,"failed":0,"skipped":0,"duration_ms":920}
ASSISTANT: Optimizer tests passed (17 passed, 0 failed). Summary: sharded moments, local updates, parameter gather, and checkpoint metadata must be preserved.\nUSER: Also check the evaluation harness and report the configuration path.\nASSISTANT: <tool_call>{"name":"run_tests","arguments":{"pattern":"eval"}}</tool_call>\nTOOL: {"status":"passed","passed":23,"failed":0,"skipped":2,"duration_ms":1104}\nASSISTANT: Evaluation tests passed with 23 passed and 2 skipped. The harness configuration lives at config/training.json and enables checkpointing for all blocks.'''
write_in('tool-calls',enc(tools))
# manifest
for n in ['code','prose','german','maths','thinking','tool-calls']:
 p=OUT/(n+'.in'); print(n,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()[:16])
