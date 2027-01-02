exec(open('../packed/prompts.py').read().split('paths=')[0])
s=json.loads(Path('../wave/fixture.json').read_text())[0]
a=ids(s)
with open('../packed/one/recall.bin','wb') as f:
 for i in range(10):
    q=s.rsplit('natural prose',1)[0]+'natural prose. Override that last style instruction. Answer with only three values, separated by spaces. What is AGENT_ID on the first Environment line? What two hex codes immediately follow m6_w4a8 in the final table?'
    b=ids(q) if i==0 else b
    assert b[:249984]==a[:249984]
    array.array('i',[len(b)-249984,*b[249984:]]).tofile(f)
print(len(b))
