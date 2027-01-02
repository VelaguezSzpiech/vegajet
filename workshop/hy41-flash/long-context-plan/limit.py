import urllib.request,urllib.error,sys
port,c=map(int,sys.argv[1:])
for n in [c,c+1]:
    try:
        req=urllib.request.Request('http://127.0.0.1:%s/v1/completions'%port,b'{"max_tokens":1,"prompt":['+b'1,'*(n-1)+b'1]}',{'Content-Type':'application/json'})
        urllib.request.urlopen(req,timeout=10)
        raise AssertionError('accepted overflow')
    except urllib.error.HTTPError as e:
        msg=e.read().decode()
        print(n,e.code,msg)
        assert e.code==400 and str(c) in msg and str(n) in msg
