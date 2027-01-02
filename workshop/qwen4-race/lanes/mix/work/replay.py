# Offline timing only; copies of simulator sources in work/tmp/diag, never installed.
import glob,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'tmp','diag'))
import card
for p in sorted(glob.glob(sys.argv[1]+'/*.trc')):
    try: r=card.Stored(p)
    except ValueError:
        print('incomplete trace',os.path.basename(p),flush=True)
        continue
    for key in ['original','release_on_exit']:
        if key=='original':os.environ['MIX_ORIGINAL']='1'
        else:os.environ.pop('MIX_ORIGINAL',None)
        print(os.path.basename(p),key,flush=True)
        print('us %.3f'%r.play([{}])[0]['us'],flush=True)
