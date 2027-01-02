"""dry1.py IQ : dry runs of the stack default. No card."""
import sys,re; iq=sys.argv[1]; sys.argv=['x',iq]; exec(open('/srv/dev/projects/ds41-iq1m/clrace3/work/stack/dry.py').read().split("if __name__")[0])
N=dict(VJ_IQ_CACHE_SLOTS=None,VJ_IQ_CACHE_SPLIT=None,VJ_IQ_DENSE_P8=None); Z='64:2498560'; bad=0
def t(name,rc,want,**ch):
    global bad
    r,s=run('spec',name,**{**N,**ch}); l=[x for x in s.split('\n') if x.startswith('SPEC STACK')]; ok=r==rc and re.search(want,s) is not None; bad+=not ok; print('   ','PASS' if ok else 'FAIL',(l or re.findall('refused.*',s) or [''])[0][:420])
t('nothing named',0,r'STACK slots per card 188: 64 of .*124 of 2498560.*default, two sizes default.*p8 \(default\)')
t('all three named',0,r'cache_slots=188',VJ_IQ_CACHE_SLOTS='auto',VJ_IQ_CACHE_SPLIT=Z,VJ_IQ_DENSE_P8='1')
t('off',0,r'STACK slots per card 36: .*normal \(not set, VJ_SPEC_STACK=off\)',VJ_SPEC_STACK='off')
t('36 named',0,r'STACK slots per card 36: .*\(named\); dense matrices p8 \(default\)',VJ_IQ_CACHE_SLOTS='36')
t('normal matrices named',0,r'STACK slots per card 188: .*normal \(named\)',VJ_IQ_DENSE_P8='0')
t('in turn named',0,r'188: .*in turn \(named\)',VJ_IQ_DENSE_P8='3')
t('no draft model',0,r'STACK slots per card 36: .*not set, no draft model.*normal',VJ_SPEC_DRAFT='none',VJ_SPEC_DRAFT_BYTES=None)
t('no draft size',2,r'refused.*VJ_SPEC_STACK=off',VJ_SPEC_DRAFT_BYTES=None)
t('no card limit',1,r'refused.*VJ_IQ_CARD_LIMIT_GIB=31.5',VJ_IQ_CARD_LIMIT_GIB=None)
t('no card limit, off (as before: refused)',1,r'refused.*does not fit beside the experts',VJ_IQ_CARD_LIMIT_GIB=None,VJ_SPEC_STACK='off')
t('misspelled',2,r'refused.*VJ_SPEC_STACK=on is unknown',VJ_SPEC_STACK='on')
r,s=run('chat','nothing named',**N); bad+=r!=0 or 'STACK' in s; print('BAD' if bad else 'ALL PASS',bad)
