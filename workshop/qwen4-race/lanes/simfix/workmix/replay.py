import glob, os, sys
sim = os.path.abspath(sys.argv[1])
sys.path.insert(0, sim)
import card
for p in sorted(glob.glob(os.path.join(sys.argv[2], '*.trc'))):
    r = card.Stored(p)
    print(os.path.basename(p), '%.3f' % r.play([{}])[0]['us'], flush=True)
