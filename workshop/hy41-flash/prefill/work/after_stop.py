#!/usr/bin/env python3
"""after_stop.py TEXT RC LOG OUT   what may follow after a part of the verdict series ended with an exit code that is no verdict? Prints one line KIND: reason. The chain stops in EVERY case and clears nothing; exit code 0 only says that the coordinator may look, clear NO-CARDS and start the chain again.
 final   the log already holds a finished FAIL of this text (verdict or layer check on the cards), or a mistake of the program: nothing is repeated
 heat    stopped by the temperature guard, RAS unchanged, no fault: the chain can be started again, finished decodings are kept
 lost    connection to the queue lost during the run, RAS unchanged, no fault: the chain can be started again
 closed  the queue was closed before the start, no card was used: the chain can be started again
 stop    everything else, a cancelled job as well (somebody wanted that): the coordinator decides"""
import re, sys
def kind(text, rc, log, out):
    t = re.escape(text)
    if re.search(r'^JUDGE %s way full64 rows 64: FAIL' % t, log, re.M) or re.search(r'^LOCAL %s rows 64(?: with planted errors)?: FAIL' % t, log, re.M): return 'final', 'a finished FAIL stands in the log'
    if re.search(r'PROGRAM ERROR|^FATAL|DIFFERS', log, re.M): return 'stop', 'the program reported a mistake'
    if re.search(r'page fault|completion failed|GPU reset|not drained|^memguard:', log, re.M) or 'CRASH GUARD' in out: return 'stop', 'fault of a card or not enough memory'
    if re.search(r'^gpuq: closed', log, re.M) and not re.search(r'^(?!gpuq: ).+', log, re.M): return 'closed', re.search(r'^gpuq: closed.*', log, re.M)[0]
    if not re.search(r'^RAS unchanged$', out, re.M): return 'stop', 'RAS not shown unchanged'
    if re.search(r'^gpuq: cancelled', log, re.M): return 'stop', 'job was cancelled by somebody'
    if re.search(r'^gpuq: disconnected', log, re.M) and re.search(r'^loaded .* GiB', log, re.M): return 'lost', 'connection to the queue lost during the run'
    if rc == 75 and re.search(r'^STOPPED at junction temperature', log, re.M): return 'heat', re.search(r'^STOPPED at.*', log, re.M)[0]
    return 'stop', 'cause not known, rc %d' % rc
if __name__ == '__main__':
    k, why = kind(sys.argv[1], int(sys.argv[2]), open(sys.argv[3], errors='replace').read(), open(sys.argv[4], errors='replace').read()); print(k + ': ' + why); sys.exit(0 if k in ('heat', 'lost', 'closed') else 1)
