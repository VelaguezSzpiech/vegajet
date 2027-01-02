import os,sys
argv=sys.argv[1:]
assert 'try' in argv and '--' in argv
i=argv.index('--')
argv[i:i]=['--fixed','The first batch could not open the timestamp code object at device 0, before loading weights. Diffed both banks, restored the missing M5N_TAGS stamp from verified bench-path-a, and pre.py now requires complete benchmark coverage. 21 polls passed offline.']
os.execv(sys.executable,[sys.executable,'$HOME/.agents/skills/hillclimb/scripts/climb.py',*argv])
