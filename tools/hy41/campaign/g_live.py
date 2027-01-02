#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the historical session protocol on a sealed G checkpoint build."""
import os
import sys
from live import HERE, options, initialize, PROJECT, BUILD, require
sys.path.insert(0,str(HERE.parent/'determinism'/'g'))
from driver import run_turns, SECTIONS

def main():
    parser=options(SECTIONS)
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--drafts',action='store_true')
    a=parser.parse_args()
    require(a.pin=='450d8467ab654dab0cd4036dbc069bc71e92c27ac45000f172cf27c4d8a28fbe',
            'G requires the paired supervisor and reviewed RAS observer')
    require(a.trace==2 and a.reset and not a.overlay and not a.prefix_ram,'G requires stock detail2 reset')
    require(a.ctx in (262144,1048576),'invalid G context')
    require(not (a.reverse and a.stage=='probe'),'invalid G order')
    require((BUILD/'g-ram').read_text().strip()=='1','missing G runtime')
    a.g_replay=True
    a.sources=[HERE/'g_live.py',HERE.parent/'determinism'/'g'/'driver.py',HERE.parent/'determinism'/'g'/'turns.py']
    c=initialize(a)
    with c.opened():
        run_turns(c,PROJECT,BUILD,section=a.stage,drafts=a.drafts,reverse=a.reverse)
    return 0 if c.report['status']=='COLLECTED' else 1

if __name__=='__main__':
    os.umask(0o077)
    sys.exit(main())
