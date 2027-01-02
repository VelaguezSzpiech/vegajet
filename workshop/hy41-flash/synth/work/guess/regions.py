#!/usr/bin/env python3
"""Which bytes of the Engram table do the 16 columns of layer 1 use? Reads metadata of part 1 only."""
import sys; sys.path[:0] = ['/srv/dev/projects/hy41-flash/ref/src/tools']
import hy41_engram; print([x for x in dir(hy41_engram) if not x.startswith('_')])
