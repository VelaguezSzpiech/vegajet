# SPDX-License-Identifier: AGPL-3.0-only
"""Recover complete service timing receipts from the native stdout channel."""
import re
from live import drain,require

_STAMP=re.compile(r'(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d (?=\{"prompt_tokens":)',re.ASCII)
_ENGRAM=re.compile(r'MEASURED ROWS @soon rows [1-4]: Engram rows looked up behind the release of '
                   r'layer 0 in [0-9]+\.[0-9] us \(median\), worst [0-9]+\.[0-9]')

def timing_records(text):
    """Keep inputs unchanged. A whole adapter line may split one native buffer."""
    records=[]
    phase='ready'
    lines=text.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('HY41V2 BEGIN '):
            require(phase=='ready','missing previous adapter receipt')
            phase='open'
        if line.startswith('HY41V2 END '):
            require(phase=='open','adapter end order')
            phase='sealed'
        if '"prompt_tokens"' not in line:continue
        stamps=list(_STAMP.finditer(line))
        require(phase=='sealed' and len(stamps)==line.count('"prompt_tokens"')==1,
                'ambiguous or out of order adapter timestamp')
        stamp=stamps[0]
        head=line[:stamp.start()]
        if head:
            require(i+1<len(lines) and bool(lines[i+1]) and
                    _ENGRAM.fullmatch(head+lines[i+1]),'unrecognized native line split')
        doc=line[stamp.end():]
        require(doc.endswith('}'),'incomplete adapter record')
        records.append((drain.strict_json(doc),bool(head)))
        phase='ready'
    require(phase=='ready' and records,'incomplete adapter stream')
    return records
