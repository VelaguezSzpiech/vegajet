#!/usr/bin/env python3
"""Copy the changelog to ~/local-ai/docs/system and reference it from the other docs and agent context."""
import shutil
D = '$HOME/Downloads/'; L = '$HOME/local-ai/docs/system/'
shutil.copy(D + 'mi50-changelog-and-findings-2026-11-26.md', L)
ref = 'Changelog and findings (every change, in order, with rollback): `mi50-changelog-and-findings-2026-11-26.md`.'
for name in ('workstation-mi50-system-setup.md', 'vegajet-status-2026-11-26.md'):
    for base in (D, L):
        p = base + name; s = open(p).read()
        if 'mi50-changelog-and-findings' not in s:
            lines = s.split('\n')
            i = next(k for k, l in enumerate(lines) if l.startswith('Companion document') or l.startswith('Hardware/firmware/OS setup'))
            lines.insert(i + 1, ref)
            s = '\n'.join(lines)
        s = s.replace('still to do: apply', 'still to do (prepared, not applied — see changelog §C): apply')
        open(p, 'w').write(s)
for p, old, new in [
    ('$HOME/.omp/agent/AGENTS.md',
     '- Full reference: `~/local-ai/docs/system/workstation-mi50-system-setup.md`',
     '- Full reference: `~/local-ai/docs/system/mi50-changelog-and-findings-2026-11-26.md` (changelog, findings, rollback, artifact index), `~/local-ai/docs/system/workstation-mi50-system-setup.md`'),
    ('$HOME/.omp/agent/rules/pc-operations.md',
     'Full reference: `~/local-ai/docs/system/workstation-mi50-system-setup.md`',
     'Full reference: `~/local-ai/docs/system/mi50-changelog-and-findings-2026-11-26.md` (changelog, findings, rollback), `~/local-ai/docs/system/workstation-mi50-system-setup.md`'),
]:
    s = open(p).read()
    if 'mi50-changelog-and-findings' not in s:
        assert old in s, p
        open(p, 'w').write(s.replace(old, new, 1))
print('ok')
