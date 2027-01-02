from pathlib import Path
w=Path(__file__).absolute().parent
parts=['Scoreboard','Reasoning','goal-table','decision-notes','Installed','incident','boundaries','milestones']
text='\n\n'.join((w/(x+'.md')).read_text().strip()for x in parts)+'\n'
assert 'fast-turbo-max-concise' in text and 'swarm-turbo-max' in text
assert text.count('## Installed checks')==1
assert all(not line.endswith(' ')for line in text.splitlines())
(w/'FAST_RESULTS.md').write_text(text)
