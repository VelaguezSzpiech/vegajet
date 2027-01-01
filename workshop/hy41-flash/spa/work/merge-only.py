# Export the already committed A-06 changes without including the earlier,
# unpromoted A-03/04/05 experiments. Alternate index, no working-tree edits.
import os,subprocess,pathlib
root=pathlib.Path('/srv/dev-bulk/builds/hy41/s1227b/spa/merge-only')
root.mkdir(exist_ok=True)
os.environ['GIT_INDEX_FILE']=str(root/'index')
def git(*args,data=None):return subprocess.check_output(['git',*args],input=data)
def rev(*args):return git(*args).decode().strip()
parent='c4e4bdb3'; src='061bbe5f'; base='398ba277'
partial=rev('merge-tree','--write-tree','--merge-base='+base,'-Xours',parent,src)
git('read-tree',partial)
# Resolve three context-only conflicts by transferring the exact added lines
# using the next unchanged line as anchor. All resulting files audited below.
for file,anchors in [('core/hy41_far_step.hpp',['// Every place the launches']),('core/hy41_rows_step.hpp',['        const bool order = o.serial']),('core/hy41_rows_patch.hpp',['            if (moving[a.site])','            } else if (m.kind == kWhole)'])]:
 lines=git('show',partial+':'+file).decode().splitlines(True)
 original=git('show',src+':'+file).decode().splitlines(True)
 old=git('show',base+':'+file).decode().splitlines(True)
 if 'rows_patch' in file:
  a=next(j for j,x in enumerate(lines) if 'enum Kind :' in x)
  lines[a]=lines[a].replace('kDirect };','kDirect, kMerges };')
 for anchor in anchors:
  idx,=[i for i,x in enumerate(original) if x.startswith(anchor)]
  oldidx=old.index(original[idx]); target=lines.index(original[idx]); start=idx-([15,3,3,2][['// Every place the launches','        const bool order = o.serial','            if (moving[a.site])','            } else if (m.kind == kWhole)'].index(anchor)])
  assert original[start-3:start]==old[oldidx-3:oldidx]
  lines[target:target]=original[start:idx]
 h=git('hash-object','-w','--stdin',data=''.join(lines).encode()).decode().strip()
 git('update-index','--cacheinfo','100644',h,file)
tree=rev('write-tree'); print('tree',tree)
stat=rev('diff','--shortstat',parent,tree);print(stat)
assert stat==rev('diff','--shortstat',base,src)
assert 'screen_rows' not in rev('diff',parent,tree)
commit=rev('commit-tree',tree,'-p',parent,'-m','Hy41: A-06 stable batched merge only, backport 061bbe5f on direct4 without deep screen')
print('commit',commit)
(root/'COMMIT').write_text(commit+'\n')
(root/'A-06-only.patch').write_bytes(git('format-patch','-1','--stdout',commit))
print('D base compatibility',rev('merge-tree','--write-tree','--merge-base='+parent,'42cdac42',commit))
