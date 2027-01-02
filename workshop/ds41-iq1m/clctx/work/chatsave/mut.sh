#!/bin/bash
# mut.sh : each planted fault must make test_chat_save fail (it also asks the reader). Four at a time, own copies of the committed or changed source in chatsave/.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; X=$T/chatsave; W=/srv/dev/projects/ds41-iq1m/clctx/work/chatsave; R=tools/iq_chat_run.hpp; S=tools/iq_chat_save.hpp; mkdir -p /dev/shm/clctx; export TMPDIR=/dev/shm/clctx
one() { local M=$TMPDIR/mutsave_$1 r; rm -rf ${M:?}; mkdir $M; cp -r $X/{core,include,tools,tests,ops} $M/; cd $M; python3 - "$2" "$3" "$4" <<'P' || { echo "$1: NOT PLANTED"; rm -rf ${M:?}; return; }
import sys; f,a,b=sys.argv[1:]; s=open(f).read(); assert s.count(a)>=1; open(f,'w').write(s.replace(a,b,1))
P
bash $W/bt.sh test_chat_save $M mut_$1; if [ ! -x /dev/shm/clctx/mut_$1 ]; then echo "$1: DOES NOT COMPILE"; else r=$(timeout 170 setarch -R nice taskset -c 0-8,12-20 /dev/shm/clctx/mut_$1 2>&1 | grep -E "^FAIL|^PASS"); if grep -q '^PASS' <<<"$r"; then echo "$1: NOT CAUGHT"; else echo "$1: caught, $(grep -c ^FAIL <<<"$r") lines: $(head -1 <<<"$r" | cut -c1-90)"; fi; fi; rm -f /dev/shm/clctx/mut_$1; cd $T; rm -rf ${M:?}; }
n=0; go() { one "$@" & n=$((n+1)); [ $((n%4)) != 0 ] || wait; }
go taps $R 'x.rows=c->taps;' 'x.rows=c->taps; std::swap(x.rows[0],x.rows.back());'
go saved_taps $R 'words,last,why,&bytes' 'words,std::vector<RowLog::Row>(last.rbegin(),last.rend()),why,&bytes'
go open_word $R 'x.open.assign(c->words.begin()+long(s->pos),c->words.end());' 'x.open.clear();'
go val $S 'part2(k.val[i]);' 'part2(std::vector<float>(k.val[i].size()));'
go window $S 'for (const auto& w:k.window) part2(w);' 'for (unsigned l=0;l<40;l++) part2(k.window[l?l:1]);'
go piece_sum $S 'if (s!=x.sum)' 'if (false)'
go list_sum $S 'if (sum!=mix(0,in.data(),n-8))' 'if (false)'
go model $S 'if (head[1]!=mine().model)' 'if (false)'
go place $S 'if (head[2]!=mine().placement)' 'if (false)'
go other_rows $S '|| two[1]!=name' ''
go limit $S 'if (need>most)' 'if (false)'
go drive $S 'if (free<keep || free-keep<more)' 'if (false)'
go lock $S 'if (::flock(lock,LOCK_EX|LOCK_NB))' 'if (false)'
go overwrite $R 'if (ChatFile::there(f)) {' 'if (false) {'
go append_at $S 'const uint64_t a=from/ratio[i],b=to/ratio[i];' 'const uint64_t a=(from+1)/ratio[i],b=to/ratio[i];'
go end_mark $R '(k || !chat.open.empty())' '(k)'
go part_any $S 'h[0]==magic && h[3]==name; ::close(f); return ok;' 'true; ::close(f); return true;'
go part_mark $S '&& h[3]==name; ::close' '; ::close'
go part_links $S '&& s.st_nlink==1' ''
go part_start $R 'x.to->path=f; if (!x.to->part_free(err)) return false; }' 'x.to->path=f; }'
go rows_excl $S 'create?O_CREAT|O_EXCL:0' 'create?O_CREAT:0'
go exit_code $R 'good && whole && unsaved.empty()' 'good && whole'
go undo $S 'undo{*this,!from}' 'undo{*this,false}'
go free40 $S '"VJ_CHAT_SAVE_FREE_GB",40,e' '"VJ_CHAT_SAVE_FREE_GB",20,e'
go orphan $R 'if (ChatFile::there(f+".rows")) {' 'if (false) {'
go no_drafts $R 'plain=rule && chat.rule==1' 'plain=rule'
go whole_from $R 'const bool kept=chat.state && !chat.file;' 'const bool kept=bool(chat.state);'
go two_chats $R 'if (&o!=&x && (' 'if (false && ('
go takeover $S 'id=mine(); pieces=std::move(pieces2); words=text;' 'if (!folder_sync(path)) { err="did not confirm the folder"; return false; } id=mine(); pieces=std::move(pieces2); words=text;'
go before_cut $S 'if (!still_ours(err)) return false;' ''
go before_rename $S 'if (ok && !still_ours(err))' 'if (false)'
go undo_rows $S 'if (f.rows_ours()) ::unlink' '::unlink'
go inode $S '&& a.st_ino==b.st_ino' ''
go list_mark $S 'h[0]==magic && h[3]==name; ::close(f); return ok; }
    bool still' 'h[0]==magic; ::close(f); return ok; }
    bool still'
wait
