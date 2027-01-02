# Audit: iq1m/clctx-chatsave, 94e42954..6e253e14 (build chatsavef), 26 Dec 2026, clprefill
Read only, CPU only, no card run, no commit. TESTED = run by me; READ = from the source; not everything the cards compute can be seen here.

## P1, blocks the card run
1. **The log reader passes a run that failed.** tools/iq_chat_save_read.py takes "MEASURED phase close_s=" as the end of a good program. main() prints that line also when the work failed, and only afterwards "prefill comparison PASS|FAIL"
   (tools/iq_prefill_decode.cpp, end of main; there a page fault or reset sets FAIL, "no result counts"). TESTED: good logs with "prefill comparison FAIL drain" added to TWO: RESULT PASS. With a line "GPU FAULT" added: RESULT PASS.
   Fix: in both logs exactly one line `^prefill comparison PASS`, no `prefill comparison FAIL`; one planted fault for each. The rc of card.sh should be asked too.

## P2, before anyone uses the switch on own files
2. **FILE.chat.part of another origin is destroyed.** It is opened with O_CREAT|O_TRUNC, the start check asks only for FILE.chat and FILE.chat.rows. TESTED: a foreign x.chat.part is gone after the save; where it is a link, the file behind it is overwritten
   (19 bytes became 10.6 MB) and FILE.chat is then the link. The real program starts with such a file in the way (dry run rc=0). Fix: a name of its own with O_EXCL|O_NOFOLLOW, or refuse at the start unless the file begins with our mark.
3. **A foreign FILE.chat.rows that appears between the start check and the first save is written over** (TESTED on the class; in the program that gap is the loading of the weights and the first message). Fix: a new chat opens .rows with O_EXCL.
4. **The run does not test what a real chat does.** With VJ_CHAT_SAVE_CHECK=1 all answers are written without drafts. A state saved behind a DRAFTED answer (after rejected words were taken back) is tested on stand-ins only. The reader says so openly.
   Before it is offered to the user: one drafted answer, saved, loaded, and the "[quote removed]" line plus the three sums compared with those at the save.

## P3
5. An interrupted FIRST save leaves FILE.chat.rows alone (35 of 37 kill points) and blocks the name; the message then names FILE.chat, which does not exist. Known to the builder; the message should say which file to remove.
6. The files are held only while the start check runs: the plan in main() ends before the weights are loaded, chat() reads and holds again (READ). Nothing is lost, but a second program can come in between, and the refusal then comes after the loading.
7. Free room: standard 20 GB, the rule for /srv/dev-bulk is 40. save.sh should set VJ_CHAT_SAVE_FREE_GB=40.
8. `save.sh read` deletes saved/a.chat whatever logs it is given. TESTED on a copy: old good logs remove the file of a newer run. Fix: compare word count and row sum, or give each run its own file name.
9. `save.sh --cpu` stops with rc=2 as soon as a.chat exists, so its dry run of `two` is never reached (TESTED). `two NAME` does its own dry run. Without an argument the script ends silently with rc=1.
10. If the sync of the folder fails after the rename, the text says "the chat saved before stays"; the new one is there, whole (READ).
11. The model is recognised by samples (about 3 MB per shard) and sizes, the Engram tables not at all (READ). The same shards with a few changed bytes elsewhere would be accepted.
12. A run that is off still takes the samples of the model before the cards: 7 to 8 ms with the files in memory (TESTED), from the disk not measured. No other effect of "off" found.

## What holds
- **Killed at every point** (TESTED: the real ChatFile and the real KeptState, SIGKILL before, in the middle of and after every write, cut, sync and rename; 34 points): 32 times the old chat is whole, otherwise the new one; never anything else.
  After every kill that left the old chat, a save that goes ANOTHER way on, shorter than the killed one: no stale rows (file size exact), content equal byte for byte, and one more save on top as well. No .part stays after the next save.
- Two programs, new name: the second is refused while the first lives and after it has ended (TESTED). Same file for loading and saving: held before it is read (READ), refused if somebody holds it (TESTED with the real program).
  A reader beside a writer gets the old chat whole: rows are only added behind it (TESTED with longer rows).
- **Real program, dry run, files with the identity of the real model** (TESTED, all before the cards, no file changed): loads a good file; loads and saves into the same file; refuses rows of another chat (with and without saving), another placement, one changed byte in either file,
  a short list, missing rows, an old name for a new chat, a file held by others, chat 2 into the file of chat 1, too small a limit, too little room. Another model: builder's test only. Rows of a copy that went another way: refused by the checksum of the piece (TESTED on the class).
- **Can the cards change rows that are already on disk?** No way found (READ). Every writer of the host rows appends behind cmp_slots_written (one row, 2 to 6 rows, tiles; the tile refuses another start), a rollback only cuts words that were never accepted, and a save happens behind an accepted answer.
  The open pair of the compressor (val, gate), all windows and the last 128 rows of the draft model are in FILE.chat, new each time. Odd and even ends: builder's test and mine (301, 907, 1501).
- Off: core/ differs by one unused static template; the dry output of stack1f and chatsavef is equal (TESTED). Launch lists were not made again.
- Lines of the reader: all are in the program and are printed by chat() itself. TESTED: logs of the real chat() on the builder's stand-ins, 1,280 / 700 / 1,300 words, give PASS (the close_s line added by hand; main() prints it, seen in chatlong.log). No repeat of R1 on this point.
- Builder's test run again: 142 passed, 0 failed; reader's own test: 15 planted faults refused (none of them a failed program).

## Not shown
Anything on the cards; a power cut (order of the syncs read only: rows, list, rename, folder); a full context; whether plain writing repeats bit for bit between two program starts. HANDOFF 25 Dec 20:26 saw it part once. A FAIL in "words" or "end" with "state" and "read" right would point there, not at the file.

VERDICT: FAIL by one P1 (reader accepts a failed run). The save format itself has no P1. Card run after points 1, 2 and 3 are repaired and each has a planted fault; no new full audit needed, a look at the diff is enough.

# Second look, 26 Dec: only 6e253e14..4d403646 (build chatsavef2)
Read only, CPU only. All points of the first audit that were P1 or P2 are repaired as described. Three new findings:

1. **P2, blocks the verdict of the card run: `save.sh read` can never pass** (TESTED). It looks for `realpath` of the log in column 8 of CARD-LOG.tsv. realpath gives $MNT/coding/projects/…, all 943 lines of CARD-LOG.tsv say /srv/dev/projects/…. Two real logs with rc=0 give "RESULT FAIL … no entry in CARD-LOG.tsv". It errs to the safe side and removes nothing.
   Repair, tried on two logs: behind the realpath line `l=$P/${l#"$(realpath "$P")"/}`. `save.sh read` itself had no test with an entry of CARD-LOG.tsv.
2. **P2, rare: the only good copy can be lost after a failed folder sync** (TESTED with planted faults). If fsync of the folder fails behind the rename, the new list is already in place, but the program keeps the old pieces and says NOT SAVED. The next save cuts .rows back to the old length (or, behind a first save, writes a new mark).
   If that save fails too (drive full) or is killed, the list on the disk no longer fits its rows: "second file is too short" / "belongs to another chat". The message then still says "the last good save stays". Needs two faults in a row. Repair: once the rename has worked, take over id, pieces, words and taps, and only then report the sync.
3. **P2, rare: a foreign list can be replaced** (TESTED). Someone removes FILE.chat and .rows while the chat runs, another program takes the free name; the first chat holds the lock of the removed file, saves without an error and renames its list over the other one, which is destroyed. Repair: before cutting .rows and before the rename, compare device and inode of the lock with FILE.chat.rows (lstat), else refuse; the same check before Undo removes .rows.

## What held (TESTED unless marked)
- Kill before, halfway through and after every create, write, sync, cut, rename and remove: 45 points in a second save, 51 in a first save (more than the 34 before because creations count now). Second save: always exactly the old or the new file, going on also on another branch, no .part left. First save: never a list that is not whole; the name stays blocked and the message names the file.
  A kill between creation and first write of .part leaves it with 0 bytes; going on with saving is refused by name until it is removed by hand (known to the builder), loading alone works.
- Removal of own .rows after a failed first save: only behind an exclusive creation by this program; foreign .rows, .part and list (file, link, hard link) stay unchanged byte for byte. Exception: point 3.
- NOT SAVED: every write and sync failing once, in a first and in a second save: old file good, next save good and equal byte for byte in all fields. The first failure is kept to the end: chat() returns an error, the program prints "prefill comparison FAIL" and returns 1 (chat() by the builder's test, main() READ).
- Reader: 17 logs of my own on real chat() output of the stand-ins (failed end, GPU FAULT, cut, twice, swapped, no check, NaN, 0.151, 0.501, one checksum changed): all judged right; exactly 0.15 and 0.5 pass, as the rule says. Builder's: 47 refused, test_chat_save 209 passed.
- New rule for drafted answers: checksums, words taken back, KL and gap are printed by chat() itself in --chat (stand-ins with drafts: 8 of 14 and 4 of 8 steps took words back); the format strings are in chatsavef2/iq; the ending line was seen in chatlong.log. Not seen on cards.
- Real program, dry: `one`, `two`, `two` with saving, own stopped .part accepted; foreign .part, existing file, rows of another chat, under 40 GB free refused before the cards; no file changed.

## To know before the card run
- /srv/dev-bulk has 35 GB free (df 32 GiB); one and two keep 40 GB, so both are refused until about 5 GB more are free.
- Not shown: anything on the cards, a power cut, a full context.

VERDICT: PASS for the card run once point 1 is repaired (one line) and 40 GB are free; NOT YET for a merge: points 2 and 3 first, each with a planted fault. No further audit needed, a look at those lines is enough.

# Third look, 26 Dec: only 4d403646..872954c2, merge 098b351a, 7381bece (build chatsavef3) and save.sh
Read only, CPU only. The build is commit 7381bece, contains e75de995; the merge has no hand-made changes; core/ differs from e75de995 only by the unused template seen before.

- **P2-1 (reader never finds its log): CLOSED.** save.sh has the repaired line (READ, and the lookup TESTED on a real entry of CARD-LOG.tsv).
- **P2-2 (good copy lost behind an unconfirmed folder): CLOSED.** The new list is taken over before the folder is synced. TESTED: builder's double faults pass; my fault that takes over only the pieces, not words and draft rows, is caught.
- **P2-3 (foreign list or rows replaced): CLOSED.** Before the cut and before the rename device, inode and mark are compared; Undo removes only the locked file itself. TESTED: six cases of names taken stay unchanged; the two guards of a first save each hold alone, with both removed the test fails.
  Left, P3: the moment between check and rename (microseconds), and a copy of our own list under the same name.
- Test run again by me: 222 passed. Reader's own test: 53 faults refused.
- **Memory rule: judges what it claims, with one limit.** TESTED on made-up logs: growth of 176,128 on every text (as before the repair), only at chat 4, or behind a shrinking text gives FAIL; a missing or -1 line gives FAIL. ONE judges chat 2 to 3 and 3 to 4, TWO only chat 2 to its check.
  A leak below the limit passes: 100,000 bytes per text gives PASS. So a PASS means "the 176,128 bytes of e75de995 are gone", not "a text takes no memory"; read the printed bytes. Cards 1 and 2 are not judged. Chat 1 to 2 is only told, whatever its size.
- **save.sh cannot delete anything of others found.** Only `read` deletes: fixed names a.chat and b.chat with .rows, after rc=0 of both runs and PASS, no links, and only if list and rows both carry the mark named in these logs. The dry run uses names of its own and writes nothing.
- Not shown: anything on the cards.

VERDICT: PASS for the card run (one, then two). PASS for the merge of the code once both runs have passed; no P1 or P2 left.
