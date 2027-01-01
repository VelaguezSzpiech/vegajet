#!/bin/bash
# windows.sh --cpu | NAME "KIND: reason" : chat4, the two chats without the start checks, afterwards the draft model's windows at each of the four later messages against the text read afresh.
# Rule, fixed before the run (tools/iq_chat_run.hpp): the rows given again six at a time must give the same first draft (probabilities within 1e-3), and no block of eight rows may lie nearer to a
# neighbouring row than to its own. The distance to the fresh rows is only reported: chat3 measures what is ordinary there.
cd "$(dirname "$0")"; export CHAT="a1,a2,a3;b1,b2,b3" READ=tile,tile CHECK=0 WINDOWS=1 WORDS=${WORDS:-100} ABOUT="${ABOUT:-Chats of three messages: checks after every later message that the draft model still sees the right words}"; exec bash chat4.sh "$@"
