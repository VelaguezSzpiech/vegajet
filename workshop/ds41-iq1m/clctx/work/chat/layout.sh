#!/bin/bash
# layout.sh --cpu | NAME "KIND: reason" : chat3, the control for chat2's rule 2. The same words read one, three, six at a time and in tiles; rule in tools/iq_chat_layout.hpp.
cd "$(dirname "$0")"; export LAYOUT=a1:1200,b1:800,b2:800 END=${END:-285} ABOUT="The same three texts read in four ways: does the fast prompt reading differ more from the slow one than two slow ways differ from each other"
exec bash chat.sh "$@"
