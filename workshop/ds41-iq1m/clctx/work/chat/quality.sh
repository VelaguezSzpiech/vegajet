#!/bin/bash
# quality.sh --cpu | NAME "KIND: reason" : chat5, the 8-bit bundle against full normal math without shortcut on the 16 texts of quality.txt; condition of the user before main or a chat server.
# A load takes the texts in their order until its time is up, the next one goes on with those missing in quality.tsv. ONE AFTER THE OTHER, never two waiting. Rule: read_quality.py, fixed before the run.
cd "$(dirname "$0")"; export TEXTS=quality.txt CHAT= READ= CHECK=0 QUALITY=$(cut -d" " -f1 quality.txt | paste -sd,) POSITIONS=$PWD/quality.tsv READER=read_quality.py ABOUT="${ABOUT:-Compares fast prompt reading with exact prompt reading on different texts: do the next words and the drafts stay as good}"; exec bash chat5.sh "$@"
