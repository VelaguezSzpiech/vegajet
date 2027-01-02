printf '%s\n' 'Explain why retries need a limit.' | pi-nano --long --no-session
umask 077
D="$HOME/.pi/nano-long/manual"
mkdir -p "$D"
printf '%s\n' 'Remember that Project Finch allows two retries. Acknowledge.' | pi-nano --long --session "$D/finch-q8.jsonl"
printf '%s\n' 'How many retries does Finch allow?' | pi-nano --long --session "$D/finch-q8.jsonl"
