nano-delegate --session agy-orders-42 <<'TEXT'
Our retry policy allows 3 retries with delays of 1, 2 and 4 seconds.
How much time is spent waiting, excluding the attempts?
TEXT
nano-delegate --session agy-orders-42 'How many attempts does that permit including the initial attempt?'
