# Finch quickstart

Use Python 3.11 and run python3 -m unittest before starting.
Our command retries twice on a timeout. It exits immediately on success.
To run use python3 test_app.py --retry 2.
On a timeout there are four total attempts including the first attempt.
Logs go in ./logs/ and are never rotated.
No retries are permitted by default or on an explicit --retry option.
