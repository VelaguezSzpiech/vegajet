# SPDX-License-Identifier: AGPL-3.0-only
"""Author synthetic counter fixtures in the native wire order. Never used by a collector."""
def raw_counters(log, arm, case, committed):
    if not case.startswith('synthetic-') or type(committed) is not int or committed < 1:
        raise ValueError('expected a synthetic case with a first token')
    rounds = committed-1
    if not rounds:
        return
    entry = f'entry 0 {arm} case {case}:'
    print(f'ROWS {entry} {rounds} new tokens in {rounds} passes, 0 drafts offered '
          '(0 spoiled on purpose), 0 taken, 0.0 us per token', file=log)
    print(f'MEASURED SPEC {entry} {rounds} tokens in {rounds} rounds, '
          '0.0 us per token = 0.0 tok/s; accepted 0.000 of 0.000 drafts a round; '
          f'rounds with 1/2/3/4 rows: {rounds} 0 0 0; with 0/1/2/3 accepted: {rounds} 0 0 0', file=log)
    print(f'MEASURED SKIP {entry} draft steps with 1/2/3 slots computed: 0 0 0', file=log)
    print(f'MEASURED COPY {entry} 0 of {rounds} rounds without a draft step, '
          '0 of 0 copied tokens right', file=log, flush=True)
