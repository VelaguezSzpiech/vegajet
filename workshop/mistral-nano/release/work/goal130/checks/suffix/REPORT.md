# Literal second-token check after an MTP proposal

**Drop from hardware screening.** The best phase-adjusted estimate across 22 literal rules is 0.344 ms per fully active round for Q8 and 0.160 ms for INT8 exchange. Both assume free CPU search, no extra cache-update cost and no added rows when the first proposal failed. There are no new device measurements.

## Evidence

Inputs are sparse7.log and the corresponding ten prompt token streams read directly from the existing fixture. This directory stores aggregate statistics only. Each family pools two 256-token runs at 250K, restricted to fully active rounds. The Q8 policy 5 control averaged 17.3442 ms per round for 15.5063 emitted tokens across the ten lanes. The corresponding INT8 control averaged 16.5961 ms for 15.5329 tokens.

L4 finds the longest prior literal suffix of at least four tokens ending in the first MTP proposal. It votes by frequency over previous followers at that longest length, breaking ties by recency. The table uses the last 2,048 prompt tokens and all committed output from that lane. T2 additionally accepts a two-token or longer match if all longest occurrences have one common follower and are entirely within the prompt. Times are projected ms saved per round normalized to the corresponding W7 policy 5 output rate.

| Starting schedule | Rule | Offers | Hits | Hits before mean position 64 | Global | Split at 64 | Per-round |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8 policy 5 | L4 | 128 | 107 | 76 | 0.153 | 0.117 | 0.101 |
| Q8 gated K1 | L4 | 313 | 293 | 264 | 0.499 | 0.344 | 0.275 |
| Q8 gated K1 | T2 | 342 | 311 | 282 | 0.509 | 0.341 | 0.270 |
| INT8 policy 5 | L4 | 160 | 133 | 98 | 0.206 | 0.156 | 0.134 |
| INT8 gated K1 | L4 | 284 | 263 | 227 | 0.220 | 0.099 | 0.045 |

The unstratified T2 estimate exceeds 0.5 by only 0.009 ms. Crediting repeated early continuations at the global rate overvalues them. Most hits fall where ten chats are already producing close to 20 tokens per round. Splitting at 38 rounds instead of 64 mean emitted positions gives nearly identical Q8 values. On Q8 policy 5, even zero-cost L4 adds too few hits to clear the threshold. It requires 147 and supplies 107.

## Replay limits

Each predictor sees a single lane's earlier tokens and a proposed ID. Every matching occurrence must already have a known successor. The predictor receives no acceptance labels, target suffix, unrelated lanes, future input, elapsed times or vocabulary labels. The evaluator reconstructs the first proposal only on recorded K1 checks that accepted it, then compares the predicted follower with the next observed token. Slots already at depth two are unchanged. Extra checks require room for a third emitted token and never exceed depth two. Failed first IDs are unavailable and given no extra verification cost. This is optimistic. Future lane trajectories change after an extra token, so exact counterfactual execution cannot be reconstructed.

A hit credits one extra token. For a group of rounds emitting Y tokens in T ms with H extra hits and C ms additional verification, predicted equal-output time is (T+C)×Y/(Y+H). Costs use interpolated W7 early verifier medians over widths 15, 20, 24 where available, and 30. The split estimate groups rounds by whether the mean lane had emitted 64 tokens at the start. The per-round estimate applies the same formula one round at a time. These are sensitivity models, not mathematical speed bounds. Extra width cost is uncertain because wide shapes are rare. W6 intermediate shape sensitivity further lowers the Q8 K1 L4 global estimate to 0.488.

## Reproduction

Run `python3 -B replay.py`, `python3 -B tiles.py`, `python3 -B phase.py` and `python3 -B test.py`. Output logs use matching names. replay.log also covers generated-only and entire-prompt history. phase.log compares minimum lengths, latest follower, frequency, follower agreement, and location rules. test.log checks 5,000 randomized private histories against a separate forward iterator. The CPU analysis made no engine changes.
