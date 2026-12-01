# Synthetic AutoCut score fixtures

These CPU test inputs follow the VJ-206 `vegajet.vjscore.v1` writer shape.
They are synthetic data, not measured quality evidence for any model or rig.
`valid` is flat retention; `declining` is a linear 1.0/0.9/0.8 curve over
0/30/60 percent. Both are checked by VJ-206's `score_problems` in the CLI test.
The remaining files deliberately corrupt status, points, monotonicity or p range.
The tests require `InvalidInput`/exit 2, not estimate fallback, for these files.
