# synth-real-units
Baseline: first12 (9721 us MEASURED). Question 1: do the packed small expert formats reach their probe time inside the real step?
Question 2: is the other ninth token of the 1200-token case (first11 5438, first12 4585) a near tie? The run writes the logits of all
generated positions for the first11 arm, the same arm with one flipped input bit, the first12 arm and the first12 arm with the packed formats.
Not covered: whether either token is right. That needs the CPU reference of this case, which does not exist yet.
