# Moving MNIST boundary-by-speed diagnostic protocol v1

## Question

Does the author-test reversal arise from boundary behavior, speed, or undertraining? The existing matched-speed intervention does not identify these factors.

## Frozen design

Use a new generator namespace and source/trajectory IDs disjoint from all prior train, development, and author-test material. Keep the two input windows, model family, update cap, checkpoint selection rule, and three training seeds unchanged. Split by source and trajectory group before rendering.

Train conditions are the four combinations of boundary rule and speed

- non-bouncing, 1x
- non-bouncing, 2x
- bouncing, 1x
- bouncing, 2x

For each train condition, evaluate the matched condition and the three shifts that isolate speed, boundary, and their combination. Report clean long-minus-short gain, shuffle score and decision, direct clean decision, transfer regret, and unit-aware bootstrap intervals. Report training loss and wall-clock separately from prediction error.

## Interpretation

A condition can support a mechanism only when the corresponding one-factor shift changes the result while the other factor is held fixed. A persistent sign change under both isolated shifts is evidence that the cause remains unresolved. No claim about the author-test reversal is upgraded from compatibility to causation without this pattern.

## Stop and fallback

If a no-bounce trajectory cannot preserve the 64x64 frame geometry, freeze a deterministic wrap-around replacement before any training and label it explicitly. If the full 2x2 matrix does not fit the budget, run the matched pair plus the two one-factor shifts and state boundary as unresolved. Any decoder, source collision, split, or checkpoint-binding error stops the run. No test set or author-test cache is opened.
