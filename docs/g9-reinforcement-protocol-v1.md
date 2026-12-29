# G9 reinforcement protocol

The G9 round addresses the latest ICML review with three bounded additions.

1. Recompute the unpriced clean rule G_sel > 0 and place seed-wise clean risks, signed long-minus-short, fixed-window regret, oracle regret, and component timings in one table.
2. Train a parameter-matched UCF101 pair. The short adapter uses hid_T=380 and the long adapter uses hid_T=256. Their parameter counts differ by less than 0.2 percent under the frozen UCF101 architecture. Training data, order, seed, updates, optimizer and evaluation units remain unchanged.
3. Evaluate the matched pair on the already frozen untouched assessment roster. The result is reported as a capacity-controlled realized-fit sensitivity analysis. It does not claim a second cohort or universal policy reliability.

The paper will retain the main claim as a non-identification result and will state that policy usefulness remains conditional on the protocol and data cohort.
