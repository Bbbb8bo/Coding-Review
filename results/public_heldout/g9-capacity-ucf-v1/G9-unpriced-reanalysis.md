# G9 UCF101 unpriced reanalysis

This directory contains a CPU/Node reanalysis of the frozen G8 evidence. No model training or GPU inference was run. G8 input files remain unchanged.

## Definitions

- Unpriced clean selection gain is G_sel = clean_short_pilot_mse - clean_long_pilot_mse. The zero-price rule chooses long when G_sel > 0. The registered 5% rule is shown beside it as G_sel > 0.05 * copy_mse.
- Signed assessment contrast is long_risk - short_risk, using action-balanced MSE over the 101 actions. Positive values mean long has higher risk. The action-level CSV retains all 303 seed/action contrasts.
- Fixed-window point regret is selected-policy risk minus the better of the two fixed assessment risks. Per-clip oracle regret is the mean selected clip MSE minus that clip’s better window.
- Unified costs retain both G8 budget rows and add selected-window inference and explicit measured totals. Training seconds cover both final fits, and totals exclude decoding, model loading, warm-up, export, and other unrecorded overhead.

## Results

| seed | unpriced G_sel | clean pilot short | clean pilot long | assessment short risk | assessment long risk | signed long-minus-short | assessment winner | shuffle window | clean window |
|---:|---:|---:|---:|---:|---:|:---|---:|---:|
| 2024 | 0.001767062752 | 0.010581814154 | 0.008814751402 | 0.008459494939 | 0.008685115214 | 0.000225620274 | short | 2 | 10 |
| 2025 | 0.004706054902 | 0.013385475995 | 0.008679421093 | 0.008767511202 | 0.008444428765 | -0.000323082436 | long | 2 | 10 |
| 2026 | 0.002323350067 | 0.010775220293 | 0.008451870226 | 0.008849174549 | 0.008229215228 | -0.000619959321 | long | 2 | 10 |
All three seeds have G_sel > 0, so the unpriced clean rule chooses long for all three. The registered 5% clean rule also chooses long for all three. Assessment winner varies by seed.

## Policy regret

| seed | policy | selected window | fixed-window point regret | per-clip oracle regret | oracle bootstrap interval |
|---:|:---|---:|---:|---:|:---|
| 2024 | always-short | 2 | 0 | 0.000361119774 | [0.00024970828865828414, 0.0004855832953677088] |
| 2024 | always-long | 10 | 0.000225620274 | 0.000586740048 | [0.00039933429853145644, 0.0008450896705604247] |
| 2024 | locked-5-shuffle | 2 | 0 | 0.000361119774 | [0.0002512835868799336, 0.0004844377449554389] |
| 2024 | clean-150-pilot | 10 | 0.000225620274 | 0.000586740048 | [0.0004064692000685172, 0.0008127972198129666] |
| 2025 | always-short | 2 | 0.000323082436 | 0.000684374331 | [0.0005110805842491402, 0.0008777714014261851] |
| 2025 | always-long | 10 | 0 | 0.000361291895 | [0.00020801206620504518, 0.0005405003944719751] |
| 2025 | locked-5-shuffle | 2 | 0.000323082436 | 0.000684374331 | [0.0005151988065226714, 0.0008753691390492727] |
| 2025 | clean-150-pilot | 10 | 0 | 0.000361291895 | [0.0002069778414732276, 0.0005541483825434134] |
| 2026 | always-short | 2 | 0.000619959321 | 0.000872050619 | [0.0007252951304440456, 0.0010415769921952405] |
| 2026 | always-long | 10 | 0 | 0.000252091298 | [0.000164374086564618, 0.0003509235968689267] |
| 2026 | locked-5-shuffle | 2 | 0.000619959321 | 0.000872050619 | [0.0007259361523428665, 0.0010311649237603083] |
| 2026 | clean-150-pilot | 10 | 0 | 0.000252091298 | [0.0001577586889838799, 0.00035614563669955016] |

Artifacts are g9-unpriced-clean-selection.csv, g9-per-seed-clean-risks.csv, g9-action-long-minus-short.csv, g9-policy-regret.csv, g9-unified-costs.csv, g9-unified-reanalysis.csv, and g9-self-check.json.
