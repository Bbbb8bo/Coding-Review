# Erratum for G5 standard assess v4

## Status

This record is preserved for audit and must not be used as independent-development evidence in the paper.

## Finding

The archive `heldout-v4-evidence.tar` was labelled as an F2-B assess evaluation, but its `sample_metrics.csv` contains `kth-test-*` and `author-*` identifiers with 3,568 KTH windows and 10,000 Moving MNIST clips. Its input file digests match the F2-B author-test cache exactly. The true frozen development assessment roster in `data/derived/public-v2/release1` contains 1,634 KTH windows and 63 Moving MNIST clips, with `kth-dev-*` identifiers and `test_opened:false` in its manifest.

The numerical outputs and archive remain unchanged. They are a post-hoc author-test follow-up and are excluded from the independent development claims. A corrected evaluation must use the release1 assess arrays and a separately bound output.

## Evidence

- Original archive SHA-256 `d71beeb5853a14fe4a06ebdc7ec2930a1460d80b7f7457940a1b817f2fa68e2b`
- Original binding SHA-256 `f6ce3352059430eec970f9755ad1d961b43323cf4656e65fbf837e808c1f3412`
- Correct release1 roster summary `KTH=1,634`, `MovingMNIST=63`, `test_opened=false`
- Original sample IDs and counts are recorded in the archive and in the management acceptance record.

## Paper action

Do not cite v4 as an independent development replication. Keep the original file and this erratum in the repository history. The replacement result will be added only after the release1 evaluation completes.
