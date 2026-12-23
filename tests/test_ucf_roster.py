import hashlib
import unittest
from collections import Counter

from tools.ucf_roster import split_rows


def example(action="A", stem="A"):
    train, test = [], []
    for g in range(1, 26):
        for c in range(1, 5):
            name = f"{action}/v_{stem}_g{g:02d}_c{c:02d}.avi"
            if g <= 7:
                test.append(name)
            else:
                train.append(name + " 1")
    return [f"1 {action}"], train, test


class StudyRoster(unittest.TestCase):
    def test_quotas_and_order(self):
        labels, tr, te = example()
        rows = split_rows(labels, tr, te)
        self.assertEqual(rows, split_rows(labels, tr[::-1], te[::-1]))
        self.assertEqual(Counter(r[2] for r in rows), dict(train=14, engineering=1, selection=3, evaluation=7))
        self.assertEqual([r[1] for r in rows if r[2] == "evaluation"], list(range(1, 8)))
        for _, group, _, n, pick in rows:
            self.assertEqual(n, 4)
            paths = [f"A/v_A_g{group:02d}_c0{i}.avi" for i in range(1, 5)]
            hashes = [hashlib.sha256(("ucf-meta-v1/clip/"+v).encode()).hexdigest() for v in paths]
            self.assertEqual(pick, paths[hashes.index(min(hashes))])

    def test_exact_spelling(self):
        rows = split_rows(*example("HandstandPushups", "HandStandPushups"))
        self.assertTrue(all(r[-1].startswith("HandstandPushups/v_HandStandPushups_") for r in rows))
        with self.assertRaises(ValueError):
            split_rows(*example("Example", "EXAMPLE"))

    def test_cross_partition(self):
        labels, tr, te = example()
        with self.assertRaisesRegex(ValueError, "split 01"):
            split_rows(labels, tr + [te[0] + " 1"], te[1:])

    def test_malformed(self):
        labels, tr, te = example()
        for bad in [tr[1:], tr[4:], tr + tr[:1], [tr[0][:-1]+"2"]+tr[1:],
                    [tr[0].replace("c01", "c00")]+tr[1:], ["../"+tr[0]]+tr[1:]]:
            with self.assertRaises(ValueError):
                split_rows(labels, bad, te)
        for names in (["1 A", "2 A"], ["1 A", "1 B"], ["0 A"]):
            with self.assertRaises(ValueError):
                split_rows(names, tr, te)
