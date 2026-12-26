"""Validate coverage, checkpoint parsing and incomplete-run handling without a model."""
import unittest
from pathlib import Path

from evaluate import cases, score


class Evaluation(unittest.TestCase):
    def test_matrix(self):
        blocks = "\n".join(cases(20)).split("\nrequest ")[1:]
        self.assertEqual(len(blocks), 200)
        self.assertEqual(len({b.split()[0] for b in blocks}), 200)
        self.assertEqual(len({b.splitlines()[1] for b in blocks}), 200)
        for block in blocks:
            self.assertEqual(block.count("\ntap "), 4)
            self.assertEqual(block.count("\nexpect text "), 5)

    def test_round(self):
        requests = "\n".join(cases(1))
        rows = (Path(__file__).resolve().parents[2] / "docs/phase39/round-0.tsv").read_text()
        self.assertEqual(score(requests, rows), {"PASS": 8, "FAIL": 2})
        for bad in (rows[:-150], rows + rows, rows.replace("garden-00", "bus-00"),
                    rows.replace("\t0\t", "\t1\t")):
            with self.assertRaises(ValueError):
                score(requests, bad)


if __name__ == "__main__":
    unittest.main()
