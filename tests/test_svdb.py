import csv
import json
import unittest

from svdb_predict import OUT, ROOT, lex_rank, np, sha
from svdb_study import contrast, inclusion


class ExternalTests(unittest.TestCase):
    def test_secondary_order_only_breaks_ties(self):
        rank = lex_rank([0.5, 0.5, 0.5, 0.1], [1, 2, 1, 900])
        np.testing.assert_array_equal(rank, [1, 2, 1, 0])
        np.testing.assert_allclose(inclusion(rank, 2), [0.5, 1, 0.5, 0])

    def test_external_receipt(self):
        first = OUT / "first"
        receipt = json.loads((first / "receipt.json").read_text())
        self.assertEqual(sha(OUT / "predictions.json"), receipt["predictions"])
        self.assertEqual(sha(ROOT / "svdb_study.py"), receipt["analysis"])
        for name, digest in receipt["results"].items():
            self.assertEqual(sha(first / name), digest)
        lock = json.loads((OUT / "predictions.json").read_text())
        self.assertEqual(len(lock["records"]), 78)
        for name, digest in lock["sources"].items():
            self.assertEqual(sha(ROOT / name), digest)

    def test_primary_from_records(self):
        first = OUT / "first"
        with (first / "records.csv").open(encoding="utf8") as f:
            rows = [dict(r, subject=r["record"]) for r in csv.DictReader(f)]
        self.assertEqual(len(rows), 78 * 4 * 4)
        result = contrast(rows, candidate="hybrid")
        saved = json.loads((first / "comparison.json").read_text())["hybrid_vs_ratio"]
        self.assertEqual(result, saved)
        self.assertEqual(sum(result[k] for k in ("better", "same", "worse", "no_errors")), 78)
