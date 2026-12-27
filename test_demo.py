import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from demo import HOUR, aggregate, csv_pickups, evaluate, fit_profile, metrics, sample_pickups, validate_window


class DemandTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2024, 1, 8)
        self.split = self.start + timedelta(days=14)
        self.end = self.start + timedelta(days=21)

    def test_csv_aggregation_and_zero_fill(self):
        file = io.StringIO("TPEP_PICKUP_DATETIME,other\n2024-01-08T00:00:00,a\n2024-01-08 00:59:59,b\n2024-01-08 02:00:00,c\n2024-01-08 03:00:00,d\ninvalid,e\n")
        counts, audit = aggregate(csv_pickups(file), self.start, self.start + 3 * HOUR)
        self.assertEqual(counts, [2, 0, 1])
        self.assertEqual(audit, dict(rows=5, accepted=3, invalid=1, outside=1))

    def test_missing_pickup_column(self):
        with self.assertRaises(ValueError):
            list(csv_pickups(io.StringIO("wrong\n2024-01-08")))

    def test_profile_and_baseline_no_future_leakage(self):
        counts = [2] * 168 + [4] * 168 + [100] * 168
        actual, model, naive, _, _ = evaluate(self.start, self.split, counts)
        self.assertEqual(model, [3] * 168)
        self.assertEqual(naive, [4] * 168)
        self.assertEqual(actual, [100] * 168)
        changed = counts[:336] + [999] * 168
        self.assertEqual(evaluate(self.start, self.split, changed)[1], model)
        self.assertEqual(len(fit_profile(self.start, counts[:336])), 168)

    def test_rolling_naive_uses_prior_week_only(self):
        counts = [1] * 168 + [2] * 168 + [3] * 168 + [9] * 168
        _, model, naive, _, _ = evaluate(self.start, self.split, counts)
        self.assertEqual(model, [1.5] * 336)
        self.assertEqual(naive, [2] * 168 + [3] * 168)

    def test_metrics_known_values_and_zero_denominator(self):
        m = metrics([1, 3], [2, 1])
        self.assertEqual(m["mae"], 1.5)
        self.assertAlmostEqual(m["rmse"], 2.5 ** .5)
        self.assertEqual(m["wape"], .75)
        self.assertIsNone(metrics([0], [1])["wape"])

    def test_cli_reports_hostile_csv_without_traceback(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "hostile.csv"
            path.write_text('tpep_pickup_datetime\n"' + "x" * 200_000 + '"\n', encoding="utf-8")
            run = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("demo.py")),
                                  "--csv", str(path), "--start", "2024-01-08", "--split", "2024-01-15",
                                  "--end", "2024-01-16"], text=True, capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertNotIn("Traceback", run.stderr)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            validate_window(self.start, self.start + HOUR, self.end)
        with self.assertRaises(ValueError):
            validate_window(self.start, self.split, self.end + timedelta(minutes=1))

    def test_synthetic_repeatability_and_eval(self):
        a, audit = aggregate(sample_pickups(self.start, self.end), self.start, self.end)
        b, _ = aggregate(sample_pickups(self.start, self.end), self.start, self.end)
        self.assertEqual(a, b)
        self.assertEqual(sum(a), audit["accepted"])
        actual, model, naive, m, n = evaluate(self.start, self.split, a)
        self.assertEqual(len(actual), 168)
        self.assertTrue(all(x >= 0 for x in model + naive))
        self.assertGreaterEqual(n["mae"], 0)
        self.assertGreaterEqual(m["mae"], 0)

    def test_local_csv_cli_provenance(self):
        # Fabricated fixture, not real TLC records.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "fixture.csv"
            raw = b"tpep_pickup_datetime\n2024-01-08 00:00:00\n2024-01-15 00:00:00\n"
            path.write_bytes(raw)
            run = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("demo.py")),
                                  "--csv", str(path), "--start", "2024-01-08", "--split", "2024-01-15",
                                  "--end", "2024-01-15T01:00:00"], text=True, capture_output=True, check=True)
            self.assertIn("User-supplied TLC-format CSV", run.stdout)
            self.assertIn(hashlib.sha256(raw).hexdigest(), run.stdout)
            self.assertIn("Train: 168 hours, 1 pickups; test: 1 hours, 1 pickups", run.stdout)


if __name__ == "__main__":
    unittest.main()
