"""Offline tests for aggregation, features and evaluation, using fabricated fixtures."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from demand import data as D
from demand import evaluate as E
from demand import features as F
from run_experiment import DERIVED, SPLITS

HERE = Path(__file__).resolve().parent


def square(x, y, side=1000):
    """Closed clockwise ring, like a shapefile outer boundary."""
    return [[x, y], [x, y + side], [x + side, y + side], [x + side, y], [x, y]]


def fake_zones(ids):
    return {i: D.zone_record(i, f"Zone {i}", "test", [square(2000 * n, 0)])
            for n, i in enumerate(ids)}


def fake_counts(days=70, ids=(4, 12, 13), seed=5):
    """Poisson counts with daily and weekly cycles; not TLC data."""
    hours = pd.date_range("2026-01-05", periods=days * 24, freq="h")
    rng = np.random.default_rng(seed)
    shape = 1 + np.sin((hours.hour.to_numpy() - 9) / 24 * 2 * np.pi)
    weekend = np.where(hours.day_of_week >= 5, 0.6, 1.0)
    values = rng.poisson((shape * weekend)[:, None] * np.array([40, 15, 3])[None, :len(ids)])
    return pd.DataFrame(values, index=hours, columns=list(ids))


class AggregationTests(unittest.TestCase):
    def test_counts_and_audit(self):
        times = ["2026-01-01T00:10", "2026-01-01T00:59", "2026-01-31T23:59", "2008-12-31T23:00",
                 "2026-02-01T00:00", "NaT", "2026-01-02T05:00", "2026-01-02T05:00"]
        zones = [4, 4, 12, 4, 4, 4, 999, np.nan]
        matrix, audit = D.aggregate_month(np.array(times, dtype="datetime64[us]"), zones,
                                          "2026-01", [4, 12])
        self.assertEqual(matrix.shape, (744, 2))
        self.assertEqual(matrix[0].tolist(), [2, 0])
        self.assertEqual(matrix[-1].tolist(), [0, 1])
        self.assertEqual(int(matrix.sum()), 3)
        self.assertEqual(audit, dict(rows=8, missing_time=1, outside_month=2, other_zone=2, kept=3))

    def test_manhattan_lookup_and_hourly_checks(self):
        lookup = pd.DataFrame({"LocationID": [1, 4, 12], "Borough": ["EWR", "Manhattan", "Manhattan"],
                               "Zone": ["a", "b", "c"]})
        self.assertEqual(D.manhattan_zone_ids(lookup), [4, 12])
        with self.assertRaises(ValueError):
            D.manhattan_zone_ids(pd.DataFrame({"x": []}))
        frame = fake_counts(2)
        D.check_hourly(frame)
        with self.assertRaises(ValueError):
            D.check_hourly(frame.drop(frame.index[5]))
        with self.assertRaises(ValueError):
            D.check_hourly(frame - 1000)

    def test_geometry(self):
        zone = D.zone_record(7, "n", "s", [square(0, 0, 5280)])
        self.assertEqual((zone["area_sqmi"], zone["x"], zone["y"]), (1.0, 2640, 2640))
        line = [[0, 0], [10, 1], [20, 0], [30, 0], [40, 50], [50, 0]]
        self.assertEqual(D.simplify(line, 5).tolist(), [[0, 0], [30, 0], [40, 50], [50, 0]])
        zones = fake_zones([4, 12, 13])
        self.assertEqual(D.neighbours(zones, k=1), {4: [12], 12: [4], 13: [12]})


class FeatureTests(unittest.TestCase):
    def test_no_value_after_forecast_origin_is_used(self):
        frame, zones = fake_counts(40), fake_zones([4, 12, 13])
        for horizon in (1, 24):
            before = F.build(frame, zones, horizon)
            t = 800
            changed = frame.copy()
            changed.iloc[t - horizon + 1:] = 10_000
            np.testing.assert_array_equal(before[t], F.build(changed, zones, horizon)[t])
            changed.iloc[t - horizon] += 7  # the newest usable hour must matter
            self.assertFalse(np.array_equal(before[t], F.build(changed, zones, horizon)[t]))

    def test_lags_align(self):
        frame, zones = fake_counts(40), fake_zones([4, 12, 13])
        X = F.build(frame, zones, 1)
        names = F.feature_names(1)
        self.assertEqual(X.shape, (960, 3, len(names)))
        t = 700
        self.assertEqual(X[t, 0, names.index("lag1")], frame.iloc[t - 1, 0])
        self.assertEqual(X[t, 1, names.index("lag168")], frame.iloc[t - 168, 1])
        self.assertAlmostEqual(float(X[t, 0, names.index("mean24")]),
                               frame.iloc[t - 24:t, 0].mean(), places=4)
        self.assertEqual(X[t, 2, names.index("total_lag")], frame.iloc[t - 1].sum())
        self.assertTrue(np.isfinite(X[F.WARMUP:]).all())
        base = F.baselines(frame)
        self.assertEqual(base["same_hour_last_week"][t, 0], frame.iloc[t - 168, 0])
        with self.assertRaises(ValueError):
            F.build(frame, zones, 2)


class EvaluationTests(unittest.TestCase):
    def test_metrics_with_zero_hours(self):
        m = E.metrics([0, 4], [1, 2])
        self.assertEqual((m["mae"], m["wape"], m["bias"]), (1.5, 0.75, -0.5))
        self.assertIsNone(E.metrics([0, 0], [1, 1])["wape"])
        with self.assertRaises(ValueError):
            E.metrics([1], [np.nan])

    def test_split_order_and_warmup(self):
        hours = D.hourly_index()
        rows = E.split_rows(hours, SPLITS)
        self.assertEqual(rows["train"][0], F.WARMUP)
        self.assertLess(rows["train"][-1], rows["validation"][0])
        self.assertLess(rows["validation"][-1], rows["test"][0])
        self.assertEqual(len(rows["test"]), 61 * 24)
        with self.assertRaises(ValueError):
            E.split_rows(hours, dict(SPLITS, validation=("2026-06-01", "2026-08-31")))

    def test_end_to_end_on_synthetic_demand(self):
        frame, zones = fake_counts(70), fake_zones([4, 12, 13])
        splits = {"train": ("2026-01-05", "2026-02-22"), "validation": ("2026-02-23", "2026-03-01"),
                  "test": ("2026-03-02", "2026-03-15")}
        names = F.feature_names(1)
        grid = {"ridge": [({}, lambda: E.Ridged(names))],
                "boosting": [({}, lambda: E.Boosted(names, max_iter=40, max_leaf_nodes=15))]}
        run = E.run_horizon(frame, zones, splits, 1, grid=grid, log=lambda *_: None)
        self.assertEqual(run["actual"].shape, (336, 3))
        self.assertLess(run["table"]["boosting"]["test"]["mae"],
                        run["table"]["last_value"]["test"]["mae"])
        interval = E.bootstrap_daily_mae(run["actual"], run["predictions"]["boosting"],
                                         run["predictions"]["last_value"], samples=200)
        self.assertEqual(interval["days"], 14)
        self.assertLessEqual(interval["ci95_low"], interval["mean"])


class CommittedArtifactTests(unittest.TestCase):
    def test_derived_data_and_results_agree(self):
        frame, zones, provenance = D.load_derived(DERIVED)  # raises on a hash mismatch
        self.assertEqual(frame.shape, (8760, len(zones)))
        kept = sum(a["kept"] for a in provenance["monthly_audit"].values())
        self.assertEqual(int(frame.to_numpy().sum()), kept)
        result = json.loads((HERE / "results" / "metrics.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(HERE / "results" / "test_predictions.csv.gz")
        rows = E.split_rows(frame.index, SPLITS)["test"]
        np.testing.assert_array_equal(predictions["actual"], frame.iloc[rows].to_numpy().ravel())
        block = result["horizons"]["1h"]
        scored = E.metrics(predictions["actual"], predictions["model_1h"])
        self.assertAlmostEqual(scored["mae"], block["methods"][block["best_model"]]["test"]["mae"],
                               delta=0.05)


if __name__ == "__main__":
    unittest.main()
