"""Chronological splits, model selection on validation, and error metrics."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F
from .data import DST_HOURS


def metrics(actual, predicted):
    """MAE, RMSE and WAPE = sum|error| / sum(actual).

    WAPE weights every pickup equally and stays defined when single hours are
    zero; it is None only if the whole evaluated block has no pickups.
    """
    actual = np.asarray(actual, float).ravel()
    predicted = np.asarray(predicted, float).ravel()
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError("Need equally sized, nonempty actual and predicted arrays.")
    if not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite.")
    error = actual - predicted
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                wape=float(np.abs(error).sum() / actual.sum()) if actual.sum() else None,
                bias=float(-error.mean()))


def split_rows(index, splits):
    """Row positions per split; ends are inclusive dates. Enforces time order."""
    rows = {}
    for name, (first, last) in splits.items():
        mask = (index.normalize() >= first) & (index.normalize() <= last)
        rows[name] = np.flatnonzero(mask)
        if not len(rows[name]):
            raise ValueError(f"Split {name} is empty.")
    if not rows["train"][-1] < rows["validation"][0] <= rows["validation"][-1] < rows["test"][0]:
        raise ValueError("Splits must be chronological and non-overlapping.")
    rows["train"] = rows["train"][rows["train"] >= F.WARMUP]
    if not len(rows["train"]):
        raise ValueError("Training needs more than four weeks of history.")
    return rows


class Ridged:
    """Linear model on the lag and rolling-mean features only (no calendar, zone or total)."""

    def __init__(self, names, alpha=1.0):
        self.columns = [i for i, n in enumerate(names) if n.startswith(("lag", "mean", "same", "neighbour"))]
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y):
        self.model.fit(X[:, self.columns], y)
        return self

    def predict(self, X):
        return np.clip(self.model.predict(X[:, self.columns]), 0, None)


class Boosted:
    """Histogram gradient boosting on every feature, zone treated as categorical."""

    def __init__(self, names, loss="poisson", max_iter=150, learning_rate=0.1, max_leaf_nodes=63):
        self.model = HistGradientBoostingRegressor(
            loss=loss, max_iter=max_iter, learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes, min_samples_leaf=50,
            categorical_features=[names.index("zone")], early_stopping=False, random_state=0)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.model.predict(X), 0, None)


def candidates(names):
    return {
        "ridge": [(dict(alpha=a), lambda a=a: Ridged(names, alpha=a)) for a in (0.1, 10.0)],
        "boosting": [
            (dict(loss=loss, max_iter=n), lambda loss=loss, n=n: Boosted(names, loss=loss, max_iter=n))
            for loss, n in (("poisson", 150), ("squared_error", 150), ("absolute_error", 150))],
    }


def run_horizon(frame, zones, splits, horizon, grid=None, log=print):
    """Select on validation, refit on train + validation, score the test block once."""
    rows = split_rows(frame.index, splits)
    X = F.build(frame, zones, horizon)
    y = frame.to_numpy(np.float32)
    names = F.feature_names(horizon)
    clean = ~frame.index.isin(np.array(DST_HOURS, dtype="datetime64[ns]"))

    def flat(which):
        which = which[clean[which]]
        return X[which].reshape(-1, X.shape[2]), y[which].ravel()

    train_X, train_y = flat(rows["train"])
    valid_X, valid_y = flat(rows["validation"])
    history = np.concatenate([rows["train"], rows["validation"]])
    history_X, history_y = flat(history)
    test_X = X[rows["test"]].reshape(-1, X.shape[2])
    actual = y[rows["test"]]

    table, predictions = {}, {}
    for name, matrix in F.baselines(frame, horizon).items():
        predictions[name] = matrix[rows["test"]]
        table[name] = dict(kind="baseline",
                           validation=metrics(y[rows["validation"]], matrix[rows["validation"]]),
                           test=metrics(actual, matrix[rows["test"]]))
    fitted = {}
    for name, options in (grid or candidates(names)).items():
        scored = []
        for settings, factory in options:
            score = metrics(valid_y, factory().fit(train_X, train_y).predict(valid_X))
            log(f"  h={horizon} {name} {settings}: validation MAE {score['mae']:.3f}")
            scored.append((score["mae"], settings, factory, score))
        best = min(scored, key=lambda item: item[0])
        model = best[2]().fit(history_X, history_y)
        fitted[name] = model
        predictions[name] = model.predict(test_X).reshape(actual.shape)
        table[name] = dict(kind="model", settings=best[1], validation=best[3],
                           test=metrics(actual, predictions[name]))
    return dict(rows=rows, table=table, predictions=predictions, actual=actual, fitted=fitted)


def bootstrap_daily_mae(actual, model, baseline, samples=5000, seed=0):
    """95% interval for MAE(model) - MAE(baseline), resampling whole days."""
    days = len(actual) // 24
    diff = np.abs(actual - model) - np.abs(actual - baseline)
    daily = diff[:days * 24].reshape(days, -1).mean(axis=1)
    rng = np.random.default_rng(seed)
    means = daily[rng.integers(0, days, (samples, days))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(daily.mean()), ci95_low=float(low), ci95_high=float(high),
                days=days, samples=samples)
