"""Forecast tomorrow's S&P 500 volatility surface with a neural network, against a random walk and a HAR model.

The surface is observed through Cboe's fixed-maturity implied-volatility indices (9 days, 30 days, 3, 6, 12 months) and
the SKEW index. The target is tomorrow's change in the log of each of the six series. Every model is refit each January on
data before that year (walk-forward). app/engine.js repeats features(), har_predict() and mlp_predict();
tests/parity_test.js checks they agree.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["vix9d", "vix", "vix3m", "vix6m", "vix1y", "skew"]
TENOR_DAYS = [9, 30, 91, 182, 365]
LAGS, LONG, RLAGS = 22, 252, 5
FIRST_TEST = 2016
SEEDS = (0, 1, 2)
HIDDEN = (32, 16)


def load():
    d = pd.read_csv(ROOT / "data" / "raw" / "surface.csv", index_col=0, parse_dates=True)
    d = d[SERIES + ["spy"]].dropna()
    d = d[(d[SERIES] > 0).all(axis=1)]
    return d


def arrays(d):
    Y = np.log(d[SERIES].to_numpy())
    r = np.r_[0.0, np.diff(np.log(d["spy"].to_numpy()))]
    return Y, r


def features(Y, r, t):
    """Feature vector at day t (uses data up to t only)."""
    D = Y[t - LAGS + 1:t + 1] - Y[t - LAGS:t]            # last 22 daily changes, oldest first
    f = list(D[::-1].T.reshape(-1))                        # series by series, newest first
    f += list(Y[t] - Y[t - LONG + 1:t + 1].mean(0))        # distance from the one-year average
    f += list(r[t - RLAGS + 1:t + 1][::-1])                # last 5 SPY returns, newest first
    f.append(math.sqrt(252 * float(np.mean(r[t - 21:t + 1] ** 2))))
    return f


def har_x(Y, t):
    return np.column_stack([np.ones(len(Y[0])), Y[t], Y[t - 4:t + 1].mean(0), Y[t - 21:t + 1].mean(0)])   # 6 x 4


def fit_har(Y, idx):
    """Per series: y_{t+1} = c + b1 y_t + b5 mean(5 days) + b22 mean(22 days)."""
    coefs = []
    for j in range(Y.shape[1]):
        X = np.array([[1.0, Y[t, j], Y[t - 4:t + 1, j].mean(), Y[t - 21:t + 1, j].mean()] for t in idx])
        y = Y[np.array(idx) + 1, j]
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        coefs.append(b.tolist())
    return coefs


def har_predict(coefs, Y, t):
    """Predicted change in log level for each series."""
    out = []
    for j, b in enumerate(coefs):
        lvl = b[0] + b[1] * Y[t, j] + b[2] * Y[t - 4:t + 1, j].mean() + b[3] * Y[t - 21:t + 1, j].mean()
        out.append(lvl - Y[t, j])
    return out


def sig(x):
    return float(f"{x:.7g}")


ALPHAS = (1e-3, 1e-1, 1.0, 10.0)


def _net(alpha, seed):
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", alpha=alpha, learning_rate_init=1e-3, max_iter=300,
                        early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed)


def fit_mlp(X, Yd, seeds=SEEDS):
    """Ensemble of small feed-forward networks on standardized features and targets. The L2 penalty is chosen on the
    last 20% of the training years (chronological hold-out), then the ensemble is refit on all training data. Weights
    are rounded to 7 significant digits so Python and the browser use exactly the same numbers."""
    mx, sx = X.mean(0), X.std(0) + 1e-12
    my, sy = Yd.mean(0), Yd.std(0) + 1e-12
    Z, T = (X - mx) / sx, (Yd - my) / sy
    cut = int(len(Z) * 0.8)
    scores = {a: float(((_net(a, 0).fit(Z[:cut], T[:cut]).predict(Z[cut:]) - T[cut:]) ** 2).mean()) for a in ALPHAS}
    alpha = min(scores, key=scores.get)
    nets = []
    for s in seeds:
        m = _net(alpha, s)
        m.fit(Z, T)
        nets.append({"W": [[[sig(v) for v in row] for row in W] for W in m.coefs_], "b": [[sig(v) for v in b] for b in m.intercepts_]})
    return {"alpha": alpha, "mx": [sig(v) for v in mx], "sx": [sig(v) for v in sx], "my": [sig(v) for v in my], "sy": [sig(v) for v in sy], "nets": nets}


def mlp_predict(p, f):
    z0 = [(v - m) / s for v, m, s in zip(f, p["mx"], p["sx"])]
    acc = [0.0] * len(p["my"])
    for net in p["nets"]:
        a = z0
        L = len(net["W"])
        for i, (W, b) in enumerate(zip(net["W"], net["b"])):
            nxt = [b[k] + sum(a[j] * W[j][k] for j in range(len(a))) for k in range(len(b))]
            a = nxt if i == L - 1 else [max(0.0, v) for v in nxt]
        acc = [x + y for x, y in zip(acc, a)]
    n = len(p["nets"])
    return [acc[k] / n * p["sy"][k] + p["my"][k] for k in range(len(acc))]


def mlp_predict_np(p, F):
    """Vectorized version of mlp_predict for many days (same arithmetic up to float rounding order)."""
    Z = (F - np.array(p["mx"])) / np.array(p["sx"])
    out = 0
    for net in p["nets"]:
        a = Z
        for i, (W, b) in enumerate(zip(net["W"], net["b"])):
            a = a @ np.array(W) + np.array(b)
            if i < len(net["W"]) - 1:
                a = np.maximum(a, 0)
        out = out + a
    return out / len(p["nets"]) * np.array(p["sy"]) + np.array(p["my"])


def dm_test(e1, e2, lags=5):
    """Diebold-Mariano on squared errors (model 1 minus model 2), Newey-West variance. Negative t: model 1 better."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / n
    return float(d.mean() / math.sqrt(v / n))
