import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import forecast as M  # noqa: E402


def toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    Y = np.cumsum(rng.normal(0, 0.02, size=(n, 6)), 0) + 3
    r = rng.normal(0, 0.01, n)
    return Y, r


def test_features_use_only_the_past():
    Y, r = toy()
    t = 300
    f = M.features(Y, r, t)
    Y2, r2 = Y.copy(), r.copy()
    Y2[t + 1:] += 5; r2[t + 1:] = 9
    assert f == M.features(Y2, r2, t)
    assert len(f) == 6 * M.LAGS + 6 + M.RLAGS + 1
    assert f[0] == pytest.approx(Y[t, 0] - Y[t - 1, 0])


def test_har_recovers_ar1():
    rng = np.random.default_rng(1)
    y = np.zeros(3000)
    for t in range(1, 3000):
        y[t] = 0.1 + 0.9 * y[t - 1] + rng.normal(0, 0.05)
    Y = np.tile(y[:, None], (1, 6))
    b = M.fit_har(Y, list(range(30, 2990)))[0]
    assert b[1] + b[2] + b[3] == pytest.approx(0.9, abs=0.02)


def test_mlp_numpy_matches_loop():
    rng = np.random.default_rng(2)
    X, T = rng.normal(size=(300, 10)), rng.normal(size=(300, 6))
    p = M.fit_mlp(X, T, seeds=(0,))
    assert np.allclose(M.mlp_predict_np(p, X[:5]), [M.mlp_predict(p, list(x)) for x in X[:5]], atol=1e-12)


def test_dm_sign():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 2000), rng.normal(0, 2, 2000)
    assert M.dm_test(a, b) < -5


def test_headline_claims():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    har, mlp = m["by_model"]["har"], m["by_model"]["mlp"]
    assert har["r2_vs_rw"][0] > 0.02 and m["dm"]["har_vs_rw"][0] < -1.96      # HAR beats no-change at 9 days
    assert max(mlp["r2_vs_rw"]) < 0.02                                          # the network adds little or nothing
    assert all(h > 0.5 for h in har["direction_hit"])
