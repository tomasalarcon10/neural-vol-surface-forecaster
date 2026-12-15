"""Whole pipeline: python src/run.py  (walk-forward training of the network ensemble takes a few minutes on a laptop)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import forecast as M

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
START = M.LONG + M.LAGS + 1


def main():
    d = M.load()
    Y, r = M.arrays(d)
    n = len(d)
    years = d.index.year.to_numpy()
    F = np.array([M.features(Y, r, t) if t >= START else [0.0] * 144 for t in range(n)])
    params = {"har": {}, "mlp": {}}
    pred = {"rw": np.zeros((n, 6)), "har": np.full((n, 6), np.nan), "mlp": np.full((n, 6), np.nan)}
    test_days = []
    for y in range(M.FIRST_TEST, int(years.max()) + 1):
        tr = [t for t in range(START, n - 1) if years[t + 1] < y]
        te = [t for t in range(START, n - 1) if years[t + 1] == y]   # forecast made on day t for day t+1 in year y
        if not te:
            continue
        har = M.fit_har(Y, tr)
        Xtr, Ytr = F[tr], Y[np.array(tr) + 1] - Y[tr]
        mlp = M.fit_mlp(Xtr, Ytr)
        params["har"][str(y)], params["mlp"][str(y)] = har, mlp
        for t in te:
            pred["har"][t] = M.har_predict(har, Y, t)
        pred["mlp"][te] = M.mlp_predict_np(mlp, F[te])
        test_days += te
        print(y, len(tr), len(te))
    te = np.array(test_days)
    actual = Y[te + 1] - Y[te]
    err = {m: pred[m][te] - actual for m in pred}
    vix = d["vix"].to_numpy()[te]
    stress = vix >= 25
    res = {"series": M.SERIES, "test_period": [str(d.index[te[0] + 1].date()), str(d.index[te[-1] + 1].date())], "test_days": int(len(te)),
           "sample_start": str(d.index[0].date()), "stress_days": int(stress.sum()), "by_model": {}, "dm": {}, "by_year": {}}
    for m in pred:
        e = err[m]
        rmse = np.sqrt((e ** 2).mean(0))
        res["by_model"][m] = {
            "rmse_pct": (rmse * 100).tolist(), "rmse_all_pct": float(np.sqrt((e ** 2).mean()) * 100),
            "r2_vs_rw": (1 - (e ** 2).sum(0) / (err["rw"] ** 2).sum(0)).tolist(),
            "r2_vs_rw_stress": (1 - (e[stress] ** 2).sum(0) / (err["rw"][stress] ** 2).sum(0)).tolist(),
            "r2_vs_rw_calm": (1 - (e[~stress] ** 2).sum(0) / (err["rw"][~stress] ** 2).sum(0)).tolist(),
            "direction_hit": ([float(((np.sign(pred[m][te][:, j]) == np.sign(actual[:, j])) & (actual[:, j] != 0)).sum() / (actual[:, j] != 0).sum()) for j in range(6)]
                              if m != "rw" else None),
        }
    for a, b in (("har", "rw"), ("mlp", "rw"), ("mlp", "har")):
        res["dm"][f"{a}_vs_{b}"] = [M.dm_test(err[a][:, j], err[b][:, j]) for j in range(6)]
    for y in sorted(set(years[te + 1])):
        s = years[te + 1] == y
        res["by_year"][str(y)] = {m: float(1 - (err[m][s] ** 2).sum() / (err["rw"][s] ** 2).sum()) for m in ("har", "mlp")}
    # level forecasts in volatility points for the 30-day VIX: how big is a typical miss?
    res["vix_rmse_points"] = {m: float(np.sqrt(((np.exp(Y[te, 1] + pred[m][te, 1]) - np.exp(Y[te + 1, 1])) ** 2).mean())) for m in pred}
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    # app payload: raw daily levels so the browser rebuilds features, plus the fitted models
    app = {"dates": [str(x.date()) for x in d.index], "levels": {s: d[s].round(4).tolist() for s in M.SERIES}, "spy": d["spy"].round(6).tolist(),
           "first_test": M.FIRST_TEST, "start": START, "params": params, "tenor_days": M.TENOR_DAYS, "series": M.SERIES}
    (OUT / "app_data.json").write_text(json.dumps(app, separators=(",", ":")))
    sample = te[::40]
    (OUT / "parity_cases.json").write_text(json.dumps({"t": sample.tolist(), "har": pred["har"][sample].tolist(), "mlp": pred["mlp"][sample].tolist(),
                                                       "features": F[sample[:5]].tolist()}))
    np.savez_compressed(OUT / "predictions.npz", te=te, actual=actual, **{m: pred[m][te] for m in pred})
    import charts
    charts.all_charts(d, Y, te, pred, res)
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "engine.js").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE_JS*/", js).replace("/*DATA*/null", json.dumps({**app, "metrics": res}, separators=(",", ":")))
    (OUT / "vol_forecaster.html").write_text(html, encoding="utf-8")
    for m in pred:
        b = res["by_model"][m]
        print(m, "rmse%", [round(x, 2) for x in b["rmse_pct"]], "R2", [round(x, 3) for x in b["r2_vs_rw"]], "stress", [round(x, 3) for x in b["r2_vs_rw_stress"]], b["direction_hit"] and [round(x, 3) for x in b["direction_hit"]])
    print("dm", {k: [round(x, 2) for x in v] for k, v in res["dm"].items()}, res["vix_rmse_points"])
    print(res["by_year"])


if __name__ == "__main__":
    main()
