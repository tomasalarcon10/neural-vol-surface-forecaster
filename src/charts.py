"""README charts: PNG (kaleido) and interactive HTML."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

import forecast as M

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "charts"
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
TEAL, ORANGE, RED, LIGHT = "#00798C", "#D9822B", "#B3412E", "#7FB8C2"
LABEL = {"vix9d": "9 days", "vix": "30 days", "vix3m": "3 months", "vix6m": "6 months", "vix1y": "1 year", "skew": "SKEW"}


def style(fig, title, subtitle=None, h=560, w=1000):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, xanchor="left", y=0.96), font=dict(family="Calibri, Carlito, Arial", size=14, color=INK),
                      paper_bgcolor="white", plot_bgcolor="white", height=h, width=w, margin=dict(l=70, r=30, t=100, b=60))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#B8BFCC", linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#B8BFCC", linecolor=GRID)
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def surface3d(d):
    w = d.iloc[::5]
    z = w[M.SERIES[:5]].to_numpy()
    fig = go.Figure(go.Surface(x=M.TENOR_DAYS, y=w.index, z=z, colorscale=[[0, "#E6F2F4"], [0.3, LIGHT], [0.6, TEAL], [1, RED]], cmin=10, cmax=60,
                               colorbar=dict(title="Implied vol", len=0.6)))
    fig.update_layout(scene=dict(xaxis_title="Maturity (days)", yaxis_title="Date", zaxis_title="Implied vol (%)", camera=dict(eye=dict(x=-1.7, y=-1.4, z=0.7)),
                                 aspectmode="manual", aspectratio=dict(x=0.8, y=1.6, z=0.7)))
    style(fig, "The S&P 500 volatility term structure, 2011-2026", "Cboe VIX9D, VIX, VIX3M, VIX6M and VIX1Y, every fifth trading day", h=720)
    save(fig, "surface_history_3d")


def r2_chart(res):
    fig = go.Figure()
    for m, c, lab in (("har", ORANGE, "HAR"), ("mlp", TEAL, "Neural network")):
        fig.add_trace(go.Bar(x=[LABEL[s] for s in M.SERIES], y=[v * 100 for v in res["by_model"][m]["r2_vs_rw"]], name=lab, marker_color=c,
                             text=[f"{v * 100:.1f}%" for v in res["by_model"][m]["r2_vs_rw"]], textposition="outside"))
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_yaxes(title="Out-of-sample R² vs random walk (%)")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.07))
    style(fig, "How much of tomorrow's move each model explains, beyond 'no change'",
          f"Daily forecasts {res['test_period'][0]} to {res['test_period'][1]}, models refit every January on past data only", h=500)
    save(fig, "r2_vs_random_walk")


def by_year(res):
    ys = list(res["by_year"])
    fig = go.Figure([go.Scatter(x=ys, y=[res["by_year"][y][m] * 100 for y in ys], mode="lines+markers", name=lab, line=dict(color=c, width=2.4), marker=dict(size=8))
                     for m, c, lab in (("har", ORANGE, "HAR"), ("mlp", TEAL, "Neural network"))])
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_yaxes(title="R² vs random walk, all six series (%)")
    fig.update_layout(legend=dict(orientation="h", y=1.07))
    style(fig, "Year by year: when does forecasting help?", h=440)
    save(fig, "r2_by_year")


def episode(d, Y, te, pred):
    dates = d.index
    s = (dates[te + 1] >= "2020-02-10") & (dates[te + 1] <= "2020-05-29")
    t = te[s]
    x = dates[t + 1]
    fig = go.Figure([go.Scatter(x=x, y=np.exp(Y[t + 1, 1]), mode="lines", name="Actual VIX", line=dict(color=INK, width=2.6)),
                     go.Scatter(x=x, y=np.exp(Y[t, 1] + pred["har"][t, 1]), mode="lines", name="HAR forecast", line=dict(color=ORANGE, width=1.6, dash="dot")),
                     go.Scatter(x=x, y=np.exp(Y[t, 1] + pred["mlp"][t, 1]), mode="lines", name="Neural network forecast", line=dict(color=TEAL, width=1.8))])
    fig.update_yaxes(title="30-day implied vol (%)")
    fig.update_layout(legend=dict(orientation="h", y=1.07))
    style(fig, "One-day-ahead forecasts through the COVID shock", "Every forecast uses data up to the day before; the jumps themselves are not predictable", h=460)
    save(fig, "covid_forecasts")


def all_charts(d, Y, te, pred, res):
    surface3d(d); r2_chart(res); by_year(res); episode(d, Y, te, pred)
