// JavaScript twin of src/forecast.py features(), har_predict() and mlp_predict(); checked by tests/parity_test.js.
(function () {
  const LAGS = 22, LONG = 252, RLAGS = 5;
  function prep(D) {
    const Y = D.dates.map((_, t) => D.series.map(s => Math.log(D.levels[s][t])));
    const r = D.spy.map((v, t) => (t ? Math.log(v) - Math.log(D.spy[t - 1]) : 0));
    return { Y, r };
  }
  const mean = (arr) => arr.reduce((s, v) => s + v, 0) / arr.length;
  function features(Y, r, t) {
    const k = Y[0].length, f = [];
    for (let j = 0; j < k; j++) for (let l = 0; l < LAGS; l++) f.push(Y[t - l][j] - Y[t - l - 1][j]);
    for (let j = 0; j < k; j++) { let s = 0; for (let i = t - LONG + 1; i <= t; i++) s += Y[i][j]; f.push(Y[t][j] - s / LONG); }
    for (let l = 0; l < RLAGS; l++) f.push(r[t - l]);
    let q = 0; for (let i = t - 21; i <= t; i++) q += r[i] * r[i];
    f.push(Math.sqrt(252 * q / 22));
    return f;
  }
  function harPredict(coefs, Y, t) {
    return coefs.map((b, j) => {
      let m5 = 0, m22 = 0;
      for (let i = t - 4; i <= t; i++) m5 += Y[i][j];
      for (let i = t - 21; i <= t; i++) m22 += Y[i][j];
      return b[0] + b[1] * Y[t][j] + b[2] * (m5 / 5) + b[3] * (m22 / 22) - Y[t][j];
    });
  }
  function mlpPredict(p, f) {
    const z0 = f.map((v, i) => (v - p.mx[i]) / p.sx[i]);
    const acc = new Array(p.my.length).fill(0);
    for (const net of p.nets) {
      let a = z0;
      const L = net.W.length;
      for (let i = 0; i < L; i++) {
        const W = net.W[i], b = net.b[i], nxt = [];
        for (let k = 0; k < b.length; k++) { let s = b[k]; for (let j = 0; j < a.length; j++) s += a[j] * W[j][k]; nxt.push(s); }
        a = i === L - 1 ? nxt : nxt.map(v => Math.max(0, v));
      }
      for (let k = 0; k < acc.length; k++) acc[k] += a[k];
    }
    return acc.map((v, k) => v / p.nets.length * p.sy[k] + p.my[k]);
  }
  (typeof window !== "undefined" ? window : globalThis).VS = { prep, features, harPredict, mlpPredict, mean };
})();
