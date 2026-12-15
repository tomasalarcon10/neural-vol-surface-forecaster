// app/engine.js against src/forecast.py (outputs/parity_cases.json), then the built page in Chromium.
const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..");
eval(fs.readFileSync(path.join(root, "app/engine.js"), "utf8"));
const VS = globalThis.VS;
const D = JSON.parse(fs.readFileSync(path.join(root, "outputs/app_data.json"), "utf8"));
const P = JSON.parse(fs.readFileSync(path.join(root, "outputs/parity_cases.json"), "utf8"));
const { Y, r } = VS.prep(D);
let n = 0, bad = 0, worst = 0;
const cmp = (a, b, w) => { n++; const d = Math.abs(a - b); worst = Math.max(worst, d); if (!(d <= 1e-9)) { bad++; if (bad < 6) console.log("mismatch", w, a, b); } };
P.features.forEach((f, i) => VS.features(Y, r, P.t[i]).forEach((v, j) => cmp(v, f[j], "feature")));
P.t.forEach((t, i) => {
  const y = D.dates[t + 1].slice(0, 4);
  VS.harPredict(D.params.har[y], Y, t).forEach((v, j) => cmp(v, P.har[i][j], "har"));
  VS.mlpPredict(D.params.mlp[y], VS.features(Y, r, t)).forEach((v, j) => cmp(v, P.mlp[i][j], "mlp"));
});
console.log(`engine parity: ${P.t.length} forecast days (features, HAR, network), ${n} values, worst gap ${worst.toExponential(2)}, ${bad} mismatches`);
(async () => {
  const { chromium } = require("playwright");
  const b = await chromium.launch(process.env.BP ? { executablePath: process.env.BP } : {});
  const p = await b.newPage({ viewport: { width: 1400, height: 900 } });
  const errs = []; p.on("pageerror", e => errs.push(String(e)));
  if (process.env.PLOTLY_JS) await p.route(/cdnjs/, r => r.fulfill({ path: process.env.PLOTLY_JS, contentType: "text/javascript" }));
  await p.goto("file://" + path.join(root, "outputs/vol_forecaster.html"));
  await p.waitForTimeout(1000);
  const t = P.t[10];
  await p.$eval("#day", (e, t) => { e.value = t; e.dispatchEvent(new Event("input")); }, P.t.indexOf(t) * 40);
  await p.waitForTimeout(200);
  const shown = await p.$eval("#m_vix", e => e.textContent), d0 = await p.$eval("#d0", e => e.textContent);
  const tt = D.dates.indexOf(d0), y = D.dates[tt + 1].slice(0, 4);
  const want = (VS.mlpPredict(D.params.mlp[y], VS.features(Y, r, tt))[1] * 100).toFixed(2);
  console.log(`browser: ${d0} network VIX forecast shows ${shown}, engine ${want}; ${errs.length} page errors`);
  await b.close();
  const ok = bad === 0 && shown === want && errs.length === 0;
  console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
})();
