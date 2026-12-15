"""Film the LinkedIn demo from the built app: outputs/demo.mp4 (1920x1080, 30 fps, silent, captions drawn in the page).

    python src/video.py          # needs playwright (chromium) and ffmpeg; run src/run.py first

Each scene is drawn frame by frame, screenshotted as JPEG and piped into ffmpeg; scenes are joined with the concat demuxer."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1920, 1080, 30
VW, VH = 1536, 864   # filmed at 80% and scaled up, so text stays readable on a phone
ENC = ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS)]
CDN = {"https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js": "PLOTLY_JS"}
CAPTION_CSS = """
#cap{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);background:rgba(31,36,48,.92);color:#fff;font:600 26px Calibri,Carlito,Arial;
padding:14px 28px;border-radius:12px;z-index:99;box-shadow:0 6px 24px rgba(0,0,0,.25);white-space:nowrap}
#cap:empty{display:none}
#cap b{color:#7FD3DE}
"""


def card(title, lines, foot):
    return f"""<html><body style="margin:0;width:{VW}px;height:{VH}px;background:#1F2430;color:#fff;font-family:Calibri,Carlito,Arial;
display:flex;flex-direction:column;justify-content:center;padding:0 120px;box-sizing:border-box">
<div style="font-size:24px;color:#7FD3DE;font-weight:700;letter-spacing:1px">{foot}</div>
<div style="font-size:64px;font-weight:700;margin:18px 0 30px;line-height:1.05">{title}</div>
{''.join(f'<div style="font-size:31px;color:#D5DAE3;margin:10px 0">{l}</div>' for l in lines)}
</body></html>"""


def picture(path, caption):
    return f"""<html><body style="margin:0;width:{VW}px;height:{VH}px;background:#fff;display:flex;align-items:center;justify-content:center">
<img src="{Path(path).resolve().as_uri()}" style="max-width:{VW - 120}px;max-height:{VH - 110}px"><div id="cap">{caption}</div>
<style>{CAPTION_CSS}</style></body></html>"""


class Scene:
    def __init__(self, page, tmp, name):
        self.page, self.name = page, name
        self.path, self.part = tmp / f"{name}.mp4", tmp / f"{name}.part.mp4"
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                                      "-vf", f"scale={W}:{H}:flags=lanczos", *ENC, str(self.part)], stdin=subprocess.PIPE)

    def frame(self, n=1):
        b = self.page.screenshot(type="jpeg", quality=92)
        for _ in range(n):
            self.proc.stdin.write(b)

    def hold(self, seconds):
        self.frame(int(seconds * FPS))

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {self.name}")
        self.part.rename(self.path)
        return self.path


def ease(t):
    return t * t * (3 - 2 * t)


def slide(page, value):
    page.evaluate("v => { const e = document.getElementById('day'); e.value = v; e.dispatchEvent(new Event('input')); }", value)


def main():
    from playwright.sync_api import sync_playwright
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    app_d = json.loads((ROOT / "outputs" / "app_data.json").read_text())
    html = (ROOT / "outputs" / "vol_forecaster.html").read_text(encoding="utf-8")
    for url, env in CDN.items():
        if os.environ.get(env):
            html = html.replace(url, Path(os.environ[env]).resolve().as_uri())
    html = html.replace("</style>", CAPTION_CSS + "</style>").replace("<body>", "<body><div id='cap'></div>")
    tmp = Path(tempfile.mkdtemp())
    app = tmp / "app.html"
    app.write_text(html, encoding="utf-8")
    har, mlp = m["by_model"]["har"], m["by_model"]["mlp"]
    files = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("BP") or None)
        page = b.new_page(viewport={"width": VW, "height": VH})
        cap = lambda s: page.evaluate("t => document.getElementById('cap').innerHTML = t", s)
        page.set_content(card("Can a neural network forecast tomorrow's volatility surface?", [f"S&P 500 implied vol from 9 days to 1 year, plus SKEW, {m['test_days']:,} out-of-sample days.",
                                                                                            "Network vs HAR vs 'tomorrow equals today'."], "PORTFOLIO PROJECT 59"))
        s = Scene(page, tmp, "01_title"); s.hold(3.5); files.append(s.close())
        page.set_content(picture(ROOT / "outputs" / "charts" / "surface_history_3d.png", "<b>1</b> &nbsp;Sixteen years of the S&P 500 volatility term structure"))
        page.wait_for_timeout(300)
        s = Scene(page, tmp, "02_surface"); s.hold(4.0); files.append(s.close())
        page.goto(app.as_uri()); page.wait_for_timeout(1200)
        dates = app_d["dates"]
        days = [t for t in range(app_d["start"], len(dates) - 1) if int(dates[t + 1][:4]) >= app_d["first_test"]]
        i0 = next(i for i, t in enumerate(days) if dates[t] >= "2020-02-14")
        slide(page, i0); page.wait_for_timeout(100)
        s = Scene(page, tmp, "03_covid")
        cap("<b>2</b> &nbsp;Each day, every model forecasts tomorrow's whole term structure from data up to today")
        for k in range(0, 26):
            slide(page, i0 + k); page.wait_for_timeout(40); s.frame(int(0.25 * FPS))
        s.hold(1.0); files.append(s.close())
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)"); page.wait_for_timeout(200)
        s = Scene(page, tmp, "04_record")
        cap(f"<b>3</b> &nbsp;HAR removes {har['r2_vs_rw'][0] * 100:.1f}% of the error at 9 days; the network is no better than 'no change'")
        s.hold(5.0); files.append(s.close())
        page.set_content(picture(ROOT / "outputs" / "charts" / "covid_forecasts.png", "<b>4</b> &nbsp;In March 2020 every model trails the jumps: they are news, not patterns"))
        page.wait_for_timeout(300)
        s = Scene(page, tmp, "05_covid_chart"); s.hold(4.5); files.append(s.close())
        page.set_content(card("<span style='font-size:52px'>github.com/tomasalarcon10/<br>neural-vol-surface-forecaster</span>",
                              ["Walk-forward, refit every January, no look-ahead",
                               "Neural network ensemble vs HAR vs random walk, Diebold-Mariano tests",
                               "Python model and browser twin, parity-tested"], "OPEN SOURCE"))
        s = Scene(page, tmp, "09_end"); s.hold(4.0); files.append(s.close())
        b.close()
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{f}'\n" for f in files))
    out, part = ROOT / "outputs" / "demo.mp4", ROOT / "outputs" / "demo.part.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(part)], check=True)
    part.replace(out)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    print(main())
