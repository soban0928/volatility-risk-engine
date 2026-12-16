"""Capture every dashboard page from a running server, and check each one as it is captured.

Usage:
    uv run python scripts/capture_screenshots.py --base http://127.0.0.1:8000 --out DIR \
        [--widths 1440,1024,390] [--periods development,holdout] [--prefix demo]

For each page, width and period it saves a full-page JPEG and records:
- console errors;
- error states;
- horizontal overflow;
- charts wider than their container, and controls wider than their panel;
- at 1280 px and wider, tables that need horizontal scrolling (allowed on narrow screens).
A JSON summary is written beside the images, and the exit status is 1 if any check failed.

Development tooling only (Playwright with a local Chrome); never imported by the package. Run
it against the synthetic demonstration for public screenshots (docs/DEMO.md). Screenshots of
the research artifacts show derived market data and must stay private (RELEASE_HYGIENE.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PAGES = {
    "overview": ("", "[data-testid=overview-chart] canvas"),
    "forecasting": ("forecasting", "[data-testid=forecast-chart] canvas"),
    "comparison": ("comparison", "[data-testid=comparison] table"),
    "backtesting": ("backtesting", "[data-testid=backtest-chart] canvas"),
    "risk": ("risk", "[data-testid=var-chart] canvas"),
    "robustness": ("robustness", "[data-testid=robustness] table"),
    "methodology": ("methodology", "[data-testid=methodology] .prose-section"),
    "provenance": ("provenance", "[data-testid=table-pv-artifacts] table"),
}
CHROME = next(
    (
        c
        for c in (
            os.environ.get("VOLENGINE_BROWSER", ""),
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            shutil.which("google-chrome") or "",
            shutil.which("chromium") or "",
        )
        if c and Path(c).exists()
    ),
    None,
)
CHECK = """() => {
  const de = document.documentElement;
  const charts = [...document.querySelectorAll('.chart')].filter((c) => {
    const k = c.querySelector('canvas'); if (!k) return false;
    const r = c.getBoundingClientRect(), q = k.getBoundingClientRect();
    return q.width > r.width + 1 || q.right > de.clientWidth + 1;
  }).length;
  const controls = [...document.querySelectorAll('.seg, .chips, .toolbar, .fc-row')].filter((c) => {
    const p = c.closest('.panel'); if (!p) return false;
    return c.getBoundingClientRect().right > p.getBoundingClientRect().right + 1;
  }).length;
  return {
    overflow: de.scrollWidth - de.clientWidth,
    clippedControls: controls,
    scrolledTables: [...document.querySelectorAll('.table-wrap')]
      .filter((w) => w.scrollWidth > w.clientWidth + 1).length,
    errorStates: document.querySelectorAll('[data-state=error]').length,
    clippedCharts: charts,
    demoBanner: !!document.querySelector('[data-testid=demo-banner]'),
  };
}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--widths", default="1440,1024,390")
    ap.add_argument("--periods", default="development")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--quality", type=int, default=82)
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    args.out.mkdir(parents=True, exist_ok=True)
    results, failed = [], False
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**({"executable_path": CHROME} if CHROME else {}))
        for width in (int(w) for w in args.widths.split(",")):
            height = 844 if width < 600 else 900
            for period in args.periods.split(","):
                ctx = browser.new_context(
                    viewport={"width": width, "height": height}, device_scale_factor=1
                )
                page = ctx.new_page()
                errors: list[str] = []
                page.on("console", lambda m, e=errors: m.type == "error" and e.append(m.text))
                page.on("pageerror", lambda x, e=errors: e.append(str(x)))
                for name, (path, ready) in PAGES.items():
                    errors.clear()
                    t0 = time.perf_counter()
                    q = "" if period == "development" else f"?period={period}"
                    page.goto(
                        f"{args.base}/dashboard/{path}{q}".replace("/dashboard/?", "/dashboard?")
                    )
                    page.wait_for_selector(ready, timeout=30_000)
                    page.wait_for_load_state("networkidle")
                    page.wait_for_timeout(400)  # let charts finish their first layout
                    ready_s = time.perf_counter() - t0
                    check = page.evaluate(CHECK)
                    stem = "-".join(x for x in (args.prefix, name, period, str(width)) if x)
                    file = args.out / f"{stem}.jpg"
                    page.screenshot(
                        path=str(file), full_page=True, type="jpeg", quality=args.quality
                    )
                    ok = (
                        not errors
                        and check["overflow"] <= 0
                        and check["errorStates"] == 0
                        and check["clippedCharts"] == 0
                        and check["clippedControls"] == 0
                        and (width < 1280 or check["scrolledTables"] == 0)
                    )
                    failed |= not ok
                    results.append(
                        {
                            "page": name,
                            "period": period,
                            "width": width,
                            "file": file.name,
                            "ready_s": round(ready_s, 2),
                            "console_errors": list(errors),
                            **check,
                            "ok": ok,
                        }
                    )
                    print(f"{'ok ' if ok else 'BAD'} {stem}  ready {ready_s:.2f}s  {check}")
                ctx.close()
        browser.close()
    (args.out / "capture.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
