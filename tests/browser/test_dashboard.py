"""Milestone 10: browser tests of the redesigned dashboard (all eight pages and demo mode).

They drive a real browser (Playwright, development-only dependency) against the API served by
uvicorn on the loopback interface, over the same small synthetic artifacts as ``test_api.py``.
No market data and no network beyond 127.0.0.1 is used. Skipped when Playwright or a
Chromium-family browser is unavailable.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

import pytest
import yaml

from tests.conftest import CONFIG_DIR
from tests.test_api import DEV_END, PERIOD, SNAP, build_artifacts
from volengine.api.app import create_app
from volengine.api.artifacts import discover
from volengine.config import load_config

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

CHROME_CANDIDATES = (
    os.environ.get("VOLENGINE_BROWSER", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
)
CHROME = next((c for c in CHROME_CANDIDATES if c and Path(c).exists()), None)


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def base_url(tmp_path_factory):
    root = tmp_path_factory.mktemp("browser")
    cfgs = {}
    for e in ("A", "B"):
        raw = yaml.safe_load((CONFIG_DIR / f"experiment_{e.lower()}.yaml").read_text())
        raw["paths"]["artifacts_dir"] = str(root / "artifacts")
        raw["data"]["snapshot_id"] = SNAP
        path = root / f"experiment_{e.lower()}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        cfgs[e] = load_config(path)
    art = Path(cfgs["A"].paths.artifacts_dir)
    build_artifacts(art, cfgs)
    build_artifacts(art, cfgs, period="holdout")
    PERIOD.update(mode="dev", holdout=False, end=DEV_END)
    app = create_app(
        discover(cfgs["A"], cfgs["B"]), discover(cfgs["A"], cfgs["B"], period="holdout")
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Playwright driver unavailable: {exc}")
    try:
        kwargs = {"executable_path": CHROME} if CHROME else {}
        b = pw.chromium.launch(headless=True, **kwargs)
    except Exception as exc:  # pragma: no cover - environment dependent
        pw.stop()
        pytest.skip(f"no Chromium-family browser available: {exc}")
    yield b
    b.close()
    pw.stop()


class Page:
    """A page that records console errors, failed requests and every requested host."""

    def __init__(self, browser, base_url, width=1440, height=900):
        self.ctx = browser.new_context(viewport={"width": width, "height": height})
        self.page = self.ctx.new_page()
        self.base = base_url
        self.errors: list[str] = []
        self.hosts: set[str] = set()
        self.page.on("console", lambda m: m.type == "error" and self.errors.append(m.text))
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("request", lambda r: self.hosts.add(r.url.split("/")[2]))

    def goto(self, path: str):
        self.page.goto(self.base + path)
        return self.page

    def close(self):
        self.ctx.close()


@pytest.fixture
def ui(browser, base_url):
    p = Page(browser, base_url)
    yield p
    p.close()


def wait_overview(page):
    page.wait_for_selector("[data-testid=headline-metrics]")
    page.wait_for_selector("[data-testid=table-qlike] table")
    page.wait_for_selector("[data-testid=overview-chart] canvas")


def wait_forecasting(page):
    page.wait_for_selector("[data-testid=forecast-chart] canvas")
    page.wait_for_selector("[data-testid=table-metrics] table")
    page.wait_for_selector("[data-testid=model-chips]")


def series_ids(page, testid="forecast-chart"):
    return page.evaluate(
        "(t) => echarts.getInstanceByDom(document.querySelector(`[data-testid=${t}]`))"
        ".getOption().series.map((s) => s.id).filter(Boolean)",
        testid,
    )


# --------------------------------------------------------------------- tests


def test_overview_shows_api_values(ui, base_url):
    page = ui.goto("/dashboard")
    wait_overview(page)
    api = page.evaluate("fetch('/models/metrics').then((r) => r.json())")
    spy = next(r for r in api["metrics"] if r["ticker"] == "SPY" and r["model"] == "xgb_full")
    strip = page.inner_text("[data-testid=headline-metrics]")
    assert f"{spy['qlike']:.4f}" in strip
    assert page.inner_text("[data-testid=period-badge]").lower().startswith("development")
    # The synthetic artifacts are not the ones the findings text was checked against, so the
    # narrative must be withheld rather than shown beside unrelated numbers.
    assert "Narrative withheld" in page.inner_text("main")
    assert page.locator("[data-testid=conclusion]").count() == 0
    assert ui.errors == []


def test_navigation_and_history(ui):
    page = ui.goto("/dashboard")
    wait_overview(page)
    page.click("nav a[data-view=forecasting]")
    wait_forecasting(page)
    assert page.url.endswith("/dashboard/forecasting")
    assert page.locator("nav a[aria-current=page]").inner_text().startswith("Forecasting")
    page.click("nav a[data-view=backtesting]")
    page.wait_for_selector("[data-testid=backtest-chart] canvas")
    page.go_back()
    wait_forecasting(page)
    page.go_back()
    wait_overview(page)
    assert page.url.endswith("/dashboard")
    page.go_forward()
    wait_forecasting(page)
    assert ui.errors == []


def test_period_and_experiment_selection(ui):
    page = ui.goto("/dashboard")
    wait_overview(page)
    page.click("[data-testid=period] button[data-value=holdout]")
    page.wait_for_function("location.search.includes('period=holdout')")
    wait_overview(page)
    assert page.inner_text("[data-testid=period-badge]").lower().startswith("holdout")
    assert "holdout" in page.get_attribute("#period-strip", "class")
    page.click("[data-testid=experiment] button[data-value=B]")
    page.wait_for_function("location.search.includes('experiment=B')")
    wait_overview(page)
    # Reload restores the selection from the URL.
    page.reload()
    wait_overview(page)
    pressed = page.get_attribute("[data-testid=experiment] button[data-value=B]", "aria-pressed")
    assert pressed == "true"
    assert ui.errors == []


def test_asset_selection_and_model_toggles(ui):
    page = ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    assert set(series_ids(page)) >= {"realised", "f-xgb_full", "f-har", "e-xgb_full"}
    page.select_option("[data-testid=asset]", "XLF")
    page.wait_for_function("location.search.includes('asset=XLF')")
    wait_forecasting(page)
    assert "XLF" in page.inner_text("#page-crumb")
    page.click("[data-testid=model-chips] button[data-model=har]")
    page.wait_for_function("location.search.includes('models=')")
    assert page.get_attribute("[data-model=har]", "aria-pressed") == "false"
    assert "f-har" not in series_ids(page) and "e-har" not in series_ids(page)
    # The last visible model cannot be hidden.
    for m in ("xgb_full", "garch", "ewma", "rw"):
        page.click(f"[data-testid=model-chips] button[data-model={m}]")
    assert page.get_attribute("[data-model=rw]", "aria-pressed") == "true"
    assert [s for s in series_ids(page) if s.startswith("f-")] == ["f-rw"]
    assert ui.errors == []


def test_date_range_presets_inputs_and_zoom(ui):
    page = ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    origins = page.evaluate(
        "echarts.getInstanceByDom(document.querySelector('[data-testid=forecast-chart]'))"
        ".getOption().xAxis[0].data"
    )
    page.click("[data-testid=range-presets] button[data-value='3m']")
    page.wait_for_function("location.search.includes('start=')")
    assert f"start={origins[-63]}" in page.url
    assert page.input_value("[data-testid=range-start]") == origins[-63]
    # Typed dates update the URL and the chart zoom.
    page.fill("[data-testid=range-start]", origins[10])
    page.dispatch_event("[data-testid=range-start]", "change")
    page.fill("[data-testid=range-end]", origins[40])
    page.dispatch_event("[data-testid=range-end]", "change")
    page.wait_for_function(f"location.search.includes('end={origins[40]}')")
    zoom = page.evaluate(
        "echarts.getInstanceByDom(document.querySelector('[data-testid=forecast-chart]'))"
        ".getOption().dataZoom[0]"
    )
    assert round(zoom["startValue"]) == 10 and round(zoom["endValue"]) == 40
    assert page.inner_text("[data-testid=range-count]").startswith("31 ")
    # A plain wheel scrolls the page; Shift + wheel zooms and writes the range to the URL.
    box = page.locator("[data-testid=forecast-chart]").bounding_box()
    before = page.url
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 3)
    page.keyboard.down("Shift")
    page.mouse.wheel(0, 400)
    page.keyboard.up("Shift")
    page.wait_for_function(f"location.href !== {before!r}")
    assert ui.errors == []


def test_tooltip_distinguishes_origin_and_window(ui):
    page = ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    box = page.locator("[data-testid=forecast-chart]").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.3)
    page.wait_for_selector(".tt-head")
    head = page.inner_text(".tt-head")
    sub = page.inner_text(".tt-sub")
    assert head.startswith("Origin ") and "close" in head
    assert sub.startswith("Realised over ")


def test_error_and_loading_states(ui):
    page = ui.page

    def fail(route):
        route.fulfill(status=500, body='{"detail":"boom"}', content_type="application/json")

    page.route("**/models/metrics*", fail)
    ui.goto("/dashboard")
    page.wait_for_selector("[data-testid=headline] [data-state=error]")
    assert "boom" in page.inner_text("[data-testid=headline] [data-state=error]")
    page.unroute("**/models/metrics*")

    def slow(route):
        time.sleep(0.6)
        route.continue_()

    page.route("**/models/metrics*", slow)
    page.click("[data-testid=headline] [data-state=error] button")
    page.wait_for_selector("[data-testid=headline] [data-state=loading]")
    page.wait_for_selector("[data-testid=headline-metrics]")
    page.unroute("**/models/metrics*")
    # Errors from the API are expected here; nothing else may be logged.
    assert all("500" in e for e in ui.errors)


PAGES = {
    "": "[data-testid=overview-chart] canvas",
    "forecasting": "[data-testid=forecast-chart] canvas",
    "comparison": "[data-testid=comparison] table",
    "backtesting": "[data-testid=backtest-chart] canvas",
    "risk": "[data-testid=var-chart] canvas",
    "robustness": "[data-testid=robustness] table",
    "methodology": "[data-testid=methodology] .prose-section",
    "provenance": "[data-testid=table-pv-artifacts] table",
}


def wait_page(page, view):
    page.wait_for_selector(PAGES[view])
    page.wait_for_load_state("networkidle")


def test_every_page_renders_without_errors_or_pending_tags(ui):
    page = ui.goto("/dashboard")
    wait_overview(page)
    nav = page.inner_text("nav")
    assert "Pending" not in nav and "Previous dashboard" not in nav
    assert page.locator("nav a[href='/dashboard/legacy']").count() == 0
    for view in PAGES:
        for period in ("development", "holdout"):
            page.goto(f"{ui.base}/dashboard/{view}?period={period}")
            wait_page(page, view)
            assert page.locator("[data-state=error]").count() == 0, (view, period)
            assert page.locator("[data-testid=demo-banner]").count() == 0
    assert ui.errors == []


def test_unknown_view_is_not_found(ui):
    response = ui.page.goto(ui.base + "/dashboard/nonexistent")
    assert response.status == 404


def test_backtest_panels_are_linked_and_target_line_is_stored(ui):
    page = ui.goto("/dashboard/backtesting")
    wait_page(page, "backtesting")
    opt = page.evaluate(
        "(() => { const o = echarts.getInstanceByDom(document.querySelector("
        "'[data-testid=backtest-chart]')).getOption();"
        " return {grids: o.grid.length, zoomAxes: o.dataZoom[0].xAxisIndex,"
        " target: (o.series.find((s) => s.id === 'target') || {}).markLine,"
        " ids: o.series.map((s) => s.id)}; })()"
    )
    assert opt["grids"] == 4 and opt["zoomAxes"] == [0, 1, 2, 3]
    summary = page.evaluate("fetch('/backtest/summary').then((r) => r.json())")
    if summary["strategy"]:  # the target line is drawn only from the stored setting
        assert opt["target"]["data"][0]["yAxis"] == summary["strategy"]["target_vol"]
    else:
        assert opt["target"] is None
    assert "nav-buy_hold" in opt["ids"] and not any(i.startswith("nav-const_") for i in opt["ids"])
    page.click("[data-testid=toggle-consts]")
    page.wait_for_function("location.search.includes('bench=const')")
    ids = series_ids(page, "backtest-chart")
    assert "nav-const_xgb_full" in ids
    # The statistics table shows the stored rows: one per stored primary strategy, with the
    # served Sharpe ratio (two decimals, true minus sign).
    stored = [
        r for r in summary["stats"] if r["series"] in ("rw", "ewma", "har", "garch", "xgb_full")
    ]
    table = page.inner_text("[data-testid=table-bt-stats]")
    assert page.locator("[data-testid=table-bt-stats] tbody tr").count() >= len(stored)
    for r in stored:
        assert f"{abs(r['sharpe']):.2f}" in table
    assert ui.errors == []


def test_var_breach_markers_match_stored_flags(ui):
    page = ui.goto("/dashboard/risk")
    wait_page(page, "risk")
    asset = page.evaluate("new URLSearchParams(location.search).get('asset') || 'SPY'")
    stored = page.evaluate(
        f"fetch('/risk/var/{asset}?model=xgb_full&method=fhs&view=A&limit=50000')"
        ".then((r) => r.json()).then((d) => d.items.filter((x) => x.breach).map((x) => x.target))"
    )
    drawn = page.evaluate(
        "(() => { const o = echarts.getInstanceByDom(document.querySelector("
        "'[data-testid=var-chart]')).getOption(); const x = o.xAxis[0].data;"
        " return o.series.find((s) => s.id === 'breaches').data.map((d) => x[d[0]]); })()"
    )
    assert drawn == stored
    cov = page.evaluate("fetch('/risk/var/coverage').then((r) => r.json())")
    breach_rule = ((cov.get("conventions") or {}).get("tests") or {}).get("breach")
    if breach_rule:  # the stored rule is quoted verbatim
        assert breach_rule in page.inner_text("[data-testid=risk]")
    assert "below \u2212VaR" in page.inner_text("[data-testid=risk]")
    page.click("[data-testid=var-method] button[data-value=hs]")
    page.wait_for_function("location.search.includes('method=hs')")
    page.wait_for_selector("[data-testid=var-chart] canvas")
    assert ui.errors == []


def test_robustness_marks_lag_zero_as_not_executable(ui):
    page = ui.goto("/dashboard/robustness")
    wait_page(page, "robustness")
    if page.locator("[data-testid=grid-lag]").count():
        page.click("[data-testid=grid-lag] button[data-value='0']")
        assert "cannot be executed" in page.inner_text("[data-testid=rb-grid]")
    page.goto(f"{ui.base}/dashboard/robustness?period=holdout")
    wait_page(page, "robustness")
    assert "Development period only" in page.inner_text("[data-testid=rb-grid]")
    assert ui.errors == []


def test_provenance_integrity_check_and_copyable_ids(ui):
    page = ui.goto("/dashboard/provenance")
    wait_page(page, "provenance")
    page.click("[data-testid=run-integrity]")
    page.wait_for_selector("[data-testid=integrity-verdict]")
    verdict = page.inner_text("[data-testid=integrity-verdict]")
    served = page.evaluate("fetch('/provenance/integrity').then((r) => r.json())")
    assert served["mismatches"] == 0
    assert ("All hashes match" in verdict) == served["ok"]
    assert f"{served['files_checked']} files" in verdict.replace(",", "")
    full = page.get_attribute("[data-testid=pv-snapshot] .ident code", "title")
    assert full and len(full) > 8
    assert page.locator("[data-testid=pv-snapshot] .ident .copy").count() >= 1
    assert ui.errors == []


def test_log_scale_keeps_every_observation(ui):
    page = ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    js = (
        "(() => { const o = echarts.getInstanceByDom(document.querySelector("
        "'[data-testid=forecast-chart]')).getOption();"
        " return {type: o.yAxis[0].type, n: o.series.find((s) => s.id === 'realised').data"
        ".filter((v) => v !== null && v !== undefined).length}; })()"
    )
    linear = page.evaluate(js)
    assert linear["type"] == "value"
    page.click("[data-testid=scale] button[data-value=log]")
    page.wait_for_function("location.search.includes('scale=log')")
    log = page.evaluate(js)
    assert log["type"] == "log" and log["n"] == linear["n"]
    assert ui.errors == []


@pytest.mark.parametrize("size", [(1440, 900), (1920, 1080), (1024, 768), (390, 844)])
def test_responsive_layout_has_no_horizontal_overflow(browser, base_url, size):
    p = Page(browser, base_url, *size)
    try:
        for view in PAGES:
            page = p.goto(f"/dashboard/{view}?period=holdout")
            wait_page(page, view)
            path = view or "overview"
            overflow = page.evaluate(
                "document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            assert overflow <= 0, f"{path} overflows by {overflow}px at {size}"
            # Every chart canvas fits inside its container (no clipped axes or legends).
            fits = page.evaluate(
                "[...document.querySelectorAll('.chart')].every((c) => {"
                " const r = c.getBoundingClientRect(); const k = c.querySelector('canvas');"
                " if (!k) return true; const q = k.getBoundingClientRect();"
                " return q.width <= r.width + 1"
                " && q.right <= document.documentElement.clientWidth + 1; })"
            )
            assert fits
        assert p.errors == []
    finally:
        p.close()


def test_chart_resizes_with_the_sidebar(ui):
    page = ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    js = "document.querySelector('[data-testid=forecast-chart] canvas').clientWidth"
    before = page.evaluate(js)
    page.click("[data-testid=menu-toggle]")
    page.wait_for_function(f"{js} > {before + 100}")
    assert page.get_attribute("[data-testid=menu-toggle]", "aria-expanded") == "false"


def test_works_offline_with_local_assets_only(ui, base_url):
    page = ui.page
    host = base_url.split("/")[2]

    def local_only(route):
        if route.request.url.split("/")[2] == host:
            route.continue_()
        else:
            route.abort()

    page.route("**/*", local_only)
    ui.goto("/dashboard/forecasting")
    wait_forecasting(page)
    assert ui.hosts == {host}
    loaded = page.evaluate(
        "Promise.all([document.fonts.load('14px Inter'),"
        " document.fonts.load('13px \"IBM Plex Mono\"')]).then((r) => r.map((x) => x.length))"
    )
    assert loaded == [1, 1]
    assert page.evaluate("typeof echarts.version") == "string"
    assert ui.errors == []


def test_keyboard_navigation_and_focus(ui):
    page = ui.goto("/dashboard")
    wait_overview(page)
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.className") == "skip-link"
    # Reach the Holdout button by keyboard and activate it.
    for _ in range(40):
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.dataset.value") == "holdout":
            break
    outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle")
    assert outline != "none"
    page.keyboard.press("Enter")
    page.wait_for_function("location.search.includes('period=holdout')")
    # Model chips toggle with the space bar.
    page.goto(page.url.replace("/dashboard?", "/dashboard/forecasting?"))
    wait_forecasting(page)
    page.focus("[data-testid=model-chips] button[data-model=ewma]")
    page.keyboard.press("Space")
    assert page.get_attribute("[data-model=ewma]", "aria-pressed") == "false"
    assert page.evaluate("document.activeElement.dataset.model") == "ewma"  # focus kept
    assert ui.errors == []


def test_legacy_dashboard_still_served(ui):
    page = ui.goto("/dashboard/legacy")
    page.wait_for_selector("#findings")
    assert ui.errors == []


# ------------------------------------------------------------------ demo mode


@pytest.fixture(scope="module")
def demo_url(tmp_path_factory):
    """The same small artifacts served as if they were the synthetic demonstration.

    Demo detection reads the snapshot manifest (volengine.demo.is_synthetic); building the
    real demonstration takes minutes, so it is exercised separately (tests/test_demo.py) and
    here only the flag is forced, to check how every page presents demonstration data.
    """
    from unittest import mock

    import volengine.api.app as api_app

    root = tmp_path_factory.mktemp("browser-demo")
    cfgs = {}
    for e in ("A", "B"):
        raw = yaml.safe_load((CONFIG_DIR / f"experiment_{e.lower()}.yaml").read_text())
        raw["paths"]["artifacts_dir"] = str(root / "artifacts")
        raw["data"]["snapshot_id"] = SNAP
        path = root / f"experiment_{e.lower()}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        cfgs[e] = load_config(path)
    build_artifacts(Path(cfgs["A"].paths.artifacts_dir), cfgs)
    PERIOD.update(mode="dev", holdout=False, end=DEV_END)
    with mock.patch.object(api_app, "is_synthetic", lambda m: True):
        app = create_app(discover(cfgs["A"], cfgs["B"]))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_demo_banner_on_every_page_and_no_research_narrative(browser, demo_url):
    p = Page(browser, demo_url)
    try:
        for view in PAGES:
            page = p.goto(f"/dashboard/{view}")
            wait_page(page, view)
            assert page.locator("[data-testid=demo-banner]").is_visible(), view
            assert page.title().startswith("[Synthetic demo]")
            assert page.locator("[data-state=error]").count() == 0, view
        page = p.goto("/dashboard")
        wait_overview(page)
        main = page.inner_text("main")
        assert "synthetic demonstration" in main.lower() and "Narrative withheld" not in main
        page = p.goto("/dashboard/provenance")
        wait_page(page, "provenance")
        assert "No research tags" in page.inner_text("[data-testid=pv-governance]")
        assert p.errors == []
    finally:
        p.close()
