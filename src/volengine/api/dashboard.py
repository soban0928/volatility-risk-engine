"""Dashboard page, static assets (fixed allow-list) and SVG charts (``docs/API.md`` 9).

Charts are drawn from the same :class:`ResearchData` functions as the JSON
endpoints, with the existing deterministic ``reporting.svg.line_chart``.
"""

from __future__ import annotations

from html import escape
from importlib import resources

import pandas as pd

from volengine.api.artifacts import PRIMARY_MODELS
from volengine.api.data import BadRequest, NotFound, ResearchData
from volengine.reporting.svg import line_chart

LEGACY = {  # previous dashboard, kept for the views not yet redesigned
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
MEDIA = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
    "": "text/plain; charset=utf-8",  # LICENSE, NOTICE
}
VIEWS = (  # client-side routes of the redesigned dashboard (js/router.js)
    "overview",
    "forecasting",
    "comparison",
    "backtesting",
    "risk",
    "robustness",
    "methodology",
    "provenance",
)
CHARTS = ("forecast", "nav", "drawdown", "rolling_vol", "exposure", "var")
TARGET_VOL = 0.10
CACHE_MAX = 256  # rendered charts kept per application


def _static():
    return resources.files("volengine.api").joinpath("static")


def _assets() -> dict[str, str]:
    """Every file under ``static/app`` except the page itself: relative path -> media type.

    Built from the packaged directory once, so a request can only name a file that exists
    there; no request path is ever joined to a filesystem path.
    """
    out: dict[str, str] = {}

    def walk(node, prefix: str) -> None:
        for child in node.iterdir():
            rel = f"{prefix}{child.name}"
            if child.is_dir():
                walk(child, rel + "/")
            elif rel != "index.html":
                suffix = "." + child.name.rsplit(".", 1)[1] if "." in child.name else ""
                if suffix in MEDIA:
                    out[rel] = MEDIA[suffix]

    walk(_static().joinpath("app"), "")
    return out


ASSETS = _assets()


def page() -> str:
    """The redesigned dashboard (one page; the view is chosen client-side from the URL)."""
    return _static().joinpath("app", "index.html").read_text(encoding="utf-8")


def view(name: str) -> str:
    if name not in VIEWS:
        raise NotFound(f"unknown dashboard view {name!r}", list(VIEWS))
    return page()


def asset(path: str) -> tuple[bytes, str]:
    if path not in ASSETS:
        raise NotFound(f"unknown dashboard asset {path!r}", [])
    return _static().joinpath("app", *path.split("/")).read_bytes(), ASSETS[path]


def legacy_page() -> str:
    return _static().joinpath("legacy", "index.html").read_text(encoding="utf-8")


def legacy(name: str) -> tuple[str, str]:
    if name not in LEGACY:
        raise NotFound(f"unknown dashboard file {name!r}", sorted(LEGACY))
    return _static().joinpath("legacy", name).read_text(encoding="utf-8"), LEGACY[name]


def _empty(title: str, message: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="120" viewBox="0 0 760 120">'
        f'<text x="20" y="30" font-family="sans-serif" font-size="14">{escape(title)}</text>'
        f'<text x="20" y="70" font-family="sans-serif" font-size="12" fill="#666">'
        f"{escape(message)}</text></svg>"
    )


def _chart(title: str, series: dict[str, pd.Series], **kwargs) -> str:
    series = {k: v for k, v in series.items() if v.notna().any()}
    if not series:
        return _empty(title, "No stored values for this selection.")
    return line_chart(title, series, **kwargs)


def chart(
    data: ResearchData,
    name: str,
    experiment: str,
    view: str,
    asset: str,
    model: str,
    role: str,
    method: str,
) -> str:
    if name not in CHARTS:
        raise NotFound(f"unknown chart {name!r}", list(CHARTS))
    key = (name, experiment, view, asset, model, role, method)
    cache = data.chart_cache
    with data.chart_lock:
        if key in cache:
            return cache[key]
    svg = _build(data, *key)
    with data.chart_lock:
        if len(cache) >= CACHE_MAX:
            cache.clear()
        cache[key] = svg
    return svg


def _primary(model: str) -> str:
    if model not in PRIMARY_MODELS:
        raise BadRequest(f"strategy and VaR charts use primary models only; got {model}")
    return model


def _build(data, name, experiment, view, asset, model, role, method) -> str:
    dev = f"{data.period} period"
    if name == "forecast":
        asset = data.asset(asset)
        ms = data.models_for(role, [model], experiment)
        f = data.forecasts(experiment, asset, ms, None, None).set_index("origin")
        return _chart(
            f"{asset} {model} ({experiment}, {dev}): 5-session volatility, annualised",
            {
                "realised": f["realised_volatility_annualised"],
                "predicted": f["volatility_annualised"],
            },
            y_format="{:.0%}",
        )
    if name in ("nav", "drawdown", "rolling_vol"):
        names = [*PRIMARY_MODELS, "buy_hold"]
        r = data.backtest_returns(view, names, None, None)
        column = {"nav": "nav", "drawdown": "drawdown", "rolling_vol": "rolling_vol_66"}[name]
        series = {s: g.set_index("date")[column] for s, g in r.groupby("series", sort=False)}
        titles = {
            "nav": f"SPY strategies, view {view} ({dev}): net NAV (log scale)",
            "drawdown": f"SPY strategies, view {view} ({dev}): drawdown",
            "rolling_vol": f"SPY strategies, view {view} ({dev}): 66-session volatility",
        }
        kwargs = {
            "nav": {"log_y": True},
            "drawdown": {"y_format": "{:.0%}"},
            "rolling_vol": {"y_format": "{:.0%}", "hlines": (TARGET_VOL,)},
        }[name]
        return _chart(titles[name], series, **kwargs)
    if name == "exposure":
        model = _primary(model)
        r = data.backtest_returns(view, [model], None, None).set_index("date")
        return _chart(
            f"SPY {model}, view {view} ({dev}): held weight and turnover",
            {"weight": r["weight"], "turnover": r["turnover"]},
            hlines=(1.0,),
        )
    if name == "var":
        asset = data.asset(asset)
        models = [VAR_HS] if method == "hs" else [_primary(model)]
        v = data.var_series(view, asset, models, method, None, None).set_index("target")
        if v.empty:
            return _empty(f"{asset} VaR", "No stored values for this selection.")
        label = "hs" if method == "hs" else f"{model} {method}"
        return _chart(
            f"{asset} 95% one-day VaR, {label}, view {view} ({dev})",
            {"return": v["asset_return"], "-VaR": -v["var"]},
            y_format="{:.0%}",
            markers={"breach": v.loc[v["breach"], "asset_return"]},
        )
    raise NotFound(f"unknown chart {name!r}", list(CHARTS))  # pragma: no cover


VAR_HS = "hs"
