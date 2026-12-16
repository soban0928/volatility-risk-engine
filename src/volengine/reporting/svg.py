"""Minimal deterministic SVG line charts (no plotting dependency; byte-identical reruns)."""

from __future__ import annotations

import math
from html import escape

import numpy as np
import pandas as pd

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#111111", "#8c564b")
W, H = 760, 300
LEFT, RIGHT, TOP, BOTTOM = 60, 150, 30, 40
MAX_POINTS = 1200


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    first = math.ceil(lo / step) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step) + 1)]


def line_chart(
    title: str,
    series: dict[str, pd.Series],
    *,
    log_y: bool = False,
    hlines: tuple[float, ...] = (),
    y_format: str = "{:.2f}",
    markers: dict[str, pd.Series] | None = None,
    max_points: int = MAX_POINTS,
) -> str:
    """Each series is indexed by date. Points are thinned evenly to at most ``max_points``.

    ``markers`` are drawn unthinned as small circles (for example VaR breaches).
    """
    frames = {k: v.dropna() for k, v in series.items() if len(v.dropna())}
    all_x = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in frames.values()])))
    x0, x1 = all_x[0].toordinal(), all_x[-1].toordinal()
    values = np.concatenate([v.to_numpy("float64") for v in frames.values()] + [np.array(hlines)])
    tf = np.log if log_y else (lambda a: a)
    lo, hi = float(np.min(values)), float(np.max(values))
    if log_y:
        lo, hi = math.log(lo), math.log(hi)
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def px(d: pd.Timestamp) -> float:
        return LEFT + pw * (d.toordinal() - x0) / max(x1 - x0, 1)

    def py(v: float) -> float:
        return TOP + ph * (1 - (v - lo) / (hi - lo))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="11">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{LEFT}" y="18" font-size="13" font-weight="bold">{escape(title)}</text>',
        f'<rect x="{LEFT}" y="{TOP}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>',
    ]
    ticks = _ticks(math.exp(lo), math.exp(hi)) if log_y else _ticks(lo, hi)
    for t in ticks:
        if log_y and t <= 0:
            continue
        y = py(tf(t))
        if TOP <= y <= TOP + ph:
            out.append(
                f'<line x1="{LEFT}" x2="{LEFT + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>'
            )
            label = y_format.format(t)
            out.append(f'<text x="{LEFT - 4}" y="{y + 4:.1f}" text-anchor="end">{label}</text>')
    for year in range(all_x[0].year + 1, all_x[-1].year + 1):
        d = pd.Timestamp(year=year, month=1, day=1)
        x = px(d)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{TOP}" y2="{TOP + ph}" stroke="#f2f2f2"/>')
        if (all_x[-1].year - all_x[0].year) <= 8 or year % 2 == 0:
            out.append(f'<text x="{x:.1f}" y="{TOP + ph + 14}" text-anchor="middle">{year}</text>')
    for h in hlines:
        y = py(tf(h))
        out.append(
            f'<line x1="{LEFT}" x2="{LEFT + pw}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke="#555" stroke-dasharray="4 3"/>'
        )
    for i, (name, s) in enumerate(frames.items()):
        step = max(1, math.ceil(len(s) / max_points))
        s = s.iloc[::step]
        color = PALETTE[i % len(PALETTE)]
        pts = " ".join(f"{px(d):.1f},{py(tf(v)):.1f}" for d, v in s.items())
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.2" points="{pts}"/>')
        ly = TOP + 12 + 16 * i
        out.append(
            f'<line x1="{W - RIGHT + 10}" x2="{W - RIGHT + 30}" y1="{ly - 4}" y2="{ly - 4}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        out.append(f'<text x="{W - RIGHT + 35}" y="{ly}">{escape(name)}</text>')
    for j, (name, s) in enumerate((markers or {}).items()):
        color = PALETTE[(len(frames) + j) % len(PALETTE)]
        for d, v in s.dropna().items():
            out.append(f'<circle cx="{px(d):.1f}" cy="{py(tf(v)):.1f}" r="2" fill="{color}"/>')
        ly = TOP + 12 + 16 * (len(frames) + j)
        out.append(f'<circle cx="{W - RIGHT + 20}" cy="{ly - 4}" r="3" fill="{color}"/>')
        out.append(f'<text x="{W - RIGHT + 35}" y="{ly}">{escape(name)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
