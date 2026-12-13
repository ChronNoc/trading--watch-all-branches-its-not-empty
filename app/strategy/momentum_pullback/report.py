"""The written report: Markdown for the repository and a self-contained HTML page for the browser.

Both carry the same facts (section 7 of the task). Trade review plots are SVG: candles with the
resting-liquidity heatmap behind them, the entry, the initial stop and the trailing-stop path,
and the NQ delta per candle beneath.
"""

from __future__ import annotations

import html
import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from app.strategy.momentum_pullback.candles import build_candles
from app.strategy.momentum_pullback.config import StrategyConfig
from app.strategy.momentum_pullback.data import NS, DayData
from app.strategy.momentum_pullback.engine import Trade
from app.strategy.momentum_pullback.experiments import TimeframeReport
from app.strategy.momentum_pullback.features import heatmap_grid
from app.strategy.momentum_pullback.metrics import Metrics, breakdown, capped_rule_stats

TICK = Decimal("0.25")
METRIC_HEADERS = ["Trades", "Win %", "Avg win $", "Avg loss $", "Exp $", "Exp R", "PF", "Net $",
                  "Max DD $", "Sortino", "Longest losing streak", "Days positive %", "Days at 1% stop %", "Composite"]


@dataclass(slots=True)
class ReportMeta:
    """What the run used, for the report header."""

    source: str                      # "databento" or "synthetic"
    first_day: str
    last_day: str
    day_count: int
    split_days: tuple[int, int, int]
    split_spans: tuple[str, str, str]
    command: str
    skipped: list[str] = field(default_factory=list)
    generated: str = ""
    data_notes: list[str] = field(default_factory=list)   # which owned source each day came from
    mnq_flow_days: int = 0                                 # days whose order flow came from MNQ (no NQ owned)


def _price(ticks: int | Decimal) -> str:
    return f"{Decimal(ticks) * TICK:.2f}"


def metric_cells(m: Metrics | None) -> list[str]:
    """One metrics row as display strings."""
    if m is None:
        return ["-"] * len(METRIC_HEADERS)
    return [str(m.trades), f"{m.win_rate * 100:.1f}", f"{m.avg_win:.2f}", f"{m.avg_loss:.2f}", f"{m.expectancy_usd:.2f}",
            f"{m.expectancy_r:.3f}", f"{m.profit_factor:.2f}", f"{m.net_pnl:.2f}", f"{m.max_drawdown_usd:.2f}",
            f"{m.sortino:.2f}", str(m.longest_losing_streak),
            f"{m.pct_days_positive:.1f}" if m.days else "-", f"{m.pct_days_loss_limit:.1f}" if m.days else "-",
            f"{m.composite:.3f}"]


def _clock(day: DayData, second: int, tz: str) -> str:
    moment = datetime.fromtimestamp(day.session_start_ns // NS + second, tz=ZoneInfo(tz))
    return moment.strftime("%H:%M:%S")


def _tf_name(timeframe: int) -> str:
    return f"{timeframe // 60}-minute"


# --------------------------------------------------------------------------- SVG


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def equity_svg(segments: list[tuple[str, list[Decimal]]], width: int = 760, height: int = 220) -> str:
    """Cumulative net P&L across consecutive splits, one colour per split."""
    values = [Decimal("0")]
    marks: list[tuple[int, str]] = []
    for label, nets in segments:
        marks.append((len(values) - 1, label))
        for net in nets:
            values.append(values[-1] + net)
    lo, hi = float(min(values)), float(max(values))
    if hi - lo < 1:
        hi, lo = hi + 1, lo - 1
    pad_l, pad_r, pad_t, pad_b = 64, 12, 14, 26
    n = max(len(values) - 1, 1)

    def x(i: int) -> float:
        return pad_l + (width - pad_l - pad_r) * i / n

    def y(v: float) -> float:
        return pad_t + (height - pad_t - pad_b) * (hi - v) / (hi - lo)

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Cumulative net P&amp;L by trade">']
    for frac in (0, 0.5, 1):
        v = lo + (hi - lo) * frac
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" style="stroke:var(--rule,#2a2f3a);stroke-width:1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y(v) + 4:.1f}" text-anchor="end" style="fill:var(--muted,#8a93a6);font-size:11px">${v:,.0f}</text>')
    parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(0):.1f}" y2="{y(0):.1f}" style="stroke:var(--muted,#8a93a6);stroke-dasharray:3 3"/>')
    colours = ["var(--c1,#5b8cff)", "var(--c2,#a78bfa)", "var(--c3,#f59e0b)"]
    for index, (start, label) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(values) - 1
        points = " ".join(f"{x(i):.1f},{y(float(values[i])):.1f}" for i in range(start, end + 1))
        parts.append(f'<polyline points="{points}" style="fill:none;stroke:{colours[index % 3]};stroke-width:2"/>')
        parts.append(f'<text x="{x(start) + 4:.1f}" y="{height - 8}" style="fill:{colours[index % 3]};font-size:11px">{_esc(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def trade_svg(day: DayData, trade: Trade, config: StrategyConfig, width: int = 760) -> str:
    """Candles + heatmap, entry / stop / trail path and the NQ delta of one trade."""
    tf = trade.timeframe
    candles = build_candles(day, tf)
    pad = config.report.plot_padding_candles
    first = max(0, trade.ref_index - pad // 2)
    last = min(candles.count - 1, candles.index_at(trade.exit_second) + pad // 2)
    span_s = (last - first + 1) * tf
    t0 = first * tf
    stops = [stop for _, stop in trade.stop_path]
    lo = min(int(candles.low[first : last + 1].min()), trade.exit_px, *stops) - 4
    hi = max(int(candles.high[first : last + 1].max()), trade.exit_px, *stops) + 4
    pad_l, pad_r = 62, 10
    price_h, delta_h, gap = 260, 70, 18
    height = price_h + gap + delta_h + 24
    inner_w = width - pad_l - pad_r

    def x(second: float) -> float:
        return pad_l + inner_w * (second - t0) / span_s

    def y(ticks: float) -> float:
        return 8 + (price_h - 16) * (hi - ticks) / max(hi - lo, 1)

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Trade on {trade.day}">']
    if day.has_book:
        grid, g_lo, g_hi = heatmap_grid(day, t0, t0 + span_s)
        basis = int(np.median(day.basis[t0 : t0 + span_s]))
        cw = inner_w / (last - first + 1)
        per = grid.reshape(grid.shape[0], last - first + 1, tf).mean(axis=2)
        top = float(np.percentile(per[per > 0], 98)) if (per > 0).any() else 1.0
        row_h = (price_h - 16) / max(hi - lo, 1)
        for row in range(per.shape[0]):
            price = g_hi - row - basis
            if not lo <= price <= hi:
                continue
            for col in range(per.shape[1]):
                value = per[row, col]
                if value <= 0:
                    continue
                alpha = min(1.0, (value / top) ** 0.5) * 0.55
                out.append(f'<rect x="{pad_l + col * cw:.1f}" y="{y(price) - row_h / 2:.1f}" width="{cw:.1f}" height="{row_h:.1f}" style="fill:var(--heat,#5b8cff);opacity:{alpha:.2f}"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1):
        ticks = lo + (hi - lo) * frac
        out.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(ticks):.1f}" y2="{y(ticks):.1f}" style="stroke:var(--rule,#2a2f3a);stroke-width:1"/>')
        out.append(f'<text x="{pad_l - 6}" y="{y(ticks) + 4:.1f}" text-anchor="end" style="fill:var(--muted,#8a93a6);font-size:11px">{_price(round(ticks))}</text>')
    body_w = max(2.0, inner_w / (last - first + 1) * 0.6)
    for k in range(first, last + 1):
        cx = x(k * tf + tf / 2)
        o, h, l, c = (int(v[k]) for v in (candles.open, candles.high, candles.low, candles.close))
        colour = "var(--up,#10b981)" if c >= o else "var(--down,#ef4444)"
        out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(h):.1f}" y2="{y(l):.1f}" style="stroke:{colour};stroke-width:1"/>')
        top_b, bottom_b = y(max(o, c)), y(min(o, c))
        out.append(f'<rect x="{cx - body_w / 2:.1f}" y="{top_b:.1f}" width="{body_w:.1f}" height="{max(1.0, bottom_b - top_b):.1f}" style="fill:{colour}"/>')
        if k == trade.ref_index:
            out.append(f'<text x="{cx:.1f}" y="{y(h) - 5:.1f}" text-anchor="middle" style="fill:var(--ink,#e8eaee);font-size:11px">ref</text>')
    lvl = trade.liquidity_level
    out.append(f'<line x1="{x(trade.ref_index * tf):.1f}" x2="{x(trade.exit_second):.1f}" y1="{y(lvl):.1f}" y2="{y(lvl):.1f}" style="stroke:var(--ink,#e8eaee);stroke-dasharray:4 3;opacity:.6"/>')
    path = trade.stop_path + [(trade.exit_second, trade.stop_path[-1][1])]
    pts = []
    for (s, stop), (s_next, _) in zip(path, path[1:]):
        pts += [f"{x(s):.1f},{y(stop):.1f}", f"{x(s_next):.1f},{y(stop):.1f}"]
    out.append(f'<polyline points="{" ".join(pts)}" style="fill:none;stroke:var(--accent,#f59e0b);stroke-width:2"/>')
    ex, ey = x(trade.entry_second), y(trade.entry_px)
    arrow = -1 if trade.direction < 0 else 1
    out.append(f'<path d="M{ex - 6:.1f},{ey - 9 * arrow:.1f} L{ex + 6:.1f},{ey - 9 * arrow:.1f} L{ex:.1f},{ey:.1f} Z" style="fill:var(--ink,#e8eaee)"/>')
    out.append(f'<circle cx="{x(trade.exit_second):.1f}" cy="{y(trade.exit_px):.1f}" r="5" style="fill:none;stroke:var(--ink,#e8eaee);stroke-width:2"/>')
    base = price_h + gap
    deltas = candles.delta[first : last + 1]
    biggest = max(1, int(np.abs(deltas).max()))
    mid = base + delta_h / 2
    out.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{mid}" y2="{mid}" style="stroke:var(--rule,#2a2f3a)"/>')
    out.append(f'<text x="{pad_l - 6}" y="{mid + 4}" text-anchor="end" style="fill:var(--muted,#8a93a6);font-size:11px">delta</text>')
    for offset, value in enumerate(deltas):
        k = first + offset
        cx = x(k * tf + tf / 2)
        bar = (delta_h / 2 - 2) * abs(int(value)) / biggest
        colour = "var(--up,#10b981)" if value >= 0 else "var(--down,#ef4444)"
        top_y = mid - bar if value >= 0 else mid
        out.append(f'<rect x="{cx - body_w / 2:.1f}" y="{top_y:.1f}" width="{body_w:.1f}" height="{max(bar, 0.5):.1f}" style="fill:{colour}"/>')
    for k in range(first, last + 1, max(1, (last - first + 1) // 6)):
        out.append(f'<text x="{x(k * tf):.1f}" y="{height - 6}" text-anchor="middle" style="fill:var(--muted,#8a93a6);font-size:11px">{_clock(day, k * tf, config.session.timezone)[:5]}</text>')
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------- content


def sample_trades(report: TimeframeReport, count: int) -> list[tuple[str, Trade]]:
    """Best, worst and typical trades, from the test run first, then validation, then train."""
    pool: list[Trade] = []
    for result in (report.final_test, report.final_validation, report.final_train):
        if result is not None:
            pool.extend(result.trades)
        if len(pool) >= count:
            break
    if not pool:
        return []
    ordered = sorted(pool, key=lambda trade: trade.r_multiple)
    best_n = worst_n = min(3, max(1, count // 3))
    chosen: list[tuple[str, Trade]] = [("best", t) for t in reversed(ordered[-best_n:])]
    chosen += [("worst", t) for t in ordered[:worst_n] if t not in [c[1] for c in chosen]]
    median = statistics.median(float(t.r_multiple) for t in ordered)
    for trade in sorted(ordered, key=lambda t: abs(float(t.r_multiple) - median)):
        if len(chosen) >= count:
            break
        if trade not in [c[1] for c in chosen]:
            chosen.append(("typical", trade))
    return chosen[:count]


def assumptions(config: StrategyConfig, meta: ReportMeta) -> list[str]:
    """Assumptions the task did not specify (listed in the report)."""
    items = [
        "Candle prices (OHLC, levels, stops, fills) come from MNQ; delta, CVD, sweeps, absorption and the book come from NQ. "
        "NQ levels are mapped to MNQ prices with the per-second NQ-MNQ basis, so a roll-day contract mismatch does not shift levels.",
        "NQ trades are taken from the NQ mbp-10 file (which carries every trade), so no separate NQ trades file is needed.",
        "Only data already paid for is used: cached Databento files, files of paid jobs re-downloaded at no charge, and sessions the "
        "app already imported into data/raw. The tool has no way to buy data. Days read from data/raw use the app importer's clock, "
        "Databento's ts_recv, instead of ts_event (the difference is microseconds, far below the 1-second decision grid).",
        "Decisions run on a 1-second clock: the trigger is checked at the end of each second from min_wait_sec to max_wait_sec; "
        "stops are checked against every MNQ trade between those decisions.",
        "Momentum: over the last N candles, net move, number of candles in the direction, lower highs / lower lows between "
        "the first and second half of the window, and the NQ CVD slope. The CVD slope is part of the 3.1 default and stays on in the baseline; "
        "the baseline turns off only the six order-flow filters of section 4.",
        "Reference candle: the most recent candle in the momentum direction among the last max_ref_lookback candles, with at least "
        "min_ref_range_ticks of range and 1 to 3 pullback candles after it. The pullback must not trade past the reference candle's far side.",
        "Pullback fill = how far the pullback candles' extreme reached back into the reference range, as a share of the range.",
        "Premium zone = the entry price must sit at or above premium_zone_min of the reference range (short; mirrored for a long), measured "
        "at the trigger, after the candle has already moved min_move_ticks. With a 30-70% fill and a 50% premium zone this leaves a thin window; "
        "the rule-sensitivity table shows how many trades it removes.",
        "against_cancel_ticks = 8 (2 NQ points): with 4 ticks, ordinary second-to-second noise cancelled most candles. The rule-sensitivity table "
        "shows the effect of doubling it.",
        "\"Not returned to the candle open\": after the first second that traded beyond the open in the momentum direction, no later "
        "second traded back to the open. A candle that first moves against_cancel_ticks against momentum gets no entry.",
        "Sizing uses the last price at the trigger; R is measured from the actual fill to the initial stop.",
        "The capped third trade (after two wins) is sized with round-turn commission and one tick of stop slippage included, so its "
        "planned loss stays within the smaller win; a gap through the stop can still exceed it, and the report counts that.",
        "Trailing starts once the best price reached +trail_activation_r x initial risk (MFE). With trail_interval_sec = 0 the trail "
        "updates at each candle close. Stops are whole ticks, so they are always on the 0.25 grid; Decimal prices round away from the position.",
        "of_early_tighten acts only once trailing is active (no early breakeven): on absorption against the position or a sharp delta flip "
        "it moves the stop behind the forming candle at once.",
        "Absorption (trades-based): within absorption_window_sec, at least absorption_min_volume NQ contracts traded aggressively at the window's "
        "extreme while nothing traded beyond it; with book data the resting size there must also refill to absorption_refill_ratio of its start.",
        "Spoof tracking without MBO: a level whose size jumps by large_order_min_size and later drops by most of it, not explained by trades at "
        "that price, while price never came within spoof_touch_ticks, counts as a pulled (likely spoofed) order.",
        "Sweeps: fills with the same ts_event and aggressor side spanning sweep_min_levels or more prices.",
        "A trade still open at 16:00 is closed at the last price with slippage. No entries after the no_entry_after time.",
        f"Commission + exchange + NFA fees: ${config.account.commission_per_side} per contract per side (${config.account.commission_per_side * 2} round turn), "
        "the same $1.24 round turn the repository's fill engine uses.",
        f"Starting equity ${config.account.starting_equity}; equity carries over from day to day and risk is {config.account.risk_per_trade_pct}% of current equity.",
        "Parameter sweeps are staged to stay affordable: the entry grid first (exit values at their defaults), then the exit grid at the chosen entry. "
        "The walk-forward re-picks min_wait_sec x min_move_ticks in each window with the other values fixed at the chosen ones.",
        "A configuration needs at least 20 train trades to be ranked; stability = median composite of a grid point and its one-step neighbours.",
        "Timestamps: every event is ordered by ts_event. Raw files are cached as Databento CSV (zstd); the per-second arrays are cached as .npz.",
    ]
    if meta.mnq_flow_days:
        items.insert(0, f"No NQ data was owned for {meta.mnq_flow_days} of {meta.day_count} days, so on those days delta, CVD, sweeps, "
                     "absorption and the book come from MNQ itself (data.signal_fallback). The order-flow size thresholds "
                     "(absorption_min_volume, large_order_min_size, liquidity_min_size) were written in NQ contracts; MNQ trades "
                     "far more contracts per point, so treat the size-based order-flow ablations on those days with caution.")
    if meta.source == "synthetic":
        items.insert(0, "THIS RUN USES SYNTHETIC DATA (seeded random walk). It proves the pipeline works end to end; its numbers say nothing about the strategy's edge.")
    return items


def _decision_counts(report: TimeframeReport) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in (report.final_train, report.final_validation, report.final_test):
        if result is None:
            continue
        for key, value in result.counters.items():
            counts[key] = counts.get(key, 0) + int(value)
    return counts


def _overrides_text(overrides: dict[str, Any]) -> str:
    shown = {k.split(".", 1)[-1]: v for k, v in overrides.items() if not k.startswith("order_flow.")}
    flags = [k.split(".", 1)[1] for k, v in overrides.items() if k.startswith("order_flow.") and v]
    text = ", ".join(f"{k}={v}" for k, v in sorted(shown.items()))
    return f"{text}; filters: {', '.join(flags) or 'none'}"


# --------------------------------------------------------------------------- writers


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _html_table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


@dataclass(slots=True)
class Section:
    """A heading with Markdown and HTML bodies."""

    title: str
    md: list[str] = field(default_factory=list)
    html: list[str] = field(default_factory=list)

    def para(self, text: str) -> None:
        """Add a paragraph."""
        self.md.append(text)
        self.html.append(f"<p>{_esc(text)}</p>")

    def table(self, headers: list[str], rows: list[list[str]], cls: str = "") -> None:
        """Add a table."""
        self.md.append(_md_table(headers, rows))
        self.html.append(_html_table(headers, rows, cls))

    def bullets(self, items: list[str]) -> None:
        """Add a bullet list."""
        self.md.append("\n".join(f"- {item}" for item in items))
        self.html.append("<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in items) + "</ul>")


def _timeframe_sections(report: TimeframeReport, config: StrategyConfig, days: dict[str, DayData],
                        plot_dir: Path, plot_prefix: str) -> tuple[list[Section], str]:
    tf = report.timeframe
    name = _tf_name(tf)
    sections: list[Section] = []
    test = report.final_test_metrics
    s = Section(f"{name} candles: verdict")
    s.para(f"Verdict: {report.verdict.upper()}. {report.verdict_reason}.")
    s.para(f"Chosen configuration (picked on train, most stable region): {_overrides_text(report.chosen.overrides)}.")
    if report.entry_sweep and max(row.train.trades for row in report.entry_sweep) < 20:
        s.para("No entry configuration reached 20 trades on train, so no configuration could be ranked: the pick below is the "
               "one with the most trades among equals, not a meaningful optimum. Treat every number in this section as too thin to judge.")
    if report.chosen.overfit:
        s.para("Warning: the chosen configuration's validation result is much worse than train (flagged as overfit).")
    rows = [["Train", *metric_cells(report.chosen.train)], ["Validation", *metric_cells(report.chosen.validation)],
            ["Test (run once)", *metric_cells(test)]]
    if report.walk_forward_oos is not None:
        rows.append(["Walk-forward out-of-sample", *metric_cells(report.walk_forward_oos)])
    s.table(["Period", *METRIC_HEADERS], rows)
    nets: list[tuple[str, list[Decimal]]] = []
    for label, result in (("train", report.final_train), ("validation", report.final_validation), ("test", report.final_test)):
        if result is not None:
            nets.append((label, [t.net for t in result.trades]))
    equity = equity_svg(nets)
    s.html.append(f'<figure>{equity}<figcaption>Cumulative net P&amp;L per trade with the chosen configuration: train, then validation, then the test set.</figcaption></figure>')
    (plot_dir / f"{plot_prefix}_equity.svg").write_text(_standalone(equity), encoding="utf-8")
    s.md.append(f"![{name} equity curve]({plot_dir.name}/{plot_prefix}_equity.svg)")
    sections.append(s)

    s = Section(f"{name}: baseline and order-flow ablation")
    s.para("Each order-flow filter is switched on alone on top of the price-action baseline, then the filters that improved the train "
           "composite are combined. Train decides; validation shows whether it held. Overfit = validation composite under "
           f"{config.experiments.overfit_ratio} x train, or expectancy turning negative.")
    rows = []
    for row in [report.baseline, *report.ablation, report.combined]:
        rows.append([row.name, "train", *metric_cells(row.train)])
        rows.append(["", "validation", *metric_cells(row.validation), "overfit" if row.overfit else ""])
    s.table(["Configuration", "Period", *METRIC_HEADERS, "Flag"], rows)
    helped = [row.name[2:] for row in report.ablation if row.validation.composite > report.baseline.validation.composite
              and row.validation.trades >= 20]
    s.para("Filters that improved the validation composite over the baseline: " + (", ".join(helped) or "none") + ".")
    sections.append(s)

    s = Section(f"{name}: what each strict rule costs (baseline, one rule relaxed at a time)")
    s.para("Information only: these variants never feed the chosen configuration. They show how many trades each "
           "price-action rule removes and whether relaxing it helps or hurts out of sample.")
    rows = []
    for row in report.sensitivity:
        rows.append([row.name, "train", *metric_cells(row.train)[:8]])
        rows.append(["", "validation", *metric_cells(row.validation)[:8]])
    s.table(["Variant", "Period", *METRIC_HEADERS[:8]], rows)
    sections.append(s)

    s = Section(f"{name}: by sub-session and by side (chosen configuration)")
    trades = [t for r in (report.final_train, report.final_validation, report.final_test) if r for t in r.trades]
    test_trades = report.final_test.trades if report.final_test else []
    for title, group in (("all periods", trades), ("test only", test_trades)):
        rows = [[f"{key} ({title})", *metric_cells(m)[:11]] for key, m in breakdown(group, "sub_session").items()]
        rows += [[f"{key} ({title})", *metric_cells(m)[:11]] for key, m in breakdown(group, "side").items()]
        s.table(["Bucket", *METRIC_HEADERS[:11]], rows)
    sections.append(s)

    s = Section(f"{name}: skips, daily rules and the decision log")
    counts = _decision_counts(report)
    s.para(f"Trades skipped because the stop was too wide for the {config.account.risk_per_trade_pct}% risk budget: "
           f"{counts.get('skip_stop_too_wide', 0)} (train + validation + test, chosen configuration).")
    capped_rows = []
    for label, result in (("train", report.final_train), ("validation", report.final_validation), ("test", report.final_test)):
        if result is None:
            continue
        stats = capped_rule_stats(result)
        capped_rows.append([label, str(stats.triggered), f"{stats.capped_net:.2f}", str(stats.capped_losses), str(stats.days_below_one_win)])
    s.table(["Period", "Capped 3rd trades", "Their net $", "Of which losses", "Days that ended below one win"], capped_rows)
    if report.with_cap_train_val and report.no_cap_train_val:
        diff = report.with_cap_train_val.net_pnl - report.no_cap_train_val.net_pnl
        s.para(f"Effect of the cap on train + validation: net ${report.with_cap_train_val.net_pnl} with the cap vs "
               f"${report.no_cap_train_val.net_pnl} with a normal-risk 3rd trade ({'+' if diff >= 0 else ''}{diff:.2f}); "
               f"max drawdown ${report.with_cap_train_val.max_drawdown_usd} vs ${report.no_cap_train_val.max_drawdown_usd}.")
    top = sorted(((k, v) for k, v in counts.items() if ":" in k or k.startswith(("momentum", "no_", "skip", "blocked", "trade"))),
                 key=lambda item: -item[1])[:16]
    s.table(["Decision outcome", "Count"], [[k, str(v)] for k, v in top])
    sections.append(s)

    s = Section(f"{name}: parameter sweep (train only, ranked by stability)")
    rows = []
    for row in report.entry_sweep[:10]:
        rows.append([_overrides_text(row.overrides).split(";")[0], str(row.train.trades), f"{row.train.expectancy_r:.3f}",
                     f"{row.train.profit_factor:.2f}", f"{row.train.composite:.3f}", f"{row.stability:.3f}"])
    s.para(f"Entry grid: {len(report.entry_sweep)} points. Top 10 by neighbourhood stability:")
    s.table(["Entry values", "Trades", "Exp R", "PF", "Composite", "Stability"], rows)
    rows = []
    for row in report.exit_sweep[:10]:
        rows.append([_overrides_text(row.overrides).split(";")[0], str(row.train.trades), f"{row.train.expectancy_r:.3f}",
                     f"{row.train.profit_factor:.2f}", f"{row.train.composite:.3f}", f"{row.stability:.3f}"])
    s.para(f"Exit grid: {len(report.exit_sweep)} points (trail activation, interval, buffer, exit variant). Top 10:")
    s.table(["Exit values", "Trades", "Exp R", "PF", "Composite", "Stability"], rows)
    rows = []
    for row in report.sweep_checked:
        rows.append([row.name, _overrides_text(row.overrides).split(";")[0], f"{row.train.composite:.3f}",
                     f"{row.validation.composite:.3f}", f"{row.validation.expectancy_r:.3f}", "overfit" if row.overfit else "held"])
    s.para("Stable pick versus the sharpest train peaks, judged on validation:")
    s.table(["Configuration", "Values", "Train composite", "Validation composite", "Validation exp R", "Result"], rows)
    sections.append(s)

    s = Section(f"{name}: walk-forward (train + validation)")
    rows = [[w["train"], w["test_span"], ", ".join(f"{k.split('.')[-1]}={v}" for k, v in w["picked"].items()),
             f"{w['train_composite']:.3f}", str(w["test_metrics"].trades), f"{w['test_metrics'].expectancy_r:.3f}",
             f"{w['test_metrics'].net_pnl:.2f}"]
            for w in report.walk_forward]
    s.table(["Train window", "Test window", "Picked", "Train composite", "Test trades", "Test exp R", "Test net $"], rows)
    sections.append(s)

    s = Section(f"{name}: sample trades")
    samples = sample_trades(report, config.report.sample_trades)
    for number, (kind, trade) in enumerate(samples, 1):
        day = days[trade.day]
        svg = trade_svg(day, trade, config)
        file = f"{plot_prefix}_trade_{number:02d}.svg"
        (plot_dir / file).write_text(_standalone(svg), encoding="utf-8")
        tz = config.session.timezone
        caption = (f"{kind}: {trade.day} {_clock(day, trade.entry_second, tz)} {trade.side} {trade.contracts} MNQ at {_price(trade.entry_px)}, "
                   f"stop {_price(trade.initial_stop)}, exit {_price(trade.exit_px)} at {_clock(day, trade.exit_second, tz)} "
                   f"({trade.exit_reason}), net ${trade.net:.2f} = {trade.r_multiple:.2f}R")
        s.md.append(f"**{number}. {caption}**\n\n![trade {number}]({plot_dir.name}/{file})")
        s.html.append(f"<figure>{svg}<figcaption>{_esc(caption)}</figcaption></figure>")
    if not samples:
        s.para("No trades to show.")
    s.para("Plot key: candles (MNQ) over the NQ resting-liquidity heatmap (darker = more size), dashed line = liquidity level "
           "(reference candle extreme), orange step line = stop (initial, then trailing), triangle = entry, circle = exit, bars = NQ delta per candle.")
    sections.append(s)
    headline = (f"{name}: {report.verdict}" + (f" — test {test.trades} trades, {test.expectancy_r:.3f}R per trade, PF {test.profit_factor:.2f}" if test else ""))
    return sections, headline


def _standalone(svg: str) -> str:
    return svg.replace('<svg class="chart"', '<svg xmlns="http://www.w3.org/2000/svg" style="background:#0c0e12;color-scheme:dark"', 1)


CSS = """:root{color-scheme:light dark;--bg:light-dark(#f5f6f8,#0c0e12);--panel:light-dark(#ffffff,#14161c);--ink:light-dark(#11141a,#e8eaee);
--muted:light-dark(#5d6575,#8a93a6);--rule:light-dark(#dfe2e8,#23262e);--accent:#f59e0b;--c1:#5b8cff;--c2:#a78bfa;--c3:#f59e0b;
--up:#10b981;--down:#ef4444;--heat:#5b8cff;--band:light-dark(#18223f,#18223f)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,"Segoe UI",system-ui,sans-serif;overflow-x:clip}
header{background:var(--band);color:#e8eaee;padding:clamp(24px,4vw,56px) max(5vw,16px)}
header h1{font-size:clamp(30px,4.4vw,48px);line-height:1.05;margin:0 0 12px;font-weight:700}
header p{max-width:70ch;margin:6px 0;color:#c9d2ea}
.warn{background:#f59e0b;color:#1a1204;padding:12px max(5vw,16px);font-weight:600}
.verdicts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:16px;margin-top:22px}
.verdict{background:#101a33;border:1px solid #2d3b63;border-radius:12px;padding:16px}
.verdict b{display:block;font-size:26px;line-height:1.1;margin-bottom:6px;color:#fff}
.verdict span{color:#9fb7ff;font-size:14px}
nav{display:flex;gap:18px;overflow-x:auto;padding:12px max(5vw,16px);border-bottom:1px solid var(--rule);background:var(--panel)}
nav a{flex:none;color:var(--c1);text-decoration:none;font-weight:600;padding:10px 0}
main{padding:8px max(5vw,16px) 64px;max-width:1240px}
h2{font-size:26px;line-height:1.15;margin:40px 0 10px}
h3{font-size:19px;margin:28px 0 8px}
.scroll{overflow-x:auto;margin:10px 0 16px;border:1px solid var(--rule);border-radius:10px;background:var(--panel)}
table{border-collapse:collapse;font-size:14px;width:100%}
th,td{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
figure{margin:14px 0 24px;background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:10px}
figcaption{color:var(--muted);font-size:14px;margin-top:6px}
svg.chart{width:100%;height:auto;display:block}
pre{overflow-x:auto;background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:12px}
code{overflow-wrap:anywhere}
li{margin:4px 0}"""


def write_report(
    reports: list[TimeframeReport], meta: ReportMeta, config: StrategyConfig, days: list[DayData], out_dir: Path, stamp: str,
) -> tuple[Path, Path]:
    """Write ``momentum_pullback_<stamp>.md`` and ``.html`` (plus SVG plots and logs) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / f"momentum_pullback_{stamp}"
    plot_dir.mkdir(exist_ok=True)
    by_date = {day.day.isoformat(): day for day in days}
    all_sections: list[Section] = []
    headlines: list[str] = []
    for report in reports:
        sections, headline = _timeframe_sections(report, config, by_date, plot_dir, f"{report.timeframe}s")
        all_sections += sections
        headlines.append(headline)
        for label, result in (("train", report.final_train), ("validation", report.final_validation), ("test", report.final_test)):
            if result is not None:
                with (plot_dir / f"{report.timeframe}s_decisions_{label}.jsonl").open("w", encoding="utf-8") as stream:
                    for record in result.decisions:
                        stream.write(json.dumps(record, default=str) + "\n")

    data = Section("Data and method")
    schemas = [f"{config.data.execution_symbol} {config.data.execution_schema} (fills, P&L, candles)",
               f"{config.data.signal_symbol} {config.data.signal_schema} (trades for delta/CVD/sweeps/absorption, book for imbalance/heatmap/pulled orders)"]
    if config.data.use_mbo:
        schemas.append(f"{config.data.signal_symbol} mbo (large-order / spoof tracking)")
    data.bullets([
        f"Source: {'SYNTHETIC seeded data (no market evidence)' if meta.source == 'synthetic' else 'Databento ' + config.data.dataset + ', only data already paid for'}",
        f"Period: {meta.first_day} to {meta.last_day}, {meta.day_count} regular sessions "
        f"({config.session.start:%H:%M}-{config.session.end:%H:%M} {config.session.timezone})",
        "Symbols and schemas: " + "; ".join(schemas),
        f"Split (chronological): train {meta.split_days[0]} days ({meta.split_spans[0]}), validation {meta.split_days[1]} days "
        f"({meta.split_spans[1]}), test {meta.split_days[2]} days ({meta.split_spans[2]}); the test set was opened once, at the end.",
        "Timeframes: " + ", ".join(_tf_name(tf) for tf in config.timeframes) + " candles, each run through the full protocol.",
        *[f"Data: {item}" for item in meta.data_notes],
        *[f"Skipped: {item}" for item in meta.skipped],
        f"Reproduce: {meta.command}",
    ])
    assume = Section("Assumptions not fixed by the task")
    assume.bullets(assumptions(config, meta))

    title = "Momentum pullback backtest"
    md = [f"# {title} — {stamp}", ""]
    if meta.source == "synthetic":
        md += ["> **Synthetic data.** This report was produced from seeded synthetic sessions to prove the pipeline. "
               "Its numbers are not evidence of an edge. Run the same command on Databento data for the real answer.", ""]
    md += ["## Verdicts", "", *[f"- {line}" for line in headlines], ""]
    for section in [data, *all_sections, assume]:
        md += [f"## {section.title}", "", *[block + "\n" for block in section.md]]
    md_path = out_dir / f"momentum_pullback_{stamp}.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    def anchor(text: str) -> str:
        return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")

    nav_items = [("data-and-method", "Data")] + [(f"tf-{r.timeframe}", _tf_name(r.timeframe)) for r in reports] + [("assumptions", "Assumptions")]
    body = []
    for section in [data, *all_sections, assume]:
        ident = anchor(section.title)
        for r in reports:
            if section.title == f"{_tf_name(r.timeframe)} candles: verdict":
                ident = f"tf-{r.timeframe}"
        if section.title.startswith("Assumptions"):
            ident = "assumptions"
        body.append(f'<section id="{ident}"><h2>{_esc(section.title)}</h2>{"".join(section.html)}</section>')
    verdict_cards = "".join(
        f'<div class="verdict"><span>{_esc(_tf_name(r.timeframe))} candles</span><b>{_esc(r.verdict.capitalize())}</b>'
        f'<span>{_esc(r.verdict_reason)}</span></div>' for r in reports)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<meta name="claude:search" content="A backtest report for a momentum pullback futures strategy on 1-minute and 3-minute candles. It shows verdicts, train, validation and test metrics, order-flow filter ablations, parameter sweeps, walk-forward results and annotated sample trade charts with candles, stops and delta. Also called a strategy research report or trading backtest results.">
<style>{CSS}</style></head><body>
{'<div class="warn">Synthetic data: this run proves the pipeline works. Its numbers are not evidence of an edge.</div>' if meta.source == 'synthetic' else ''}
<header><h1>{_esc(title)}</h1>
<p>MNQ momentum pullback, paper backtest only. {meta.day_count} sessions, {meta.first_day} to {meta.last_day}. Generated {_esc(meta.generated)}.</p>
<div class="verdicts">{verdict_cards}</div></header>
<nav>{''.join(f'<a href="#{i}">{_esc(t)}</a>' for i, t in nav_items)}</nav>
<main>{''.join(body)}</main></body></html>"""
    html_path = out_dir / f"momentum_pullback_{stamp}.html"
    html_path.write_text(page, encoding="utf-8")
    return md_path, html_path
