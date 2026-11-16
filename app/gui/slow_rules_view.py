"""The slow rules, in words and one row per rule, for the Paper Trading page.

Read by the GUI process from the small files the slow-rules worker writes (the official
verdict, the last test, the forward ledger); it never runs the test itself.
"""

from __future__ import annotations

from pathlib import Path

from app.gui.view_models import SlowRuleRow, SlowRulesView
from app.research.slow_rules import prereg


def build_slow_rules_view(status: dict[str, object]) -> SlowRulesView:
    """Turn :func:`app.research.slow_rules.service.status` into words and rows."""
    official = status.get("official") or None
    last = status.get("last_test") or None
    forward = dict(status.get("forward") or {})  # type: ignore[call-overload]
    bars = dict(status.get("bars") or {})  # type: ignore[call-overload]
    forward_days = max((int(entry.get("days", 0)) for entry in forward.values()), default=0)
    passed = [str(rule) for rule in (official or {}).get("passed", []) or []]  # type: ignore[union-attr]
    if official is not None:
        when = str(official.get("generated_utc") or "")[:10]  # type: ignore[union-attr]
        test_line = (f"Strict test (official, {when}): {', '.join(passed)} passed." if passed
                     else f"Strict test (official, {when}): no rule passed. The search for an edge in this family "
                          "stops here; the forward record keeps watching every rule.")
    elif not bars.get("NQ"):
        test_line = ("Strict test: waiting for the NQ and ES one-minute bars. They are bought only by you, in the "
                     "Databento Import window (Data: One-minute bars); the test then runs by itself.")
    elif last is not None and not last.get("coverage_enough"):  # type: ignore[union-attr]
        first_line = str(last.get("summary") or "").splitlines()[0] if last.get("summary") else ""  # type: ignore[union-attr]
        test_line = f"Strict test: not enough history yet. {first_line}".strip()
    else:
        test_line = "Strict test: the bars are in; the test runs in the background within a few minutes."
    forward_line = (f"Forward paper record since {prereg.FORWARD_FROM}: {forward_days} trading day(s). "
                    "Simulated on the 15-minute-delayed feed (shifted to market time) - not real profit.")
    verdicts: dict[str, str] = {}
    source = official or last
    if source is not None:
        report_rules = {}
        report = source.get("report")  # type: ignore[union-attr]
        if official is not None:
            verdicts = {rule: ("PASS" if rule in passed else "FAIL") for rule in prereg.RULES}
        elif report:
            import json

            try:
                report_rules = json.loads((Path(str(report)) / "report.json").read_text(encoding="utf-8")).get("rules", {})
            except (OSError, ValueError):
                report_rules = {}
            verdicts = {rule: str(dict(report_rules.get(rule, {})).get("status", "NOT TESTED")).replace("_", " ").upper()
                        for rule in prereg.RULES}
    rows = []
    for rule in prereg.RULES:
        entry = dict(forward.get(rule, {}))
        net = float(entry.get("net_usd_per_mnq", 0.0) or 0.0)
        traded = int(entry.get("traded", 0) or 0)
        rows.append(SlowRuleRow(
            rule=rule,
            verdict=verdicts.get(rule, "NOT TESTED"),
            forward_days=int(entry.get("days", 0) or 0),
            traded=traded,
            forward_net=f"{net:.2f}" if traded else "",   # formatted by the page's own money helper
            paper="approved" if rule in passed else "watch only",
        ))
    return SlowRulesView(headline=f"{test_line}\n{forward_line}", rows=tuple(rows))


class SlowRulesReader:
    """Rebuilds the view only when one of its files changed (the GUI asks every second)."""

    def __init__(self, raw_root: Path | str = Path("data/raw")) -> None:
        from app.research.slow_rules.service import Paths

        self._raw_root = Path(raw_root)
        paths = Paths(self._raw_root)
        self._watched = (paths.official, paths.last_test, paths.ledger, paths.store("NQ"))
        self._stamp: tuple[object, ...] | None = None
        self._view: SlowRulesView | None = None

    def __call__(self) -> SlowRulesView | None:
        stamp = tuple((path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
                      for path in self._watched)
        if stamp != self._stamp or self._view is None:
            try:
                from app.research.slow_rules.service import status

                self._view = build_slow_rules_view(status(self._raw_root))
            except Exception:  # noqa: BLE001 - an optional card never breaks the GUI
                self._view = None
            self._stamp = stamp
        return self._view
