# Slow rules: how they run

The rules, data, costs and pass bar are frozen in
[SLOW_RULES_PREREGISTRATION.md](SLOW_RULES_PREREGISTRATION.md); this page says how the program
runs them by itself. Research and paper only: no code here can place an order.

## Why these rules

On 2026-11-16 the order-flow strategy showed no edge: 290 replayed trades made about +$25 before
costs and -$624.60 after, and 0 of 9 models beat taking every setup. Two research teammates then
argued opposite routes for three rounds. Both agreed on the following:

* order-book effects are real but smaller than the commission, and gone within milliseconds;
* the live feed is 15 minutes delayed, so no order-book signal can be used on it;
* the only route left is slow, published effects (intraday momentum first) tested ONCE on years of
  one-minute bars, with the rules fixed before the data exists.

Expected result, stated in advance: about 85% that nothing passes, which ends the search cheaply.

## What runs, and when

The backend's keeper (`tools/start_backend.py`, every 10 minutes) calls
`app.research.slow_rules.service.ensure`. That reads only small files. When something is due it
starts one detached worker, `python -m tools.slow_rules run`, at below-normal priority with one
compute thread. The worker never starts while the import pipeline's runner is busy.

* **The strict test** runs when the bought bar files change. The first run with enough history
  (1,500 sessions before 2018 and 1,500 after, in NQ and ES) is the **official verdict**,
  `data/research/slow_rules/official_verdict.json`. It is written once and never overwritten.
  * Every run is also kept as a report in `data/reports/slow_rules/<time>/`.
  * With too little history the result is INSUFFICIENT DATA, never a pass or a fail.
* **The forward record** adds, for every trading day from 2026-11-17 on, one line per rule to
  `data/paper/slow_rules/forward.jsonl`. These are the true out-of-sample days.
  * The source is Databento when it has the day: the bought one-minute bars first, then a bought
    order-book day. Otherwise it is the live Bookmap recording, shifted back by its 15-minute feed
    delay.
  * Without Bookmap (the setup since 2026-11-16), forward days arrive whenever you buy the bars
    again in the window. A later purchase buys only the days since the last one, and the worker
    adds them to the record by itself.
  * A day counts only when its 16:00 close is 20 minutes past and has arrived through the delayed
    feed, and its recording has at least 370 of the 390 regular-hours minutes.
  * A rule the official verdict passed is marked `approved`. Every other rule is still recorded
    ("watch only"), so nothing that failed is forgotten.
* Days already built from the recordings are cached in `data/bars/local/` (only finished days), so
  the recordings are read once.

## Where to see it

The Paper Trading page has a card, **Slow rules · pre-registered test and forward paper record**:
the verdict in words, then one row per rule with the strict test, forward days, days traded, forward
net per MNQ contract, and whether it is approved for paper.

From the command line:

    py -m tools.slow_rules status
    py -m tools.slow_rules run
    py -m tools.slow_rules import-bars FILE...

## The feed delay

Bookmap's free feed stamps every event when it ARRIVES, 15 minutes after it happened: the CME
daily halt sits 900 s late in every live recording. Since 2026-11-16 the live paper engine runs every
time-of-day rule on the market's clock (`feed_delay_seconds`). That covers the 09:30 open, the
first-hour and prior-day levels, the trading day, and the Lucid governor's entry window and flat
time. Durations such as cooldowns and time stops are unaffected.

A session opened by rotation after data loss now keeps the "delayed" label. The catalog relabels,
at read time, the five sessions recorded before that fix (2026-08-06 to 08-12); it finds them
because they continue a delayed session's stream numbering.

## Contract identity

The strict test uses Databento's own contract ids, so a calculation never mixes two contracts
across a roll. The forward record mixes sources: a live `MNQZ6`, a Databento `MNQ.v.0` and bought
NQ bars. There, every bar is named by its contract MONTH: read from the name when it has one,
otherwise the date's front quarter. The front quarter rolls 8 days before the third-Friday expiry.
