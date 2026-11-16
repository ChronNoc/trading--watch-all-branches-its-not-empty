# Slow rules: pre-registration (frozen 2026-11-16)

This file fixes, before any of the deciding data exists in the project, the exact
rules, data, costs, statistics and pass bar of ONE test. `app/research/slow_rules`
implements it and checks this file's SHA-256: an edited file gives no verdict until
the change is made as a dated amendment at the bottom and the pinned hash in
`app/research/slow_rules/prereg.py` is updated in the same commit, so every change
stays visible in the history.

Why these rules: a two-teammate research debate on 2026-11-16 found no order-book edge
(every book effect smaller than the commission; the live feed is 15 minutes delayed)
and agreed that the only route left is slow effects from published research, tested
once on years of 1-minute bars. Expected result, stated in advance: about 85% that no
rule passes, which ends the search for an edge in this family.

## 1. Data

* Instruments: NQ (primary) and ES (agreement check), Databento `GLBX.MDP3`, schema
  `ohlcv-1m`, continuous symbols `NQ.v.0` and `ES.v.0` (the most-traded contract each
  day). MNQ is traded with NQ's prices (same index, same 0.25 tick).
* Range: 2010-06-06 (first day of the dataset) to the last full day before the
  download.
* Clock: America/New_York with daylight saving. A bar is labelled by the minute it
  starts. The trading date is the New York date of the 09:30-16:00 session.
* Held-back days 2026-11-04, 2026-11-05 and 2026-11-06 are removed from the bar data
  before anything is computed. They are used only as the final sanity check of a rule
  that passed.
* Previous session: the previous trading date present in the data. If it lies more than
  4 calendar days back (a gap, or a removed held-back day), the day has no previous
  close.
* Roll guard: a computation that would use bars of two different contracts (their
  `instrument_id` differs) is not made; that rule takes no trade that day.

Price helpers, for one trading date (`t` is a New York clock time):

* `before(t)` = close of the latest bar starting in [t - 5 min, t - 1 min];
* `at(t)` = open of the earliest bar starting in [t, t + 4 min];
* `open` = `at(09:30)`; `close` = `before(16:00)`;
* `prev_close` = `close` of the previous session.

A rule whose needed price is missing takes no trade that day.

## 2. The rules (6; no others are tested)

**R1, intraday momentum, rest of day** (Gao, Han, Li & Zhou 2018, JFE;
Baltussen, Da, Lammers & Martens 2021, JFE).
* Signal `s = before(15:30) - prev_close`. Direction = sign(s); 0 means no trade.
* Enter at `at(15:30)`, exit at `close`. No stop, no target.

**R1b, the Gao signal**: as R1 with `s = before(10:00) - prev_close`.

**R1t, strong signals only** (Rosa 2022, J. Futures Markets: the threshold version did
better). As R1, but trade only when `|s| / prev_close` is at or above the 70th
percentile of the same quantity over the previous 250 days that had one. With fewer
than 250 such days, no trade.

**R2, 5-minute opening-range breakout** (Zarattini & Aziz 2023, SSRN 4416622).
* Opening candle = bars starting 09:30-09:34: O = `open`, C = close of the latest of
  them, H and L = their extremes. C > O: long; C < O: short; equal: no trade.
* Enter at `at(09:35)`. Risk R = |entry - stop|, stop = L for a long, H for a short;
  R <= 0 means no trade. Target = entry + 10 R for a long, - 10 R for a short.
* Bars from the entry bar to the 15:59 bar are scanned in order. A bar that reaches the
  stop exits at the stop, or at its open if it opened beyond the stop. Otherwise a bar
  that reaches the target exits at the target. A bar reaching both counts as the stop.
  Otherwise exit at `close`.

**M1, reversal of a large opening move** (motivated by Fung, Mok & Lam 2000 and Grant,
Wolf & Yu 2005; this exact form is ours).
* Move `m = before(09:45) - open`. Large means `|m| / open` is at least 2 times the mean
  of the same quantity over the previous 20 days that had one; with fewer than 20,
  no trade.
* Trade AGAINST the move: enter at `at(09:45)`, exit at `before(11:45)`. No stop.

**M2, noise-area breakout** (Zarattini, Aziz & Barbon 2024, "Beat the Market").
* For each minute `k` from 09:30 to 15:59, `move_k = |last close at or before k / open - 1|`.
  `sigma_k` = mean of `move_k` over the previous 14 days that had it; with fewer
  than 14, no trade that day.
* Bands at minute k: upper = max(open, prev_close) x (1 + sigma_k), lower =
  min(open, prev_close) x (1 - sigma_k).
* Checks at 10:00, 10:30, ..., 15:30. At a check T the price is `before(T)` and the
  bands and VWAP are those of minute T - 1 (VWAP from 09:30, typical price
  (high + low + close) / 3 weighted by volume).
  * While long, exit at `at(T)` if price < max(upper, VWAP). While short, exit at `at(T)`
    if price > min(lower, VWAP).
  * While flat (and not exited at this same check), enter long at `at(T)` if
    price > upper, short if price < lower.
* Any position left is closed at `close`.

## 3. Costs

One round trip costs 4.48 MNQ ticks = 1.12 index points for NQ: 1 tick slippage on
entry, 1 on exit, and $1.24 commission. For ES (traded as MES): 0.5 points of slippage
plus $1.24 / $5 per point = 0.748 points.

Returns are measured as a fraction of the entry price: gross = direction x (exit -
entry) / entry. The cost is charged at TODAY's price level: cost points divided by the
median daily `close` of the last 250 days in the data. So the test asks whether the
signal pays at today's costs. Results in points with the cost in points are reported
alongside.

## 4. Statistics and the pass bar

* A rule's sample is its net return per trading day that had at least one trade (M2's
  round trips on a day are summed).
* t = mean / (sd / sqrt(n)); one-sided p from Student's t.
* Periods:
  * P1 2010-06-06..2013-12-31;
  * P2 2014-2017;
  * P3 2018-2021;
  * P4 2022-end.
  * "After 2018" = 2018-01-01..end, after most of the papers were published.
* Coverage: the verdict needs at least 1,500 sessions before 2018 and 1,500 from 2018
  on, in both NQ and ES. Otherwise the result is INSUFFICIENT DATA, not a verdict.

A rule PASSES only if all of these hold on NQ:
1. at least 100 trading days with a trade after 2018;
2. t >= 2.5 after 2018, and one-sided p x 6 <= 0.05 (Bonferroni over the 6 rules);
3. mean net > 0 in at least 3 of the 4 periods;
4. ES agrees: mean net > 0 after 2018 with t >= 1.0;
5. it beats chance: its total net after 2018 is above the 95th percentile of 20,000 runs
   with each trade's direction set by a fair coin (same days, entries and exits; R2 keeps
   its R and 10 R distances; fixed seed 20261116).

The FIRST run with enough coverage is the official verdict. It is written once and
never overwritten; later runs are reported as monitoring only.

## 5. After the verdict

* A rule that passes becomes eligible for paper trading. Its paper results and those of
  every other rule are recorded forward, day by day, from 2026-11-17 on (true
  out-of-sample days). On the 15-minute-delayed feed this is a simulation of the data's
  own time: live recordings are shifted back by their feed delay first.
  * A forward day counts only if its recording has a bar in at least 370 of the 390
    regular-hours minutes.
  * A day bought from Databento is preferred to a live recording of the same day.
  * The held-back days are not used as history either.
* The held-back days are then run once as a sanity check, reported, and not counted.
* If nothing passes, the search for an edge in this family stops. Re-running with
  changed rules would need a new pre-registration and new data.

## Amendments

None.
