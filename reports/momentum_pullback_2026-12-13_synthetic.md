# Momentum pullback backtest — 2026-12-13_synthetic

> **Synthetic data.** This report was produced from seeded synthetic sessions to prove the pipeline. Its numbers are not evidence of an edge. Run the same command on Databento data for the real answer.

## Verdicts

- 1-minute: inconclusive — test 9 trades, 0.300R per trade, PF 1.42
- 3-minute: inconclusive — test 7 trades, 1.174R per trade, PF 2.54

## Data and method

- Source: SYNTHETIC seeded data (no market evidence)
- Period: 2026-05-01 to 2026-12-11, 161 regular sessions (09:30-16:00 America/New_York)
- Symbols and schemas: MNQ.v.0 trades (fills, P&L, candles); NQ.v.0 mbp-10 (trades for delta/CVD/sweeps/absorption, book for imbalance/heatmap/pulled orders)
- Split (chronological): train 96 days (2026-05-01 to 2026-09-11), validation 32 days (2026-09-14 to 2026-10-27), test 33 days (2026-10-28 to 2026-12-11); the test set was opened once, at the end.
- Timeframes: 1-minute, 3-minute candles, each run through the full protocol.
- Skipped: MBO (data.use_mbo is false): large-order / spoof tracking uses the mbp-10 proxy instead
- Reproduce: python -m tools.momentum_pullback_backtest run --synthetic

## 1-minute candles: verdict

Verdict: INCONCLUSIVE. too few trades to tell; test: 9 trades, expectancy 0.2996R, PF 1.4184; validation: expectancy 0.8777R, PF 2.6613; walk-forward out-of-sample: 13 trades, expectancy 1.4960R.

Chosen configuration (picked on train, most stable region): exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5; filters: none.

No entry configuration reached 20 trades on train, so no configuration could be ranked: the pick below is the one with the most trades among equals, not a meaningful optimum. Treat every number in this section as too thin to judge.

| Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak | Days positive % | Days at 1% stop % | Composite |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Train | 18 | 55.6 | 711.23 | -174.40 | 317.62 | 1.811 | 5.10 | 5717.16 | 555.12 | 2.60 | 3 | 10.4 | 0.0 | 5.506 |
| Validation | 8 | 37.5 | 689.59 | -155.47 | 161.43 | 0.878 | 2.66 | 1291.42 | 649.86 | 1.15 | 2 | 9.4 | 0.0 | 2.804 |
| Test (run once) | 9 | 44.4 | 320.66 | -180.85 | 42.04 | 0.300 | 1.42 | 378.36 | 609.66 | 0.37 | 3 | 12.1 | 0.0 | 0.981 |
| Walk-forward out-of-sample | 13 | 53.8 | 596.30 | -159.94 | 247.27 | 1.496 | 4.35 | 3214.48 | 649.86 | 2.24 | 2 | 8.8 | 0.0 | 4.681 |

![1-minute equity curve](momentum_pullback_2026-12-13_synthetic/60s_equity.svg)

## 1-minute: baseline and order-flow ablation

Each order-flow filter is switched on alone on top of the price-action baseline, then the filters that improved the train composite are combined. Train decides; validation shows whether it held. Overfit = validation composite under 0.5 x train, or expectancy turning negative.

| Configuration | Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak | Days positive % | Days at 1% stop % | Composite | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (all order-flow filters off) | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_pullback_delta | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_trigger_delta | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_entry_absorption | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_sweep_confirm | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_liquidity_real | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_early_tighten | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| best combination: none (no single filter helped on train) | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |

Filters that improved the validation composite over the baseline: none.

## 1-minute: what each strict rule costs (baseline, one rule relaxed at a time)

Information only: these variants never feed the chosen configuration. They show how many trades each price-action rule removes and whether relaxing it helps or hurts out of sample.

| Variant | Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ |
|---|---|---|---|---|---|---|---|---|---|
| baseline as configured | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| premium zone 0.50 -> 0.30 of the range | train | 20 | 75.0 | 505.78 | -166.58 | 337.69 | 1.911 | 9.11 | 6753.72 |
|  | validation | 2 | 50.0 | 255.86 | -211.84 | 22.01 | 0.175 | 1.21 | 44.02 |
| premium zone off (entry anywhere inside the range) | train | 80 | 76.2 | 740.92 | -250.01 | 505.57 | 2.306 | 9.51 | 40445.72 |
|  | validation | 17 | 76.5 | 227.06 | -188.64 | 129.25 | 0.794 | 3.91 | 2197.22 |
| against-move cancel 8 -> 16 ticks | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| pullback may trade past the reference candle's far side | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| momentum without the CVD slope | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |

## 1-minute: by sub-session and by side (chosen configuration)

| Bucket | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| afternoon (all periods) | 13 | 46.2 | 812.49 | -159.63 | 289.04 | 1.623 | 4.36 | 3757.50 | 777.36 | 2.25 | 5 |
| midday (all periods) | 17 | 52.9 | 340.34 | -169.45 | 100.44 | 0.555 | 2.26 | 1707.42 | 577.52 | 0.78 | 2 |
| ny_open (all periods) | 5 | 40.0 | 1262.88 | -201.25 | 384.40 | 2.358 | 4.18 | 1922.02 | 399.68 | 2.60 | 2 |
| long (all periods) | 16 | 56.2 | 575.12 | -186.39 | 241.96 | 1.378 | 3.97 | 3871.28 | 741.24 | 1.89 | 3 |
| short (all periods) | 19 | 42.1 | 660.96 | -161.09 | 185.03 | 1.066 | 2.98 | 3515.66 | 673.26 | 1.40 | 4 |

| Bucket | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| afternoon (test only) | 3 | 66.7 | 271.39 | -209.76 | 111.01 | 0.646 | 2.59 | 333.02 | 209.76 | 0.90 | 1 |
| midday (test only) | 5 | 40.0 | 369.92 | -163.48 | 49.88 | 0.391 | 1.51 | 249.40 | 426.84 | 0.50 | 2 |
| ny_open (test only) | 1 | 0.0 | 0.00 | -204.06 | -204.06 | -1.193 | 0.00 | -204.06 | 204.06 | -1.00 | 1 |
| long (test only) | 2 | 100.0 | 369.92 | 0.00 | 369.92 | 2.368 | 100.00 | 739.84 | 0.00 | 100.00 | 0 |
| short (test only) | 7 | 28.6 | 271.39 | -180.85 | -51.64 | -0.291 | 0.60 | -361.48 | 673.26 | -0.31 | 4 |

## 1-minute: skips, daily rules and the decision log

Trades skipped because the stop was too wide for the 0.333% risk budget: 0 (train + validation + test, chosen configuration).

| Period | Capped 3rd trades | Their net $ | Of which losses | Days that ended below one win |
|---|---|---|---|---|
| train | 0 | 0.00 | 0 | 0 |
| validation | 0 | 0.00 | 0 | 0 |
| test | 0 | 0.00 | 0 | 0 |

Effect of the cap on train + validation: net $7127.00 with the cap vs $7127.00 with a normal-risk 3rd trade (+0.00); max drawdown $730.00 vs $730.00.

| Decision outcome | Count |
|---|---|
| no_setup | 38804 |
| setup_failed:pullback_holds_far_side | 35282 |
| setup_failed:pullback_fill | 27616 |
| momentum_none | 19283 |
| no_trigger | 1343 |
| trigger_failed:premium_zone | 707 |
| trigger_failed:no_return_to_open | 616 |
| trigger_failed:not_against | 589 |
| trigger_failed:moved_min_ticks | 103 |
| trade | 35 |

## 1-minute: parameter sweep (train only, ranked by stability)

Entry grid: 180 points. Top 10 by neighbourhood stability:

| Entry values | Trades | Exp R | PF | Composite | Stability |
|---|---|---|---|---|---|
| max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 18 | 2.097 | 5.39 | 6.192 | -99.000 |
| max_wait_sec=45, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 18 | 2.097 | 5.39 | 6.192 | -99.000 |
| max_wait_sec=55, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 18 | 2.097 | 5.39 | 6.192 | -99.000 |
| max_wait_sec=30, min_move_ticks=2, min_wait_sec=8, pullback_fill_max=0.80, pullback_fill_min=0.40 | 15 | 1.628 | 4.19 | 4.914 | -99.000 |
| max_wait_sec=45, min_move_ticks=2, min_wait_sec=8, pullback_fill_max=0.80, pullback_fill_min=0.40 | 15 | 1.628 | 4.19 | 4.914 | -99.000 |
| max_wait_sec=55, min_move_ticks=2, min_wait_sec=8, pullback_fill_max=0.80, pullback_fill_min=0.40 | 15 | 1.628 | 4.19 | 4.914 | -99.000 |
| max_wait_sec=30, min_move_ticks=2, min_wait_sec=10, pullback_fill_max=0.80, pullback_fill_min=0.40 | 14 | 1.781 | 4.78 | 5.437 | -99.000 |
| max_wait_sec=45, min_move_ticks=2, min_wait_sec=10, pullback_fill_max=0.80, pullback_fill_min=0.40 | 14 | 1.781 | 4.78 | 5.437 | -99.000 |
| max_wait_sec=55, min_move_ticks=2, min_wait_sec=10, pullback_fill_max=0.80, pullback_fill_min=0.40 | 14 | 1.781 | 4.78 | 5.437 | -99.000 |
| max_wait_sec=30, min_move_ticks=4, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 10 | 4.117 | 13.50 | 10.368 | -99.000 |

Exit grid: 72 points (trail activation, interval, buffer, exit variant). Top 10:

| Exit values | Trades | Exp R | PF | Composite | Stability |
|---|---|---|---|---|---|
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 18 | 1.811 | 5.10 | 5.506 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 18 | 0.847 | 2.66 | 2.674 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=2, trail_interval_sec=5 | 18 | 2.117 | 5.63 | 6.305 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=2, trail_interval_sec=5 | 18 | 1.190 | 3.23 | 3.666 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=4, trail_interval_sec=5 | 18 | 2.144 | 5.42 | 6.337 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=4, trail_interval_sec=5 | 18 | 1.217 | 3.21 | 3.714 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=8, trail_interval_sec=5 | 18 | 2.058 | 4.84 | 6.020 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=8, trail_interval_sec=5 | 18 | 1.203 | 3.22 | 3.669 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=15 | 18 | 1.805 | 5.08 | 5.490 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=15 | 18 | 0.841 | 2.64 | 2.655 | -99.000 |

Stable pick versus the sharpest train peaks, judged on validation:

| Configuration | Values | Train composite | Validation composite | Validation exp R | Result |
|---|---|---|---|---|---|
| chosen (most stable region) | exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 5.506 | 2.804 | 0.878 | held |
| entry sweep peak #1 (by train composite) | exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 5.506 | 2.804 | 0.878 | held |
| entry sweep peak #2 (by train composite) | exit_mode=trail, max_wait_sec=45, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 5.506 | 2.804 | 0.878 | held |
| entry sweep peak #3 (by train composite) | exit_mode=trail, max_wait_sec=55, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 5.506 | 2.804 | 0.878 | held |

## 1-minute: walk-forward (train + validation)

| Train window | Test window | Picked | Train composite | Test trades | Test exp R | Test net $ |
|---|---|---|---|---|---|---|
| 2026-05-01 to 2026-06-25 | 2026-06-26 to 2026-07-09 | min_wait_sec=5, min_move_ticks=2 | 3.997 | 0 | 0.000 | 0.00 |
| 2026-05-15 to 2026-07-09 | 2026-07-10 to 2026-07-23 | min_wait_sec=5, min_move_ticks=2 | 3.997 | 1 | 0.076 | 12.92 |
| 2026-05-29 to 2026-07-23 | 2026-07-24 to 2026-08-06 | min_wait_sec=5, min_move_ticks=2 | 6.537 | 2 | 3.386 | 1143.36 |
| 2026-06-12 to 2026-08-06 | 2026-08-07 to 2026-08-20 | min_wait_sec=5, min_move_ticks=2 | 11.111 | 2 | -0.086 | -25.58 |
| 2026-06-26 to 2026-08-20 | 2026-08-21 to 2026-09-03 | min_wait_sec=5, min_move_ticks=2 | 4.896 | 1 | -1.120 | -194.88 |
| 2026-07-10 to 2026-09-03 | 2026-09-04 to 2026-09-17 | min_wait_sec=5, min_move_ticks=2 | 3.462 | 1 | 12.694 | 2164.36 |
| 2026-07-24 to 2026-09-17 | 2026-09-18 to 2026-10-01 | min_wait_sec=5, min_move_ticks=2 | 8.243 | 3 | 1.133 | 496.56 |
| 2026-08-07 to 2026-10-01 | 2026-10-02 to 2026-10-15 | min_wait_sec=5, min_move_ticks=2 | 6.410 | 3 | -0.734 | -382.26 |

## 1-minute: sample trades

**1. best: 2026-10-22 10:39:06 short 22 MNQ at 21929.75, stop 21934.25, exit 21900.25 at 10:46:28 (trail_stop), net $1270.72 = 6.42R**

![trade 1](momentum_pullback_2026-12-13_synthetic/60s_trade_01.svg)

**2. best: 2026-09-25 14:24:05 long 16 MNQ at 22195.25, stop 22190.25, exit 22219.75 at 14:28:09 (trail_stop), net $764.16 = 4.78R**

![trade 2](momentum_pullback_2026-12-13_synthetic/60s_trade_02.svg)

**3. best: 2026-11-04 14:05:07 short 13 MNQ at 22144.00, stop 22150.50, exit 22125.25 at 14:10:22 (trail_stop), net $471.38 = 2.79R**

![trade 3](momentum_pullback_2026-12-13_synthetic/60s_trade_03.svg)

**4. worst: 2026-11-17 14:45:05 short 24 MNQ at 22174.25, stop 22177.75, exit 22178.00 at 14:45:13 (initial_stop), net $-209.76 = -1.25R**

![trade 4](momentum_pullback_2026-12-13_synthetic/60s_trade_04.svg)

**5. worst: 2026-11-04 12:24:05 short 25 MNQ at 22142.75, stop 22146.50, exit 22146.75 at 12:24:24 (initial_stop), net $-231.00 = -1.23R**

![trade 5](momentum_pullback_2026-12-13_synthetic/60s_trade_05.svg)

**6. worst: 2026-10-09 14:02:07 long 17 MNQ at 21939.25, stop 21934.25, exit 21933.75 at 14:03:22 (initial_stop), net $-208.08 = -1.22R**

![trade 6](momentum_pullback_2026-12-13_synthetic/60s_trade_06.svg)

**7. typical: 2026-12-03 11:43:05 short 15 MNQ at 22138.50, stop 22144.00, exit 22140.00 at 11:44:23 (trail_stop), net $-63.60 = -0.39R**

![trade 7](momentum_pullback_2026-12-13_synthetic/60s_trade_07.svg)

**8. typical: 2026-09-29 14:23:05 short 18 MNQ at 21887.50, stop 21892.25, exit 21887.75 at 14:25:02 (trail_stop), net $-31.32 = -0.18R**

![trade 8](momentum_pullback_2026-12-13_synthetic/60s_trade_08.svg)

**9. typical: 2026-10-22 14:42:05 short 15 MNQ at 21851.75, stop 21857.00, exit 21854.25 at 14:43:00 (trail_stop), net $-93.60 = -0.59R**

![trade 9](momentum_pullback_2026-12-13_synthetic/60s_trade_09.svg)

**10. typical: 2026-10-06 12:28:07 short 15 MNQ at 21851.00, stop 21857.00, exit 21849.25 at 12:31:03 (trail_through_price), net $33.90 = 0.19R**

![trade 10](momentum_pullback_2026-12-13_synthetic/60s_trade_10.svg)

Plot key: candles (MNQ) over the NQ resting-liquidity heatmap (darker = more size), dashed line = liquidity level (reference candle extreme), orange step line = stop (initial, then trailing), triangle = entry, circle = exit, bars = NQ delta per candle.

## 3-minute candles: verdict

Verdict: INCONCLUSIVE. too few trades to tell; test: 7 trades, expectancy 1.1736R, PF 2.5367; validation: expectancy 0R, PF 0; walk-forward out-of-sample: 4 trades, expectancy 4.1858R.

Chosen configuration (picked on train, most stable region): exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5; filters: none.

No entry configuration reached 20 trades on train, so no configuration could be ranked: the pick below is the one with the most trades among equals, not a meaningful optimum. Treat every number in this section as too thin to judge.

Warning: the chosen configuration's validation result is much worse than train (flagged as overfit).

| Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak | Days positive % | Days at 1% stop % | Composite |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Train | 8 | 25.0 | 1443.58 | -147.64 | 250.16 | 1.597 | 3.26 | 2001.30 | 651.78 | 1.94 | 4 | 2.1 | 0.0 | 4.716 |
| Validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
| Test (run once) | 7 | 14.3 | 2113.56 | -138.87 | 182.91 | 1.174 | 2.54 | 1280.36 | 439.72 | 1.37 | 4 | 3.0 | 0.0 | 3.546 |
| Walk-forward out-of-sample | 4 | 50.0 | 1443.58 | -117.04 | 663.27 | 4.186 | 12.33 | 2653.08 | 234.08 | 7.40 | 2 | 2.5 | 0.0 | 10.551 |

![3-minute equity curve](momentum_pullback_2026-12-13_synthetic/180s_equity.svg)

## 3-minute: baseline and order-flow ablation

Each order-flow filter is switched on alone on top of the price-action baseline, then the filters that improved the train composite are combined. Train decides; validation shows whether it held. Overfit = validation composite under 0.5 x train, or expectancy turning negative.

| Configuration | Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak | Days positive % | Days at 1% stop % | Composite | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (all order-flow filters off) | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 | 154.44 | -1.00 | 1 | 0.0 | 0.0 | -2.699 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_pullback_delta | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_trigger_delta | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_entry_absorption | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_sweep_confirm | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_liquidity_real | train | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| + of_early_tighten | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 | 154.44 | -1.00 | 1 | 0.0 | 0.0 | -2.699 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |
| best combination: none (no single filter helped on train) | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 | 154.44 | -1.00 | 1 | 0.0 | 0.0 | -2.699 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0 | 0.0 | 0.000 |  |

Filters that improved the validation composite over the baseline: none.

## 3-minute: what each strict rule costs (baseline, one rule relaxed at a time)

Information only: these variants never feed the chosen configuration. They show how many trades each price-action rule removes and whether relaxing it helps or hurts out of sample.

| Variant | Period | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ |
|---|---|---|---|---|---|---|---|---|---|
| baseline as configured | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| premium zone 0.50 -> 0.30 of the range | train | 4 | 50.0 | 551.32 | -180.18 | 185.57 | 1.259 | 3.06 | 742.28 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| premium zone off (entry anywhere inside the range) | train | 10 | 50.0 | 433.96 | -165.40 | 134.28 | 0.861 | 2.62 | 1342.82 |
|  | validation | 4 | 25.0 | 653.80 | -126.71 | 68.42 | 0.444 | 1.72 | 273.68 |
| against-move cancel 8 -> 16 ticks | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| pullback may trade past the reference candle's far side | train | 6 | 33.3 | 400.53 | -134.34 | 43.95 | 0.232 | 1.49 | 263.68 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |
| momentum without the CVD slope | train | 1 | 0.0 | 0.00 | -154.44 | -154.44 | -1.072 | 0.00 | -154.44 |
|  | validation | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 |

## 3-minute: by sub-session and by side (chosen configuration)

| Bucket | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| afternoon (all periods) | 5 | 20.0 | 2353.82 | -131.95 | 365.20 | 2.368 | 4.46 | 1826.02 | 419.20 | 3.07 | 3 |
| midday (all periods) | 9 | 22.2 | 1323.45 | -145.12 | 181.23 | 1.134 | 2.61 | 1631.08 | 543.18 | 1.34 | 3 |
| ny_open (all periods) | 1 | 0.0 | 0.00 | -175.44 | -175.44 | -1.063 | 0.00 | -175.44 | 175.44 | -1.00 | 1 |
| long (all periods) | 6 | 16.7 | 2113.56 | -169.53 | 210.99 | 1.364 | 2.49 | 1265.92 | 643.80 | 1.43 | 4 |
| short (all periods) | 9 | 22.2 | 1443.58 | -124.49 | 223.97 | 1.423 | 3.31 | 2015.74 | 519.34 | 1.88 | 5 |

| Bucket | Trades | Win % | Avg win $ | Avg loss $ | Exp $ | Exp R | PF | Net $ | Max DD $ | Sortino | Longest losing streak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| afternoon (test only) | 2 | 0.0 | 0.00 | -120.64 | -120.64 | -0.695 | 0.00 | -241.28 | 241.28 | -0.83 | 2 |
| midday (test only) | 4 | 25.0 | 2113.56 | -138.83 | 424.27 | 2.667 | 5.07 | 1697.08 | 226.84 | 3.28 | 2 |
| ny_open (test only) | 1 | 0.0 | 0.00 | -175.44 | -175.44 | -1.063 | 0.00 | -175.44 | 175.44 | -1.00 | 1 |
| long (test only) | 3 | 33.3 | 2113.56 | -185.01 | 581.18 | 3.685 | 5.71 | 1743.54 | 203.84 | 4.03 | 1 |
| short (test only) | 4 | 0.0 | 0.00 | -115.80 | -115.80 | -0.710 | 0.00 | -463.18 | 463.18 | -0.87 | 4 |

## 3-minute: skips, daily rules and the decision log

Trades skipped because the stop was too wide for the 0.333% risk budget: 0 (train + validation + test, chosen configuration).

| Period | Capped 3rd trades | Their net $ | Of which losses | Days that ended below one win |
|---|---|---|---|---|
| train | 0 | 0.00 | 0 | 0 |
| validation | 0 | 0.00 | 0 | 0 |
| test | 0 | 0.00 | 0 | 0 |

Effect of the cap on train + validation: net $2001.30 with the cap vs $2001.30 with a normal-risk 3rd trade (+0.00); max drawdown $651.78 vs $651.78.

| Decision outcome | Count |
|---|---|
| no_setup | 13371 |
| setup_failed:pullback_holds_far_side | 11986 |
| setup_failed:pullback_fill | 10802 |
| momentum_none | 5591 |
| no_trigger | 305 |
| trigger_failed:not_against | 167 |
| trigger_failed:premium_zone | 128 |
| trigger_failed:no_return_to_open | 127 |
| trigger_failed:moved_min_ticks | 28 |
| trade | 15 |

## 3-minute: parameter sweep (train only, ranked by stability)

Entry grid: 180 points. Top 10 by neighbourhood stability:

| Entry values | Trades | Exp R | PF | Composite | Stability |
|---|---|---|---|---|---|
| max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 8 | 2.115 | 4.23 | 6.062 | -99.000 |
| max_wait_sec=45, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 8 | 2.115 | 4.23 | 6.062 | -99.000 |
| max_wait_sec=55, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 8 | 2.115 | 4.23 | 6.062 | -99.000 |
| max_wait_sec=30, min_move_ticks=4, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.115 | 5.51 | 8.313 | -99.000 |
| max_wait_sec=30, min_move_ticks=6, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.116 | 5.62 | 8.316 | -99.000 |
| max_wait_sec=45, min_move_ticks=4, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.115 | 5.51 | 8.313 | -99.000 |
| max_wait_sec=45, min_move_ticks=6, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.116 | 5.62 | 8.316 | -99.000 |
| max_wait_sec=55, min_move_ticks=4, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.115 | 5.51 | 8.313 | -99.000 |
| max_wait_sec=55, min_move_ticks=6, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 3.116 | 5.62 | 8.316 | -99.000 |
| max_wait_sec=30, min_move_ticks=2, min_wait_sec=8, pullback_fill_max=0.80, pullback_fill_min=0.40 | 5 | 2.260 | 4.14 | 6.374 | -99.000 |

Exit grid: 72 points (trail activation, interval, buffer, exit variant). Top 10:

| Exit values | Trades | Exp R | PF | Composite | Stability |
|---|---|---|---|---|---|
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 8 | 1.597 | 3.26 | 4.716 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 8 | 1.147 | 2.81 | 3.622 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=2, trail_interval_sec=5 | 8 | 2.115 | 4.23 | 6.062 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=2, trail_interval_sec=5 | 8 | 1.735 | 4.01 | 5.205 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=4, trail_interval_sec=5 | 8 | 2.085 | 4.13 | 5.965 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=4, trail_interval_sec=5 | 8 | 1.717 | 3.92 | 5.138 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=8, trail_interval_sec=5 | 8 | 2.026 | 3.93 | 5.770 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=8, trail_interval_sec=5 | 8 | 1.726 | 3.83 | 5.116 | -99.000 |
| exit_mode=trail, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=15 | 8 | 1.597 | 3.26 | 4.716 | -99.000 |
| exit_mode=candle_renew, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=15 | 8 | 1.147 | 2.81 | 3.622 | -99.000 |

Stable pick versus the sharpest train peaks, judged on validation:

| Configuration | Values | Train composite | Validation composite | Validation exp R | Result |
|---|---|---|---|---|---|
| chosen (most stable region) | exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 4.716 | 0.000 | 0.000 | overfit |
| entry sweep peak #1 (by train composite) | exit_mode=trail, max_wait_sec=30, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 4.716 | 0.000 | 0.000 | overfit |
| entry sweep peak #2 (by train composite) | exit_mode=trail, max_wait_sec=45, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 4.716 | 0.000 | 0.000 | overfit |
| entry sweep peak #3 (by train composite) | exit_mode=trail, max_wait_sec=55, min_move_ticks=2, min_wait_sec=5, pullback_fill_max=0.80, pullback_fill_min=0.40, trail_activation_r=0.5, trail_buffer_ticks=0, trail_interval_sec=5 | 4.716 | 0.000 | 0.000 | overfit |

## 3-minute: walk-forward (train + validation)

| Train window | Test window | Picked | Train composite | Test trades | Test exp R | Test net $ |
|---|---|---|---|---|---|---|
| 2026-05-01 to 2026-06-25 | 2026-06-26 to 2026-07-09 | min_wait_sec=5, min_move_ticks=2 | -2.673 | 0 | 0.000 | 0.00 |
| 2026-05-15 to 2026-07-09 | 2026-07-10 to 2026-07-23 | min_wait_sec=5, min_move_ticks=2 | -2.673 | 1 | 3.203 | 533.34 |
| 2026-05-29 to 2026-07-23 | 2026-07-24 to 2026-08-06 | min_wait_sec=5, min_move_ticks=2 | 1.036 | 2 | 7.312 | 2297.66 |
| 2026-06-12 to 2026-08-06 | 2026-08-07 to 2026-08-20 | min_wait_sec=5, min_move_ticks=2 | 10.527 | 0 | 0.000 | 0.00 |
| 2026-06-26 to 2026-08-20 | 2026-08-21 to 2026-09-03 | min_wait_sec=5, min_move_ticks=2 | 14.119 | 0 | 0.000 | 0.00 |
| 2026-07-10 to 2026-09-03 | 2026-09-04 to 2026-09-17 | min_wait_sec=5, min_move_ticks=2 | 14.119 | 1 | -1.085 | -177.92 |
| 2026-07-24 to 2026-09-17 | 2026-09-18 to 2026-10-01 | min_wait_sec=5, min_move_ticks=2 | 11.206 | 0 | 0.000 | 0.00 |
| 2026-08-07 to 2026-10-01 | 2026-10-02 to 2026-10-15 | min_wait_sec=5, min_move_ticks=2 | -2.724 | 0 | 0.000 | 0.00 |

## 3-minute: sample trades

**1. best: 2026-07-30 14:57:05 short 7 MNQ at 21259.75, stop 21271.00, exit 21091.00 at 15:31:49 (trail_stop), net $2353.82 = 14.94R**

![trade 1](momentum_pullback_2026-12-13_synthetic/180s_trade_01.svg)

**2. best: 2026-11-27 11:12:06 long 6 MNQ at 22135.50, stop 22122.25, exit 22312.25 at 11:57:34 (trail_stop), net $2113.56 = 13.29R**

![trade 2](momentum_pullback_2026-12-13_synthetic/180s_trade_02.svg)

**3. best: 2026-07-14 10:33:07 short 9 MNQ at 21272.25, stop 21281.50, exit 21242.00 at 10:50:32 (trail_stop), net $533.34 = 3.20R**

![trade 3](momentum_pullback_2026-12-13_synthetic/180s_trade_03.svg)

**4. worst: 2026-12-11 14:48:10 long 16 MNQ at 22697.00, stop 22691.50, exit 22691.25 at 14:48:40 (initial_stop), net $-203.84 = -1.16R**

![trade 4](momentum_pullback_2026-12-13_synthetic/180s_trade_04.svg)

**5. worst: 2026-06-16 11:45:05 long 15 MNQ at 21374.00, stop 21368.50, exit 21368.25 at 11:45:27 (initial_stop), net $-191.10 = -1.16R**

![trade 5](momentum_pullback_2026-12-13_synthetic/180s_trade_05.svg)

**6. worst: 2026-12-01 10:48:05 short 11 MNQ at 21945.50, stop 21953.00, exit 21953.50 at 10:48:49 (initial_stop), net $-189.64 = -1.15R**

![trade 6](momentum_pullback_2026-12-13_synthetic/180s_trade_06.svg)

**7. typical: 2026-11-10 10:24:05 short 6 MNQ at 21998.50, stop 22012.25, exit 22012.50 at 10:30:31 (initial_stop), net $-175.44 = -1.06R**

![trade 7](momentum_pullback_2026-12-13_synthetic/180s_trade_07.svg)

**8. typical: 2026-05-21 13:00:05 short 7 MNQ at 21220.25, stop 21231.50, exit 21231.75 at 13:03:48 (initial_stop), net $-169.68 = -1.08R**

![trade 8](momentum_pullback_2026-12-13_synthetic/180s_trade_08.svg)

**9. typical: 2026-11-11 13:09:05 long 7 MNQ at 22408.00, stop 22397.00, exit 22396.75 at 13:11:04 (initial_stop), net $-166.18 = -1.08R**

![trade 9](momentum_pullback_2026-12-13_synthetic/180s_trade_09.svg)

**10. typical: 2026-09-08 14:24:10 long 8 MNQ at 21882.75, stop 21872.50, exit 21872.25 at 14:24:55 (initial_stop), net $-177.92 = -1.08R**

![trade 10](momentum_pullback_2026-12-13_synthetic/180s_trade_10.svg)

Plot key: candles (MNQ) over the NQ resting-liquidity heatmap (darker = more size), dashed line = liquidity level (reference candle extreme), orange step line = stop (initial, then trailing), triangle = entry, circle = exit, bars = NQ delta per candle.

## Assumptions not fixed by the task

- THIS RUN USES SYNTHETIC DATA (seeded random walk). It proves the pipeline works end to end; its numbers say nothing about the strategy's edge.
- Candle prices (OHLC, levels, stops, fills) come from MNQ; delta, CVD, sweeps, absorption and the book come from NQ. NQ levels are mapped to MNQ prices with the per-second NQ-MNQ basis, so a roll-day contract mismatch does not shift levels.
- NQ trades are taken from the NQ mbp-10 file (which carries every trade), so no separate NQ trades file is bought.
- Decisions run on a 1-second clock: the trigger is checked at the end of each second from min_wait_sec to max_wait_sec; stops are checked against every MNQ trade between those decisions.
- Momentum: over the last N candles, net move, number of candles in the direction, lower highs / lower lows between the first and second half of the window, and the NQ CVD slope. The CVD slope is part of the 3.1 default and stays on in the baseline; the baseline turns off only the six order-flow filters of section 4.
- Reference candle: the most recent candle in the momentum direction among the last max_ref_lookback candles, with at least min_ref_range_ticks of range and 1 to 3 pullback candles after it. The pullback must not trade past the reference candle's far side.
- Pullback fill = how far the pullback candles' extreme reached back into the reference range, as a share of the range.
- Premium zone = the entry price must sit at or above premium_zone_min of the reference range (short; mirrored for a long), measured at the trigger, after the candle has already moved min_move_ticks. With a 30-70% fill and a 50% premium zone this leaves a thin window; the rule-sensitivity table shows how many trades it removes.
- against_cancel_ticks = 8 (2 NQ points): with 4 ticks, ordinary second-to-second noise cancelled most candles. The rule-sensitivity table shows the effect of doubling it.
- "Not returned to the candle open": after the first second that traded beyond the open in the momentum direction, no later second traded back to the open. A candle that first moves against_cancel_ticks against momentum gets no entry.
- Sizing uses the last price at the trigger; R is measured from the actual fill to the initial stop.
- The capped third trade (after two wins) is sized with round-turn commission and one tick of stop slippage included, so its planned loss stays within the smaller win; a gap through the stop can still exceed it, and the report counts that.
- Trailing starts once the best price reached +trail_activation_r x initial risk (MFE). With trail_interval_sec = 0 the trail updates at each candle close. Stops are whole ticks, so they are always on the 0.25 grid; Decimal prices round away from the position.
- of_early_tighten acts only once trailing is active (no early breakeven): on absorption against the position or a sharp delta flip it moves the stop behind the forming candle at once.
- Absorption (trades-based): within absorption_window_sec, at least absorption_min_volume NQ contracts traded aggressively at the window's extreme while nothing traded beyond it; with book data the resting size there must also refill to absorption_refill_ratio of its start.
- Spoof tracking without MBO: a level whose size jumps by large_order_min_size and later drops by most of it, not explained by trades at that price, while price never came within spoof_touch_ticks, counts as a pulled (likely spoofed) order.
- Sweeps: fills with the same ts_event and aggressor side spanning sweep_min_levels or more prices.
- A trade still open at 16:00 is closed at the last price with slippage. No entries after the no_entry_after time.
- Commission + exchange + NFA fees: $0.62 per contract per side ($1.24 round turn), the same $1.24 round turn the repository's fill engine uses.
- Starting equity $50000; equity carries over from day to day and risk is 0.333% of current equity.
- Parameter sweeps are staged to stay affordable: the entry grid first (exit values at their defaults), then the exit grid at the chosen entry. The walk-forward re-picks min_wait_sec x min_move_ticks in each window with the other values fixed at the chosen ones.
- A configuration needs at least 20 train trades to be ranked; stability = median composite of a grid point and its one-step neighbours.
- Timestamps: every event is ordered by ts_event. Raw files are cached as Databento CSV (zstd); the per-second arrays are cached as .npz.
