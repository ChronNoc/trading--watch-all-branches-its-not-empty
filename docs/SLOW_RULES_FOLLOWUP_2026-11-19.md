# Prospective MNQ execution study

Registered November 19, 2026. The November 16 study retains its own evaluator and first verdict. This follow-up opens only after an official pass. An official result with zero passes closes this family.

## Enrollment

Use the first 250 CME dates with scheduled New York regular hours strictly after the latest of November 19, the original official publication date in New York and both official historical endpoints. Fix the dates before scoring. Require complete, single-contract MNQ minute bars on every enrolled date. Missing days stay pending. An early close contributes its scheduled minutes. Keep the three November 2026 holdout dates sealed. Up to 260 complete prior recorded sessions may initialize rolling features. Never use those days in the result.

## Comparisons

Use the registered signals and clocks on MNQ. Each comparison uses the same MNQ minute opens, closes and actual contract identifiers on the same dates. This is a one-contract bar simulation. Limit exits fill at their limit, stops gap through at the opening price and the adverse exit wins when both barriers are touched. Charge 4.48 ticks per completed round trip, then report a second scenario at 6.48 ticks. Positions within each variant are sequential. Compare variants separately.

- **R1** compares the original signal with two signals at the same 15:30 entry. The first uses the change from previous close to today's open. The second uses the change from today's open to the 15:30 signal price.
- **R1b** compares entry at 10:00 and 15:30 using the identical 10:00 signal and session close.
- **R1t** compares gated and ungated momentum. Report the number of active days, base and stressed totals for both.
- **R2** compares immediate 09:35 entry with a confirmed break. Starting at 09:35, require a completed minute closing strictly beyond the opening five-minute high or low in the original candle's direction. Enter at the next minute open, with the same opposite range boundary and 10R target. Report net after removing the best day for each.
- **M1** reports scheduled-announcement and ordinary dates separately. An optional archived daily schedule in `data/research/slow_rules/announcement_calendar.json` maps ISO date to `{"scheduled": true, "known_at": "2027-01-04T12:00:00Z"}`. Only explicit true or false snapshots timestamped before the session open count. Dates without that evidence are unknown.
- **M2** compares 7, 14 and 28 prior observations at the same price checks. Flag a volatility jump when the prior day's high-low range divided by its open exceeds twice the mean over the 20 preceding sessions. Report each group's net separately.

## Reporting

For every variant publish daily net dollars including zero-trade days, number of traded days, base and stressed net, maximum closed-trade drawdown and net excluding its best day. The report is descriptive. There is no winner selection, promotion or second look at an incomplete deciding sample. Publish once and retain the dates, data hashes, evaluator hashes and cost assumptions with the report.
