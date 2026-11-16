# Databento: buying and importing MNQ history

Instead of recording sessions live for hours, you can buy months of past MNQ order-book data from
Databento and use it at once: every day becomes a recorded session you can replay, research and
paper-test on. **Historical only**: the live feed stays Bookmap.

## What you need

* A Databento account (databento.com). New accounts have come with free credit; check the current
  offer on their site. Pay as you go is enough; no subscription plan is needed for history.
* Your API key: in the Databento portal, **API Keys**. It starts with `db-`.

## Buy and import from the app

1. Double-click **Databento Import** on the desktop (or run
   `.venv\Scripts\pythonw.exe -m tools.databento_import_app` in the project folder).
2. In **Download from Databento**, press **Set key…** and paste your key. It is saved in your Windows
   profile (`%APPDATA%\MNQ Intelligence\databento_api_key.txt`), never in the project folder, and only
   its last four characters are ever shown.
3. Choose the **History** (the last 1, 5, 20, 60, 120 or 250 trading days, up to yesterday) and the
   **Hours**:
   * **Trading hours only, 09:30–16:50 New York** (the default): every weekday from the opening bell to
     just after Lucid's 16:45 auto-close. It covers everything the paper account trades (the governor
     trades 09:35–16:15 and is flat by 16:40) and costs far less than whole days. The overnight high
     and low are then unknown (the data starts at the bell, so no half-night "overnight" level is
     invented); setups that need them are skipped on those days.
   * **Whole day, 24 hours**: the full CME session. Much more expensive: on 2026-11-09 Databento quoted
     $68.55 for one calendar week of whole days, about $13 per trading day.
4. Press **Check price**. Databento quotes exactly the days you do not have yet. Nothing is bought.
5. Press **Buy and import ($…)** and confirm the exact price. The app buys the data, waits while
   Databento prepares it, downloads one file per day, and imports it. Progress shows in the
   **Progress** card; **Stop** stops at the next safe point.
6. After the last day imports, the same **Progress** card continues automatically through two steps:
   **Step 1** reads each new day ONCE and, from that one read, writes its replay labels, the
   entry-candidate research of every variant, and the machine-learning rows of every stop/target
   size (they are stored per day, so a day is never replayed for training again). Days run side by
   side, the largest first. **Step 2** trains and validates the offline models from the stored rows
   (about a minute) and writes the report. On the 16-logical-CPU PC the five days of 2026-11-02..06
   took 27 minutes from nothing (the largest day, 93 million events, sets that time on its own);
   days that are already done are checked and skipped in about a minute for all five.
   It never promotes a model or enables LIVE trading.
7. Nobody has to start, restart or check it. The importer queues the work; the recording backend
   checks every 10 minutes (and the importer every time it opens) that every imported day - and every
   live recording fit for training - has been processed for the current code and settings, and that
   the models were trained on the current data and code (a new trainable session or a commit retrains
   them). It restarts the work if the PC restarted, it crashed, or a strategy setting changed. After
   each run it checks its own results (current labels, no research left waiting); anything missing is
   retried. Each report ends with that self-check, a scoreboard of every strategy variant over all
   sessions after costs, and the model verdicts. What each day went through is saved in
   `data/research_state/import_pipeline_done/`; a day that keeps failing is retried three times and
   then shown as failed in the report until its data, the code or the settings change. Workers are
   below-normal priority with one compute thread each, at most 10 on this PC (`BACKGROUND_MAX_WORKERS`
   in `app/runtime/background_limits.py` - lower it first if the PC ever shuts down under load), and
   they end by themselves if the process that started them dies.
8. While it runs, the bar includes a local-clock ETA and completed model results appear incrementally
   on **Research and Model Health** and **Reports**. Imported Databento sessions are pinned at the top
   of **Sessions and Replay**, so newer short captures cannot hide them. When the whole pipeline ends,
   Windows shows a desktop notification; success or failure remains saved in the progress file too.

Need a specific range instead? Use the command line (below).

## The money rules

* **Nothing is bought without your confirmation of the exact price**, and a purchase never spends more
  than you confirmed: the price is checked again just before buying, and nothing is bought if it rose.
* **No day is paid for twice.** Days already imported are left out of the price. Every day bought is
  written to `data/.databento_downloads/jobs.json` the moment it is bought, so a run that was stopped,
  timed out or crashed continues from that purchase instead of buying again. Only if Databento has
  expired that purchase (it keeps prepared files for a limited time) is the day priced again, and you
  confirm again.
* **A slow or silent Databento does not end a paid run.** Calls that buy nothing (the price, a job's
  progress, its file list, a download) are tried again for about 8 minutes, and a job being prepared is
  waited out through up to 20 unanswered checks in a row. A purchase is never sent twice: if its reply
  is lost, the app asks Databento whether it went through and continues with that job; if Databento
  shows no such job, the run stops and says to look under **Download center** in the Databento portal
  before buying that day again.
* Charges go to your Databento account, free credit first.

## How big and how long (first real day, 2026-11-02, trading hours)

| | |
|---|---|
| Price | about $8.80 a day ($44.02 for 5 trading days) |
| Download | 1.5 GB per day (`.csv.zst`), deleted once imported |
| Rows | 44.8 million book updates, 1.34 million trades |
| Import | about 4 minutes per day |
| Kept on disk | about 450 MB per day |

When you confirm, every day of the purchase is bought at once (a second apart), so Databento prepares
them side by side; bought one at a time, each day waited for the one before it (a single trading day
took 15 minutes to over 2 hours to prepare on 2026-11-15). Each day is then downloaded as soon as
Databento has it ready, whichever comes first, so one slow day never holds back the others; if
Databento makes no progress for 4 hours, the run stops with the waiting days still paid for, and the
next **Check price** and **Buy** downloads them without paying again. Each day is imported as soon as
its file is downloaded, and the file is deleted once the day is in, before the next one is fetched. A long range therefore needs free space for one day's download at a
time (1.5–2.7 GB) plus about 450 MB per day kept, and a run that stops part-way has already imported
every day it downloaded.

## What exactly is bought

| Setting | Value |
|---|---|
| Dataset | `GLBX.MDP3` (CME Globex) |
| Schema | `mbp-10`: the top 10 price levels of the book, with every trade (no separate trades file needed) |
| Symbol | `MNQ.v.0`: each day, the MNQ contract with the most volume (one contract a day) |
| Format | CSV, zstd-compressed, one file per UTC day, with the contract symbol |
| Hours | trading hours only: 09:30–16:50 New York of each weekday, one purchase per day (a Databento batch has one start and one end); whole day: whole UTC days |

A day imported with trading hours only counts as imported: buying the same day again as a whole day
is skipped. Choose the hours before buying a range.

Imported order books have 10 levels; live Bookmap recordings have up to 20. Every book feature the
strategy and machine learning use reads only the top 10 levels of each side, live and imported alike
(since 2026-11-09), so a day imported from Databento and a day recorded live are measured the same way.

### One-minute bars for the slow-rule test

The card's **Data** choice has a second option: **One-minute bars: NQ and ES since 2010**. They are
the data of the pre-registered slow-rule test (`docs/SLOW_RULES_PREREGISTRATION.md`, run by
`app/research/slow_rules/`). History and Hours do not apply and are greyed out.

| Setting | Value |
|---|---|
| Dataset | `GLBX.MDP3` |
| Schema | `ohlcv-1m`: one open/high/low/close/volume bar per minute that traded |
| Symbols | `NQ.v.0` and `ES.v.0`: the most-traded contract each day (one purchase each) |
| Range | 2010-06-06 (the dataset's first day) to yesterday; a later purchase buys only the days after the stored bars |
| Format | CSV, zstd-compressed, one file per month |

Check price shows both prices and the total; Buy asks you to confirm that exact amount, exactly as for
order-book days. A paid job that was not downloaded is kept in
`data/.databento_downloads/bars_ledger.json` and fetched by the next Check price and Buy without
paying again. The bars are stored in `data/bars/ohlcv-1m/<symbol>.parquet`; the downloaded files are
deleted once stored. The backend notices the new files within about 10 minutes and runs the test by
itself (the window also starts it straight away). The verdict shows on the Paper Trading page.

## Command line

```
py -m tools.databento_download --days 5                        # price only: buys nothing
py -m tools.databento_download --start 2026-08-01 --end 2026-08-31 --hours full
py -m tools.databento_download --days 20 --buy --max-cost 40   # buys only if it costs $40 or less
```

`--days` counts trading days back from yesterday; `--hours rth` (the default) or `--hours full`.

The key comes from `DATABENTO_API_KEY` or the one saved from the window. `--max-cost` is your
confirmation; without `--buy` nothing is ever bought. `--allow-training` lets machine learning train on
the imported days.

## Files you download yourself

You can still buy on databento.com and drop the files on the window (or on the desktop shortcut). Use:
GLBX.MDP3, `mbp-10`, one contract such as `MNQ.v.0`, **CSV** encoding (zstd or gzip compression is
fine), split by day. Databento's binary DBN format is refused, with a message asking for CSV.

## Where things go

* Sessions: `data/raw/<day>/session_<day>T000000Z__databento/`. They appear on the **Sessions and
  Replay** page of the main app within about half a minute. Importing the same day twice is skipped.
* Downloads wait in `data/.databento_downloads/` and are deleted once imported; files that could not be
  imported are kept so a retry does not need to buy them again. Both folders are gitignored.
* Imported days count for replay and research when the importer's quality checks pass. The desktop
  importer now checks *Let machine learning train on this data* by default and automatically starts the
  offline pipeline after import; untick it to keep a batch replay/research-only. The command-line importer
  still requires `--allow-training`. For days already imported:

  ```
  py -m tools.databento_training          # which imported days may train, and why not
  py -m tools.databento_training --on     # let machine learning train on them (--off to undo)
  ```

  The data is never changed, and a day whose quality checks failed stays out of training. A day may
  train when at most 1 trade in 10,000 had no buyer/seller side (Databento marks a few a day; they are
  left out); more than that keeps it replay-only.
* After an import the walk-forward volatility history is updated, so imported first hours count
  towards the 30 days its labels need.

## Safety

* `app/importers/databento_api.py` is the only module allowed to use the network (a user-approved
  exception recorded in `AGENTS.md`). It never trades and never talks to a broker.
* The key is sent only to `*.databento.com` over HTTPS. A download link that redirects anywhere else
  does not receive it.
