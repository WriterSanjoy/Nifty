# Nifty Trend Dashboard

A static dashboard that reads daily (end-of-day) prices for the Nifty 50 and Nifty Next 50 stocks and their indices (one tab each), computes trend, momentum and volume indicators, adds market context (India VIX, Nifty options, FII/DII flows), and adds a third tab of 1-hour entry-timing setups. Every stock gets a **Strength** rank (0 to 100) and one **Signal** (BUY, HOLD, WAIT or AVOID) with a plain-language reason. Everything is shown on one page.

It is for **your own decision support**, not a trade signal or investment advice. The Signal was backtested on 2012–2026 data of these 100 stocks; the edge is modest (see "What the backtest found" below).

This guide is also available from the dashboard: click **Guide & signal logic ↗** at the top right of the page. It opens this README as a readable page in a new tab (`guide.html`, regenerated from this file every time `build_data.py` runs).

## Signal reference: the Strength Signal (default)

Version 2 of the Signal, built after the backtest showed that the first version's exhaustion rules did not hold up (see below).

**Strength (0 to 100).** Each stock is ranked across all 100 stocks (Nifty 50 and Next 50 together) on four slow measures:

1. 12-1 month return (price 1 month ago vs 12 months ago)
2. 6-month return
3. Height above the 52-week low
4. Price vs the 200 DMA

The four ranks are averaged and ranked again, so 100 is the strongest stock today and 0 the weakest. A measure needs at least 20 stocks with enough history to count; a stock without enough history shows no Strength and a WAIT.

| Strength | Signal | Meaning |
|---|---|---|
| 80 to 100 | **BUY** | Top fifth of the 100 stocks |
| 60 to 79 | **HOLD** | Above average |
| 20 to 59 | **WAIT** | Middle or weak |
| 0 to 19 | **AVOID** | Weakest fifth |

The 1-Hour tab adds the hourly setup (Pullback, Re-entry trigger and so on) as a **timing note only**; it never changes the Signal, because the backtest found no reliable hourly timing edge. The daily exhaustion flags (Exh) are still shown but are information only.

### What the Signal does not do

- **No sell or exit signal.** The test found no reliable way to call a top. AVOID means weak relative to the others, not "sell".
- **It ranks stocks; it does not time the market.** In a falling market the top fifth can still fall.
- **VIX, PCR and FII/DII flows are not part of it.**
- **The edge is modest and has been weak since 2024.**
- **As fresh as your last run**, using completed daily bars.

### What the backtest found (100 stocks, 2012–2026, entry at the next open, 0.15% costs, measured against the average stock)

- **The old exhaustion rules did not hold up.** A bullish stock with exhaustion flags did *better*, not worse, and the old WATCH ↺ and BUY ↺ calls did worse.
- **Short-term indicators (RSI, MFI, Fisher, 1-week and 1-month returns, volume) had no stable predictive value.**
- **Slow measures did, in both halves of the history:** 12-1 month return, 6-month return, height above the 52-week low, price vs 200 DMA. These are the four Strength inputs.
- **Strength top fifth vs weakest fifth:** +0.54% vs −0.24% over 20 days (spread +0.75%, t 2.4); over 60 days the spread was +2.43% (t 3.7). The top fifth beat the weakest fifth in 11 of 15 years, but was weak or negative in 2024–2026.
- **No evidence** for a leader-fading exit signal or for hourly timing.
- **Caveats:** the stock list is today's, so companies that fell out of the index are missing (survivorship bias, which flatters momentum); events overlap and cluster; many things were tested on one history. Treat the numbers as a guide, not a promise.

### Switching back

`SIGNAL_MODEL = "legacy"` at the top of the Signal section of `build_data.py` restores the first version (described below). Changing the model starts a fresh baseline in the signal-change log, so you do not get a burst of fake changes.

## Legacy Signal (only used when `SIGNAL_MODEL = "legacy"`)

Every stock gets one Signal. It is built from three layers, then a fixed decision order (first match wins).

1. **Daily trend label** (Bullish, Neutral or Bearish): is the stock in an uptrend or a downtrend? (See "How the score works" below.)
2. **Daily exhaustion checks** (0 to 3 flags): has the move already run its course? For a Bullish or Neutral stock the checks look for a tiring **up-move** (a possible top). For a Bearish stock they look for a tiring **down-move** (a possible bottom).
3. **Hourly setup** (from completed 1-hour bars): is there a good time to act inside the daily trend?

Where the layers disagree, the **daily exhaustion checks win**: an hourly re-entry inside an exhausted daily up-move is not treated as a buy.

### The six signals at a glance

| Signal | In plain words |
|---|---|
| **BUY** | Daily uptrend, move not tired, and the hourly has just turned up. Also, marked **↺**, an early reversal off a bottom (see below) |
| **WATCH** | A setup is forming but not confirmed: a dip inside an uptrend, or (**↺**) a downtrend that looks exhausted |
| **HOLD** | In an uptrend with no fresh entry signal. Nothing to add; nothing alarming |
| **WAIT** | No clear daily trend, hourly trend down, or the up-move looks mature. Avoid a fresh entry |
| **REDUCE** | The up-move looks exhausted and the hourly trend is also turning down. If you hold it, review the position |
| **AVOID** | Daily downtrend with no sign yet that it is exhausted |

**↺** marks a counter-trend bottoming setup: the daily trend is still Bearish. These are higher risk than the others. There is **no sell or short signal**; REDUCE is the closest to an exit warning.

### Decision order (first match wins)

**Stocks with a Bearish daily label**

1. 2 or more down-move exhaustion flags, **and** the hourly trend is Up, **and** price is above the daily 20 DMA → **BUY** (↺ early reversal)
2. 2 or more down-move exhaustion flags (turn not yet confirmed) → **WATCH** (↺)
3. Fewer than 2 flags → **AVOID** (a single flag is mentioned in the reason)

**Stocks with a Neutral daily label**

4. Always → **WAIT** ("no clear daily trend")

**Stocks with a Bullish daily label**

5. 2 or more up-move exhaustion flags **and** the hourly setup is Early warning or Hourly weak → **REDUCE**
6. 2 or more up-move exhaustion flags otherwise → **WAIT** (up-move looks mature; avoid a fresh entry, and if you hold it consider tightening the stop)
7. The hourly setup is Early warning or Hourly weak (fewer than 2 flags) → **WAIT** (wait for the hourly to turn up)
8. 0 flags and the hourly setup is Re-entry trigger → **BUY**
9. 0 flags and the hourly setup is Pullback → **WATCH**
10. Anything else (Trend intact, Extended, or one exhaustion flag) → **HOLD**

### Layer 1: daily trend label

The label comes from the score: **Score = 0.5 × T + 0.3 × M + 0.2 × V**. At +0.35 or above it is Bullish, at −0.35 or below Bearish, otherwise Neutral. T (trend), M (momentum) and V (volume) are defined in "How the score works" further down.

### Layer 2: exhaustion checks

Each check is a flag. The count (0 to 3) is shown in the **Exh** column. Only the side that matches the stock's daily label is counted and shown: red numbers = up-move tiring, green numbers = down-move tiring.

| Check | Tiring up-move (Bullish or Neutral stock) | Tiring down-move (Bearish stock) |
|---|---|---|
| **RSI** (daily, 14) | RSI peaked at **75 or more** within the last 10 sessions and is now at least **6 points lower** | RSI fell to **25 or lower** within the last 10 sessions and is now at least **6 points higher** |
| **Fisher** (daily, length 9; trigger = previous bar) | Fisher is **below its trigger** (it has turned down) after peaking at **+2.0 or more** within the last 10 sessions | Fisher is **above its trigger** (it has turned up) after a low of **−2.0 or lower** within the last 10 sessions |
| **ADX** (daily, 14) | ADX is **40 or more and no longer rising** (not above its value 3 sessions ago). Same check on both sides: a very mature trend, in either direction | Same |

Two or more flags means the move looks exhausted. The RSI/MFI divergence flag is deliberately **not** counted: on random price paths it fired on about 45% of uptrends, which is too noisy to drive a signal. It is still shown as an ordinary flag.

### Layer 3: hourly state and setups

**Hourly state** is computed on completed hourly bars: EMA 20 and 50, supertrend (10, 3), RSI, MFI, ADX and ATR.
- **1H trend** = Up if the hourly supertrend is up and price is above the hourly 50 EMA; Down if both are down; Mixed otherwise.
- "Fresh" means the hourly supertrend flipped within the last 6 bars (about one trading session).

**Setups** (daily label × hourly state; the rules are in `classify_setup()`):

| Setup | Rule |
|---|---|
| Re-entry trigger | Daily Bullish, hourly supertrend turned up within the last 6 bars |
| Pullback | Daily Bullish, hourly supertrend still up, price below the hourly 20 EMA and hourly RSI below 50. A dip inside an uptrend |
| Early warning | Daily Bullish, hourly supertrend turned down within the last 6 bars |
| Extended | Daily Bullish, hourly up, hourly RSI at 72 or above. Stretched in the short run |
| Trend intact | Daily Bullish, hourly up, none of the above |
| Hourly weak | Daily Bullish, but the hourly supertrend has been down for a while |
| Bounce in downtrend | Daily Bearish, hourly supertrend freshly up |
| Downtrend: avoid | Daily Bearish otherwise |
| No daily trend | Daily Neutral |

The final Signal uses the setup name for Bullish stocks. For Bearish stocks it uses the 1H trend (Up) and price vs the daily 20 DMA instead, so a bounce that is a few bars old can still confirm.

### Worked examples

| Situation | Signal |
|---|---|
| Daily Bullish, daily RSI came down from 78, Fisher turned down, ADX 40 and flat; hourly says Re-entry trigger | **WAIT**. Three flags: the up-move looks mature, so the hourly re-entry is not treated as a buy |
| Daily Bullish, no flags, hourly dipping under its 20 EMA with RSI under 50 | **WATCH**. If the hourly then turns up it becomes **BUY** |
| Daily Bullish, 2 flags, and the hourly supertrend just turned down | **REDUCE** |
| Daily Bearish, RSI bounced from 22, Fisher turned up from −2.4; hourly still down | **WATCH** ↺ (a base may be forming; wait for the turn) |
| Same stock a few sessions later: hourly trend Up and price back above the daily 20 DMA | **BUY** ↺ (early reversal, against the daily trend, higher risk) |
| Daily Bearish, still falling, no flags | **AVOID** |

### What the legacy Signal does not do

- **No sell or short signals.** The bearish side only ever moves AVOID, then WATCH, then BUY (early).
- **A Neutral stock is always WAIT.** A stock coming off a bottom usually passes through Neutral and shows WAIT until the daily label turns Bullish.
- **VIX, PCR and FII/DII flows are not part of the Signal.** They are context cards only.
- **Backtest did not support it.** See the backtest findings above.
- **As fresh as your last run** of the script, using completed daily and hourly bars only.

### How the defaults were chosen

As a sanity check, the exhaustion rules were run on random price paths. On random price paths with a mild upward drift, about **13%** of those that ended **Bullish** showed 2 or more flags; on paths with a mild downward drift, about **8%** of those that ended **Bearish** did (roughly 290 paths each). An earlier, more sensitive setting for the up side (RSI 70, Fisher 1.5) flagged 20% to 31%, which would have called too many ordinary dips WAIT. The bearish side is intentionally a little stricter, because catching a falling stock too early is the costly mistake. Random paths are not real markets, so this only shows that the signal is not absurdly jumpy. Tune the thresholds from a backtest on real data, not from this.

## Pre-trade check (the six-gate checklist as a card)

The **Pre-trade check** sub-tab (Nifty 50 and Next 50 tabs) turns the "Master Pre-Trade Step-In Checklist" into a card. Pick the instrument (NIFTY, or any Nifty 50 / Next 50 stock), weekly or monthly expiry, and let it follow the outlook or force a trade type. Each line shows pass, warning, failing or information, with the numbers behind it, and a banner at the top gives GO, CAUTION, NO-GO or WAIT.

| Gate | What is checked automatically |
|---|---|
| 1 Technical | Close against the 21 EMA, outlook +20% / -20%, 4H or 1D NET of 3 or more in the trade direction, weekly NET agreeing, ADX state |
| 2 Heavyweights and Bank Nifty | At least 5 of the 8 largest stocks (by market cap) on the trade's side; Bank Nifty not against it |
| 3 Volatility | India VIX band (under 11.5 low, 11.5 to 20 ideal, over 20 high; you can type a live VIX) and VIX minus 20-day realised volatility at zero or above |
| 4 Positioning and events | FII index futures long share (under 30% warns for Bear Call Spreads); RBI, Fed and heavyweight results inside the holding period |
| 5 Strikes | Short strike at 2.0 x 1D ATR (weekly) or 3.5 x (monthly), 2.5 x and 4.0 x when VIX is 20 or more; outside the straddle range; at or beyond the OI wall; protection leg 300 points further out (stocks: 1.5% to 3%) |
| 6 Execution | The stop, 50% and 75% take-profit levels on the spot price, and five tick-boxes (delta, basket order, profit booking, exit rule, physical settlement) |

It also gives lots from your maximum risk, spread width, net credit and lot size, the same arithmetic as the Pine script. The ticks and inputs are kept in this browser. The checks apply your rules; they do not test whether the rules work, and this is not advice. "Heavyweights" are the largest stocks by market cap from Yahoo, which may differ slightly from your list of eight. Delta cannot be computed from the data here, so it stays a manual tick.

## Market cards: VRP, FII futures, heavyweights, expected move, events

Four additions to the existing cards on the Summary tab:

- **India VIX card: VRP.** Realised volatility of Nifty over 20 and 10 sessions (annualised, close to close) and the spread India VIX minus the 20-day figure. Positive: option premiums are rich (good for sellers); negative: the market is moving more than options price in. A rule of thumb, not a signal.
- **FII / DII card: FII index futures.** Long and short contracts of FIIs in index futures from NSE's daily participant-wise open interest file, the long share (below about 30% is heavily short, above about 60% mostly long) and the net contracts with the day's change. The history builds up in `history.json`, one day per run. NSE publishes the file after the close and sometimes blocks cloud servers: if it cannot be read the card says so in the data notes.
- **Breadth card: heavyweights and Bank Nifty.** The eight largest stocks of the tab by market cap (from Yahoo, refreshed daily) with their trend labels, Bank Nifty's trend, and a one-line verdict: aligned bullish, aligned bearish, narrow strength (the index is Bullish but the heavyweights or Bank Nifty do not confirm), heavyweights stronger than the index, or mixed. The count of heavyweights is `HEAVY_N` in `build_data.py`.
- **Nifty options card: expected move and events.** The nearest ATM straddle price (call plus put), shown as a percentage of spot, the range it implies by expiry, and the one standard deviation move from ATM implied volatility. Below it an event calendar: Nifty expiries, results of the heavyweights (Yahoo dates, can be estimates) and your own dates from `events.json`, for example RBI and US Fed decisions. Edit `events.json` in the repo and the next build picks it up (format: `{"date": "2027-02-05", "text": "RBI policy decision"}`). It ships with the FOMC and RBI dates published by the Fed and the RBI up to March 2027; add the Union Budget and others yourself.

The market cards appear on the Nifty 50 tab (they are market-wide); the heavyweight alignment appears on both tabs.

## Radar (the TradingView scanner, ported)

Your Pine script "Positional Credit Spread Scanner v8" is built into the dashboard, so that a stock that has come on the radar can be checked on six timeframes without opening TradingView. The scoring rules are the script's own:

| Check | +1 | -1 | 0 |
|---|---|---|---|
| ADX (14) | above 25 and +DI above -DI | above 25 and -DI above +DI | 25 or below |
| RSI (14) | above 52 | below 48 | 48 to 52 |
| MFI (14, on hlc3) | above 52 | below 48 | 48 to 52, or no volume |
| Fisher (9) | above its previous value | below it | equal |

The four scores add up to **NET** (-4 to +4) on each of 15m, 30m, 1H, 4H, 1D and 1W. **Outlook %** = NET weighted 15m 5%, 30m 5%, 1H 10%, 4H 25%, 1D 30%, 1W 25%, divided by 4. +20% or more is a mild bull, +50% strong; -20% and -50% are the bear side; in between is sideways. The **daily arrow** ("BUY zone") needs daily NET 3 or more, outlook +20% or more and a close above the 21 EMA ("SELL zone" is the mirror image). The stop is 2 x daily ATR below the close, 2.5 x when India VIX is 20 or higher.

Where to find it: an **Outlook** column in the Stocks table, and a **Radar** sub-tab on the Nifty 50 and Next 50 tabs. The sub-tab shows the full six-timeframe table for one stock (and the index), its stop, a quantity based on the risk amount saved in Position size, and a one-line **Decision** that joins the Action with the timeframes, for example "Higher timeframes up, lower ones down: a pullback is under way. Wait for the 1H and 30m to turn". The list below shows the stocks whose Action is BUY or WAIT, those on your Quality list and your starred stocks; "All" shows every stock.

Differences from TradingView: only completed bars are used (TradingView also shows the bar in progress); the weekly bar is built from daily data (Friday close); the 4H bars are built from Yahoo's hourly bars (09:15 to 13:15 and 13:15 to the close); and Yahoo keeps only about 30 to 60 days of 15m and 30m bars, so those rows show the present state only and cannot be backtested. The strategy and lot-size rows of the script are for index option spreads and are not ported; the stop and quantity above are the cash-share equivalents. Every build appends each stock's outlook to `radar_log.csv` so that it can be reviewed after a few weeks. The numbers are in the `RADAR` dictionary in `build_data.py`. Not backtested, and not investment advice.

## Action and Plan (is NOW a sensible time?)

The Signal says which stocks are strong. The **Action** column reads Strength, weekly stretch, the last 15 days' range, the hourly state and the Nifty **market mode** together and gives one label; **Plan** gives the level to wait for and a stop 2 x ATR below the price, in rupees.

| Action | Meaning |
|---|---|
| BUY NOW | Leader, not extended, breaking its 15-day high on 1.2x volume with ADX 20+ |
| BUY SMALL | Same breakout in a Range or Weak Nifty, or a breakout in an extended stock: smaller size |
| BUY DIP | Leader pulled back to the 20 DMA, above the 50 DMA, hourly not down |
| WAIT: PULLBACK | Extended leader: do not chase, wait for the 20 DMA |
| WAIT: BREAK | Coiling in a tight range near the high: buy a volume break |
| WAIT: TREND | Leader (Strength 60+) whose daily trend is not Bullish |
| HOLD | Trend intact, no fresh entry |
| SKIP / AVOID | Strength under 60 / Strength under 20 or Bearish |

**Extended** = two or more of: 15%+ above the weekly 21 EMA, weekly RSI 75+, 8%+ above the 20 DMA, 40%+ above the 200 DMA, Exh 2+. **Market mode** (from the Nifty index): Weak = Bearish or below the 50 DMA; Range = ADX under 22; otherwise Trending. All numbers are in the `ACT` dictionary in `build_data.py`.

These rules are judgement calls and are **not backtested**. Every build appends one row per stock to `action_log.csv` (committed with the other CSVs). After three or four weeks run `python review_actions.py`: it prints the average 5/10/20-day return, win rate, worst drop and 2xATR stop-hit rate per Action and per market mode, and writes `action_review.csv`. With under about 30 outcomes per label treat it as notes, not proof.

The Action's "extended" test and Regime 2 "Extended" use different rules, so a stock can show both Regime 2 and BUY NOW. Read Regime 2 as "manage a holding with care" and Action as "should new money go in now".

## Files

| File | What it does |
|---|---|
| `build_data.py` | Fetches data, computes all indicators and signals, writes `data.json`, `data.js`, `history.json`, and `guide.html` (from this README) |
| `index.html` | The dashboard. Reads `data.js` (works when opened straight from disk) |
| `vercel.json` | Vercel setting: always serve the latest data files (no stale cache) |
| `.gitignore` | Keeps Python cache files out of the repo |
| `requirements.txt` | Python packages for the daily job (version ranges; pin exact versions once you have a good run) |
| `fundamentals.json` | Generated. Cached PE, PB, EPS and book value per stock, refreshed about once a day (not on every hourly run) |
| `fetch_history.py` | Run on your PC: downloads long daily and hourly history into `history/` for the backtest |
| `backtest.py` | Run on your PC: tests the legacy Signal and the Strength rank on that history; writes `backtest.html` and the tables in `backtest_out/` (factor tables, sweep, report.md) |
| `signal_history_YYYY.csv` | Generated. Permanent log of every signal change with time and price, one small file per year (the forward test) |
| `signals.json` | Generated. The last signal for each stock plus a 14-day log of signal changes, used for the "Signal changes" panels |
| `signal_snapshots.csv` | Written by the builder: every stock's Strength and Signal once per daily candle. It feeds the live scorecard |
| `fundamentals_history.csv` | Written by the builder: a daily snapshot of price, EPS, PE, forward PE, PB, book value and sector, so valuation ideas can be tested later on your own data |
| `notes.html` | Your notes editor. Opened by "📝 My notes" on the dashboard. Type, and it saves to `notes.md` in the repo (needs a GitHub token, see below) |
| `notes.md` | Your notes (Markdown; emojis and Bengali work). The refresh job never touches it |
| `README.md` | This document |
| `guide.html` | Generated from `README.md`. Opened by the "Guide & signal logic ↗" link on the dashboard |
| `.github/workflows/refresh.yml` | Runs `build_data.py` every weekday at 4:35 PM IST and commits the new data |
| `data.json`, `data.js` | Generated output (same content; `data.js` lets the page open without a server) |
| `history.json` | Generated. Daily PCR and FII/DII values, because NSE only publishes the latest day |

## Run it

**Locally**

```
pip install -r requirements.txt
python build_data.py
```

Then open `index.html`. The `markdown` package is only used to turn this README into `guide.html`; without it the guide still works but shows the README as plain text. Keep `README.md` in the same folder as `build_data.py`.

**On GitHub (automatic daily refresh)**

1. Put all the files in a repo, with the workflow at `.github/workflows/refresh.yml`.
2. In the repo go to Settings, then Actions, then General, and set Workflow permissions to "Read and write".
3. Run the workflow once by hand from the Actions tab (it has a manual trigger), then check that `data.js` and `guide.html` were committed.
4. Put it on the web (see "Publish as a website" below). Vercel and GitHub Pages both republish when the data files change.

**Publish as a website (Vercel)**

1. The repo root should contain `index.html`, `guide.html`, `data.js`, `data.json`, `history.json`, `vercel.json`, `build_data.py`, `README.md` and `.github/workflows/refresh.yml`.
2. On vercel.com choose Add New, then Project, import the GitHub repo, and keep the defaults: Framework Preset "Other", no build command, no output directory. Deploy.
3. From then on the daily GitHub Action commits fresh data and Vercel redeploys within a minute.
4. The site is public to anyone with the link. It holds only public market data and your indicator settings, but do not add personal holdings to this repo.

**Refresh schedule.** The workflow runs on weekdays at 10:20, 11:20, 12:20, 13:20, 14:20 and 15:20 IST (for the 1-Hour timing tab), at 15:35 IST (last hourly bar) and at 16:35 IST (final daily candle). Each run rebuilds everything from completed candles only and commits only if something changed, so expect roughly 7 to 8 commits and Vercel deploys a day. GitHub's scheduler can start a run several minutes late. The open web page reloads itself every 30 minutes; the "generated" time in the header shows how fresh the data is.

NSE's endpoints are unofficial and sometimes block cloud servers such as GitHub Actions. If the PCR or FII/DII cards show "unavailable", run `build_data.py` on your own PC on a daily schedule (Windows Task Scheduler or cron) and push the output files.

## Data sources

| Data | Source | Notes |
|---|---|---|
| Stock and index daily OHLCV | Yahoo Finance via `yfinance` (tickers like `RELIANCE.NS`, index `^NSEI`) | Free. Prices are adjusted. Swap `fetch_prices()` to use Dhan later |
| Index volume | `NIFTYBEES.NS` (Nifty 50 ETF), `JUNIORBEES.NS` (Next 50 ETF) | Yahoo's index volume is unreliable, so the ETF's volume stands in |
| Next 50 index | Yahoo `^NSMIDCP` | If Yahoo doesn't return it, the Next 50 index card is skipped and RS rank uses the Nifty 50 as benchmark |
| Constituent lists | NSE's published CSVs (`niftyindices.com/IndexConstituent/...`) | Fetched on every run so reconstitutions are picked up. Falls back to the built-in lists if the download fails |
| Hourly OHLCV (1-Hour tab) | Yahoo Finance via `yfinance`, `interval="1h"`, last 6 months | Free. Yahoo allows hourly history for the last 730 days. Swap `fetch_hourly()` to use Dhan's intraday API (60-minute candles, up to 5 years back) later. Dhan's Data API subscription is ₹499 + taxes a month; confirm with Dhan whether historical candles need it |
| India VIX | Yahoo (`^INDIAVIX`) | |
| Option chain (PCR, OI, max pain) | NSE website API, `option-chain-indices?symbol=NIFTY` | Unofficial, may block cloud IPs |
| FII / DII flows | NSE website API, `fiidiiTradeReact` | Latest day only; history builds in `history.json` |

**Stock lists.** Each run first tries NSE's own constituent CSV for each index. If that fails, it uses the built-in `NIFTY50` and `NEXT50` lists at the top of `build_data.py` (the Next 50 list is as of 30 Mar 2026). The run prints which source was used, and the dashboard shows it under the title. NSE reconstitutes both indices twice a year, so if you see "built-in list", check it against NSE's current list. The Yahoo ticker is the NSE symbol plus `.NS`. Symbols Yahoo doesn't recognise are listed as "no data" on the page.

**Completed candles only.** Yahoo returns today's half-finished candle while the market is open. The script drops today's daily candle until 15:45 IST, and drops any hourly bar that hasn't finished (the last bar of the session ends at 15:30). So the "as of" date and every indicator always refer to completed data. If the latest daily candle is older than the last session that should be final, the page shows a warning (Yahoo sometimes lags by a day; on a market holiday the warning can be ignored).

## Tabs

**Sorting like Excel.** Click a header to sort by it; click again to flip. **Shift+click** other headers to add second, third (and more) sort levels. Each sorted header shows an arrow, plus a small numbered badge for its level when there are several. The line above the table lists the order ("1 · Signal ↑, 2 · Exh ↓"), with a **Reset** button back to Strength high to low. On a phone, tick **Multi-sort** and just tap the headers in order. Blank values always sort last; ties fall back to Strength.

There are four menu items: Nifty 50, Nifty Next 50, 1-Hour timing and My stocks (below).

The page has a menu down the left side (Nifty 50, Nifty Next 50, 1-Hour timing). Inside each, a row of sub-tabs along the top:

- **Summary**: index card, breadth, trend labels, and (Nifty 50 only) the market context cards: India VIX, Nifty options and FII/DII, which are market-wide.
- **What changed recently** (daily tabs only): MA crosses, supertrend flips, breakouts and divergences.
- **Stocks**: the filters and the stock table.
- **Legends**: how to read the columns. The full signal rules are behind the "Guide & signal logic ↗" link.

The Nifty Next 50 tab has no market context cards. Breadth, labels, RS rank and "what changed" are all calculated within that tab's own 50 stocks, and RS rank is measured against that tab's own index. The **1-Hour timing** tab covers both indices and all 100 stocks together, with filters for index, signal and setup. A link such as `index.html#nifty50/stocks` opens a specific tab and sub-tab.

## My stocks (watchlist and holdings)

The **★ My stocks** item in the left menu tracks your own list. It is stored only in your browser (localStorage). It is never sent anywhere and never written to the GitHub repo, even though the website itself is public.

- **Add / backup**: add a stock with a symbol, an optional quantity and average buy price, and a note. No quantity means it is a watchlist entry; a quantity makes it a holding. "Paste many" takes lines like `INFY, 20, 1450.5`. Export JSON saves a copy; Import JSON loads it (use this to move between devices, because each browser has its own list).
- **Overview**: total value, P&L and today's change for holdings, a "Needs a look" list (any of your stocks with a BUY, WATCH or REDUCE signal, two or more exhaustion flags, or a price jump), and recent signal changes in your stocks.
- **Holdings**: per stock quantity, average, last price, invested, value, P&L in ₹ and %, today's %, the Signal and its reason, daily trend, exhaustion flags, hourly setup, the daily supertrend stop and the distance to it. P&L and totals use rows that have an average price.
- **Watchlist**: price when you added it, the change since then, plus the same signal columns and distance from the 52-week high.
- Your stocks get a **★** in the Nifty 50, Next 50 and 1-Hour tables, and each has a **★ Mine** filter button. Every table has a **CSV** button.
- **Last price** is the latest completed hourly bar when it is newer than the last daily close, otherwise the daily close. It is delayed by the data source and is not a live quote.
- A stock outside Nifty 50 and Next 50 can be saved, but it has no live data.
- Backup note: clearing browser data erases the list, so export a copy now and then.

## Signal changes

The builder remembers the signal of every stock in `signals.json`. Each run it compares the new signals with the stored ones and records each change with its time and reason. The **Signal changes** card (top of the 1-Hour Summary, and on "What changed recently" for each daily tab) shows what changed since the previous run, sorted with BUY first, with a log of the last 14 days underneath. The first run only sets the starting point. Signals can flip back and forth between hourly runs; the log shows each flip with its time.

**Optional phone alerts (Telegram).** Create a bot with Telegram's BotFather, then in the GitHub repo go to Settings, Secrets and variables, Actions, and add secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. You get a message listing any stock that newly turned BUY, or that left BUY (and, under the legacy model, WATCH or REDUCE). To limit it to your own stocks, add a repository variable `ALERT_SYMBOLS` with a comma separated list (the Add / backup tab shows the exact text to paste). Without the secrets nothing is sent.

## Safety checks in the builder

- **A bad build never replaces good data.** If a universe keeps fewer than 90% of its stocks, or loses more than 10% compared with the last good build, or the Nifty index is missing, `build_data.py` stops with an error and leaves `data.json`, `data.js` and `signals.json` untouched. In GitHub Actions the run shows as failed and GitHub emails you; the site keeps showing the last good data.
- **Hourly failure is softer.** If hourly data fails or covers under 90% of the stocks, the daily data still updates and the 1-Hour tab keeps its last good run, with a warning at the top.
- **Price jumps.** A stock that moves 20% or more in a session gets a red **jump** flag and a warning, because an unadjusted split or bonus on Yahoo can distort RSI, ADX and the trend score.
- **Age badge.** Under the title the page shows how long ago the data was generated (in IST), and turns red when it looks stale (over 26 hours on Tuesday to Friday, or over 70 hours).
- **Dependencies.** `requirements.txt` holds version ranges. Not exact pins, because I could not test every version; pin them after a good run.

## 15-minute layer (inside the 1-Hour tab)

When 15-minute data is available the tab is called **1H + 15-Min timing** and gains:

- **D·1H·15m** column: the daily trend, the 1-hour trend and the 15-minute trend side by side (▲ up, ▼ down, • mixed). Sorting by it ranks +3 (all up) to -3 (all down).
- **15m trend, 15m supertrend, 15m vs 20 EMA %, 15m RSI, 15m setup**: the same rules as the hourly columns, on completed 15-minute bars. A supertrend flip within 8 bars (about two hours) counts as fresh.
- An **alignment filter** (all up, "daily and 1H up with 15m down" = a short dip, all down) and a **Timeframe alignment** card on the Summary sub-tab.

Facts and limits:

- Yahoo keeps only about 60 days of 15-minute bars (the builder fetches 30 days). That is enough to calculate the indicators but not to backtest them, and the hourly layer showed no reliable edge in the backtest. Treat the 15-minute layer as a reading aid, not a signal. It never changes BUY/HOLD/WAIT/AVOID.
- A 15-minute fetch that fails or returns too few stocks never blocks the build. The columns simply disappear for that run and a data note says why.
- Runs: a 15-minute bar is complete once its 15 minutes have ended (the last one ends at 15:30). Allow a few minutes for Yahoo to publish it. A refresh at :20 after the hour is a good default for the hourly bar too.

## 1-Hour timing tab

The daily tabs say whether a stock is in an uptrend or downtrend. This tab looks for a better entry or exit time inside that trend. The Signal and setup rules are in "Signal reference" above.

- **Signal** (first column) and **Why**: the one-line call and the reason in plain words. Rows are sorted BUY first by default; click any header to re-sort.
- **Index cards**: an hourly card for each index, with its own setup and signal.
- **Signals right now** panel: the stocks under BUY, WATCH and REDUCE (filtered by the index buttons), with counts for HOLD, WAIT and AVOID. A **↺** after a name marks a counter-trend bottoming setup.
- **Hourly setups** panel: stocks per setup, before the daily exhaustion check is applied.
- **Daily RSI, Daily ADX, Daily Fisher, Exh**: the daily context behind the signal, so you can see why a stock is WAIT.

## Settings (top of `build_data.py`)

| Setting | Default |
|---|---|
| Moving averages | 20, 50, 200 (simple) |
| Supertrend | length 10, multiplier 3 |
| ADX | length 14, "trending" at 25 or more |
| RSI, MFI | length 14 |
| Volume average | 20 days |
| Score weights | Trend 50%, Momentum 30%, Volume 20% |
| Label thresholds | Bullish at +0.35 or above, Bearish at −0.35 or below |
| Exhaustion checks (`P` dict) | RSI hot 75 and cold 25, move 6 points, look-back 10 sessions; Fisher length 9, extreme ±2.0; ADX mature 40 |
| Hourly (`H` dict) | EMA 20 / 50, supertrend 10 / 3, ADX, RSI, MFI 14; fresh flip = 6 bars; Pullback RSI below 50; Extended RSI 72 or above; minimum 120 bars |
| Hourly history (`HOURLY_PERIOD`) | 6 months |
| Signal rules | `decide_signal()` in `build_data.py` |
| Hourly setup rules | `classify_setup()` in `build_data.py` |
| Daily candle final after | 15:45 IST (`DAILY_FINAL`) |

## How the score works

Each of T, M and V runs from −1 (fully bearish) to +1 (fully bullish).

**Score = 0.5 × T + 0.3 × M + 0.2 × V.** At +0.35 or above the label is **Bullish**, at −0.35 or below it is **Bearish**, otherwise **Neutral**.

**T, Trend.** The average of six checks, each +1 or −1:
1. Price above the 50 DMA
2. Price above the 200 DMA
3. 20 DMA above the 50 DMA
4. 50 DMA above the 200 DMA
5. Supertrend up
6. ADX at 25 or more with +DI above −DI (counted as 0 if ADX is below 25)

**M, Momentum.** RSI and MFI, each +1 above 55, −1 below 45, 0 in between. The two are averaged.

**V, Volume.** Averaged from:
- OBV above its 20-day average (+1) or below (−1)
- If today's volume is at least 1.2× its 20-day average, +1 on an up day or −1 on a down day

The three trend indicators (DMAs, supertrend, ADX) largely overlap, so grouping them into one T score avoids counting the same signal several times.

## Table columns

| Column | Meaning |
|---|---|
| Trend | The label (Bullish, Neutral or Bearish) |
| Signal | The combined call (see "Signal reference"); hover for the reason. Needs the hourly data, so it shows a dash if hourly data failed |
| Score, T, M, V | See "How the score works" |
| Fisher | Fisher transform (9) value; ▲ above its trigger (turning up), ▼ below (turning down) |
| Exh | Number of daily exhaustion flags (0 to 3) for the stock's own side. Red = a tiring up-move (Bullish or Neutral stock), green = a tiring down-move (Bearish stock). Hover for which flags |
| 20/50 | ▲ if the 20 DMA is above the 50 DMA, ▼ if below; number = sessions since the last cross |
| 50/200 | Same for the 50 and 200 DMAs (▲ = golden cross side, ▼ = death cross side) |
| Supertrend | Direction and sessions since the last flip |
| ADX | Trend strength. 25 or more is trending |
| RSI | Wilder's RSI |
| MFI | Money Flow Index, a volume-weighted RSI |
| Vol ×avg | Today's volume divided by its 20-day average |
| vs 200DMA % | Price distance above or below the 200 DMA |
| From 52wH % | Distance below the 52-week high |
| From 52wL % | Distance above the 52-week low |
| PE, Fwd PE | Trailing and forward price/earnings from Yahoo (forward uses analyst estimates). Blank when Yahoo has no figure, for example negative earnings |
| PB | Price/book from Yahoo |
| Graham ₹ | Graham number = √(22.5 × EPS × book value per share). EPS is Yahoo's trailing EPS; book value per share is Yahoo's `bookValue` (if it is missing, last price ÷ PB, which is the same thing written the way the Excel formula does it). Blank when EPS or book value is not positive |
| Graham gap % | (Graham ₹ ÷ last close − 1) × 100. +20 means the price is 20% below the Graham value; negative means above it |
| RS rank | 3-month (63-session) return minus the tab's own index return, ranked 0 to 100 within that tab's 50 stocks. 80 or more = leader, 20 or less = laggard |
| ATR % | Wilder ATR(14) as a percentage of price (typical daily range) |
| To ST % | (Price − supertrend line) ÷ price. Rough room to the trailing stop; negative means the stop is above price (downtrend) |
| 60d | Sparkline of the last 60 closes |

## Flags (early-warning context, not signals)

| Flag | Meaning |
|---|---|
| RSI div / MFI div | Divergence. Bullish: price made a lower low over the last 10 sessions than the prior 30, but the oscillator made a higher low. Bearish is the mirror at highs. A simple version, so expect false positives. Not used by the Signal |
| squeeze | Bollinger Band width (20-day) is in its lowest 10% of the last 120 sessions. Volatility compression often comes before a big move, but it does not show direction |
| ↑×200 / ↓×200 | Price crossed the 200 DMA within the last 5 sessions |
| ST<5d | Supertrend flipped within the last 5 sessions |
| BO20 / BD20 | Close is above the highest close, or below the lowest close, of the previous 20 sessions |
| new · Nd | Recent listing (or demerger) with only N daily candles. With fewer than 210 sessions the two 200 DMA checks are left out of T, and the 200 DMA columns show a dash. With fewer than 80 sessions (`MIN_BARS`) the stock is skipped and listed as "no data" with the reason. It switches to the full score by itself once it has enough history |

## "What changed recently" panel

Lists stocks with fresh events: 20/50 crosses (within 5 sessions), golden and death crosses (within 10), supertrend flips (within 5), 20-day breakouts and breakdowns, and divergences.

## Index card and breadth

- The index card applies the same scoring to the Nifty 50 index, using Nifty BeES volume.
- Breadth is the share of the 50 stocks above their 50 and 200 DMA, with supertrend up, with ADX at 25 or more, with 20 DMA above 50 DMA, and with 50 DMA above 200 DMA, plus counts of Bullish, Neutral and Bearish.

## Market context cards

**India VIX.** Level, 1-day change, 20-day average, and percentile within the last 252 sessions. Regime bands are rules of thumb: below 13 Low, 13 to 18 Normal, 18 to 24 Elevated, 24 or more High.

**Nifty options** (nearest expiry unless stated):
- **PCR** = total put open interest ÷ total call open interest. 1.2 or more is tagged Put-heavy, 0.8 or less Call-heavy, otherwise Balanced. Shown for the nearest expiry and for all expiries fetched (the nearest three when NSE's newer endpoint is used, every listed expiry on the older one). Very high or very low readings are often read as contrarian, so treat it as context.
- **Support** = the strike with the largest put OI at or below spot. **Resistance** = the strike with the largest call OI at or above spot.
- **Max pain** = the strike at which the total payout to option buyers would be lowest at expiry.
- **ATM implied vol** = average call and put IV at the strike nearest spot.
- **OI change** = today's change in put OI and call OI, in lakh, in NSE's own units.

**FII / DII flows.** Net buy or sell in ₹ crore (cash market, as published by NSE) for the latest day. The 5- and 20-session sums come from `history.json` and fill in as the script runs daily.

## Known limitations

- Not real-time. Daily tabs use completed sessions; the 1-Hour tab uses completed hourly bars, so it is as fresh as your last run of the script.
- Yahoo's hourly candles for NSE stocks: check on your first run that the bar times look right (they should start at 9:15 IST) and that the last bar matches your chart.
- Yahoo data can have gaps or corporate-action quirks. Cross-check anything that looks odd.
- NSE option and flow endpoints are unofficial and can change or block requests.
- Moving averages, supertrend and ADX are lagging indicators. Divergence, squeeze and breadth warn earlier but are not predictions.
- The score, exhaustion thresholds and signal rules are reasonable defaults, not tuned or tested on history.

## Planned next steps

- Backtest the Signal (for example, forward returns and drawdowns after BUY vs WAIT, and after the ↺ setups) on Nifty and its stocks, then tune the exhaustion thresholds from real results rather than rules of thumb
- Dhan's API as a second data source if Yahoo lags or fails (not built yet; needs a Dhan data subscription and testing against your account)
- Switch data to Dhan's API (daily and hourly candles, option chain) for reliability

## Fundamentals (PE, PB, Graham): what to keep in mind

- They come from Yahoo's company info, fetched once a day and cached in `fundamentals.json`. If Yahoo fails for some stocks, the previous values are kept; if it fails for more than half, nothing is replaced and a warning shows. Fundamentals never block a build.
- Yahoo's EPS and book value for Indian companies are sometimes stale, consolidated vs standalone, or missing. Check a few against your own source before relying on them.
- The Graham number was designed for ordinary companies with tangible assets. For banks, NBFCs, insurers and asset-light businesses the book value is a poor yardstick, so read the gap loosely there. It is a valuation cross-check, not part of the Signal.

## Backtesting the Signal

Steps (on your own PC, in the project folder; Dhan's paid data is not needed):

1. `pip install -r requirements.txt` (once).
2. `python fetch_history.py` downloads about 15 years of adjusted daily prices for the 100 stocks and the indices, and about 2 years of hourly bars (Yahoo's limit). It saves them under `history/` (about 30 MB, never committed: it is in `.gitignore`). It takes a few minutes. Use `--daily-only` to skip hourly, `--years 10` for a shorter daily history.
3. `python backtest.py` first runs a self-test that proves the fast bar-by-bar version gives the same labels, scores, exhaustion counts, hourly setups and Signals as the dashboard code on random dates (it stops if not), then writes `backtest.html` and the CSVs in `backtest_out/`. It takes a minute or two.
4. Open `backtest.html`. To share the result for discussion, send `backtest_out/report.md`.
5. **Hourly history keeps growing only if you keep downloading it.** Yahoo serves just the last ~730 days of hourly bars, so run `python fetch_history.py --hourly-only` every few months; it merges new bars into what you already have.

What it does: an event study. For each state (Bullish, Bullish and tired, Bearish and tired, and so on, and the full Signal on the hourly window) it takes the first day a stock enters the state and looks at the next 5, 10, 20 and 60 trading days from the next day's open, relative to the average of all stocks over the same days, after a 0.15% round-trip cost. It splits the history into in-sample and out-of-sample (`--split`, default 2020-01-01), checks that nearby threshold values give similar answers, and prints the claims it tests with a plain verdict. The report ends with caveats (survivorship bias, overlap, many tests on one history), which matter as much as the numbers.

What it does not do: it is not a trading simulator (no stops, sizing or exit rules). A good result is a reason to design exits, not proof of a profitable system.

On random price paths the report should find no edge: I checked that on simulated data, which is a useful sanity test of the method itself.

## The permanent signal history (forward test)

Every signal change is appended to `signal_history_<year>.csv` with the time, the stock, the old and new signal, the daily trend, the price at that moment and the reason. It is committed by the workflow. One year is roughly 1 MB or less, so size is not a worry, but you control it:

- To keep everything (default): do nothing.
- To delete old years automatically, set `HISTORY_KEEP_YEARS = 5` (for example) near the top of the signal-history section in `build_data.py`. Files older than that are removed on the next run.
- To delete by hand: delete the old `signal_history_20XX.csv` files from the repo. Nothing else depends on them.
- The build prints a note if the files total more than `HISTORY_WARN_MB` (20 MB).

Because the page's "Signal changes" log keeps only 14 days, this CSV is the long-term record. After some months you can measure what each signal change was followed by, using the logged price, with no look-ahead.

## Notes page

`notes.html` is a simple editor that saves into `notes.md` through the GitHub API. It shows your last local copy instantly, then fetches the repo copy, and it never overwrites what you are typing. It saves 15 seconds after you stop typing, when you switch tabs, on **Save** or Ctrl+S.

First time: click ⚙ and paste a **fine-grained GitHub token** limited to this repo with *Contents: Read and write*. The token lives only in that browser's localStorage and goes only to api.github.com; do not use a broad token. Without a token the page is read-only. If the file was edited elsewhere you get a "Keep mine / Load theirs" choice instead of a silent overwrite.

`vercel.json` has an `ignoreCommand`, so a commit that changes only `notes.md` or `my-data.json` does not trigger a new Vercel deploy (the page reads and writes through the API, so it does not need one).

## Live scorecard, sector, events and position size

- **Live scorecard** (Summary tabs). Each daily candle the builder saves every stock's Strength and Signal to `signal_snapshots.csv`. The scorecard then shows, for BUY / HOLD / WAIT / AVOID, the average return 5, 20 and 60 trading days later versus the average of all 100 stocks (entry at the next day's open), with the hit rate and the count. It is your own forward record, free of backtest bias. It starts empty and fills in over weeks; do not read much into it before a few months. The file also stores whether the Nifty was above or below its 200 DMA that day, for a later look at market regimes.
- **Sector** column and **BUY stocks by sector** card: Yahoo's sector for each stock. The card warns when one sector is 40% or more of the BUY list. **Holdings by sector** in My stocks → Overview shows the real concentration of what you hold.
- **Events** column (⚑): results or ex-dividend dates within the next 21 / 14 days, from Yahoo. Indian company dates can be estimates, so check the exchange. My stocks → Overview lists a held or watched stock under "Needs a look" when results are within a week.
- **Regime and SL rule columns** (both stock tables, with filter buttons 1 / 2 / 3 on the daily tabs). Each stock is placed in the first regime it fits, checked in this order:

  | Order | Regime | Use it for | Rule | Stop rule |
  |---|---|---|---|---|
  | 1st | **2 Extended** | Managing holdings (finding the exit) | Signal BUY or HOLD, and any of: bear RSI/MFI divergence, Exh 2 or more, more than 40% above the 200 DMA, RSI 70 or more | 10-day low or 2 x ATR; smaller position, consider partial profits |
  | 2nd | **1 Breakout** | New money | Signal BUY, a 20-day breakout (BO20) or within 3% of the 52-week high, Exh 0-1, ADX 25 or more, volume at least average, RS rank 80 or more | 2 x ATR below entry; switch to the Chandelier trail once up 1-2 ATR |
  | 3rd | **3 Base / pullback** | Watchlist | Trend not Bearish and Signal not AVOID, and either ADX under 25, Trend Neutral, or a 3-20% dip below the 52-week high with RSI 40-60 and price above the 50 DMA | 20-day low or 50 DMA, whichever is closer; wait for a breakout before buying |
  | – | none | No new entry | Signal AVOID, Trend Bearish, or none of the above | – |

  Picking a stock in Position size pre-selects the stop that matches its regime. The rules are rules of thumb and have not been backtested; judge them by how stocks move between groups over a few weeks. Thresholds are in `regime_of()` in build_data.py (the 200 DMA stretch is `REGIME_VS200_MAX`). In Regime 2 the badge shows **⚠n**, the number of warning signs (bear RSI divergence, bear MFI divergence, Exh 2+, over 40% above the 200 DMA, RSI 70+): 1 is mild, 2 moderate, 3 or more strong. Sorting by Regime lists the highest count first. The **Regime why** column and the badge hover show what put each stock there.
- **Quality list** (My stocks → Quality list). For finding long-term value among laggards. Run your fundamental queries on Screener or Dhan and paste the NSE symbols from each result into its own box: **query 1** (Funda picks), **query 2** (Funda picks-Large) and optionally **query 3** (financials). **Tier A** = on both query 1 and query 2. **Tier B** = on any one list (including the financials list). The daily tabs get a **Quality** column (A or B, sortable) and **Quality A** and **Quality A+B** filter buttons. A "Laggard quality" table shows the screened stocks weakest price first (WAIT / AVOID by default) with tier, distance from the 52-week high, RSI and weekly RSI, PE, forward PE, PB and Graham gap. The lists are stored only in your browser (Export / Import JSON to back up or move them). Only Nifty 50 and Next 50 stocks are matched; the rest are listed as having no data. A list older than 45 days is flagged. A weak price on a company that passed your screens is a candidate, not a signal: check why it is lagging. The dashboard cannot see profit trend, debt or cash flow; that is the job of your screens.
- **Save to GitHub / load from GitHub** (My stocks → Add / backup). Keeps My stocks and the three Quality lists in `my-data.json` in this app's repo, so a second laptop only needs Load. Buttons only; nothing syncs by itself. It uses the same fine-grained token, repo and branch as the notes page (same browser storage; enter the token once). Save asks before overwriting if the file on GitHub changed since this browser last saved or loaded it; Load asks before replacing what is on screen. Make the repo **private**, because the file lists your symbols and notes. `vercel.json` excludes `my-data.json` from redeploys, and the data refresh does not run on it. Keep each app's data in its own repo, with a token scoped to that repo.
- **Δ Str (Strength change)** (daily and hourly tables): the change in the Strength rank over the last 20 sessions (hover for 10). The builder recomputes the same four inputs as they stood 10 and 20 sessions ago and ranks all 100 stocks again, so it works from day one with no saved history. A stock climbing out of AVOID or WAIT shows a large positive number before it reaches BUY. It can also flag fading strength in a holding.
- **Early turn** (daily tables, filter button "Early turn"): for catching a turnaround early. The technical test is: Signal not yet BUY, the 20/50 cross turned up within 15 sessions, price above the 50 DMA, and weekly RSI at 50 or more. A plain "turn" means only the technical test; **Turn ✓** also needs the stock to be on your Quality list (tier A or B), and the filter button shows those. It is a prompt to look closer, not a buy signal: confirm with a breakout above the base on above-average volume, ADX rising, and a rising Δ Str, and enter in tranches with the stop under the base low (20-day low or 50 DMA). Exhaustion flags are a caution, not a sell signal: trim and tighten the trailing stop rather than selling out and trying to re-enter.
- **Weekly RSI** (`RSI wk`): RSI(14) on Friday closes, from the same daily history. Below about 70 there is still room on the weekly chart.
- **Position size** (My stocks tab): enter the most you accept losing on a trade and pick a stock. A table lists nine ways to place the stop side by side, each with its stop price, distance, loss if hit, quantity and position value: daily supertrend line, 10-day low, 20-day low, 20 DMA, 50 DMA, Chandelier (22-day high minus 3 x ATR), 2 x daily ATR below entry, a fixed percentage, or your own price. Choose one to highlight it. A tighter stop buys more shares but is hit more often. It warns when the stop is tighter than one day's typical range, when results are close, when the Signal is not BUY, or when there are exhaustion flags. It is arithmetic, not advice, and gaps can fill worse than the stop.
- **Index list changes.** When a stock joins or leaves the Nifty 50 or Next 50, a data note says who, and stays for 14 days. A newly listed stock has little history, so Strength and some indicators appear only after about a year.
- **fundamentals_history.csv** grows by about 100 rows a day (roughly 1.5 MB a year). Delete old rows by hand if you ever want it smaller.

## Ideas list and status (to remind me later)

Rebuilt from our conversation, so it may miss something: tell me if an idea you remember is not here.

**Done**

| Idea | Notes |
|---|---|
| Website with left menu and top sub-tabs, hourly auto-refresh in market hours | GitHub Action plus Vercel; Windows Task Scheduler is your main trigger |
| "What changed since last run" signal log | 14-day log in `signals.json`, permanent yearly CSV `signal_history_<year>.csv` with optional pruning |
| Early turn tag and Δ Str (Strength change) | Technical turn test plus your Quality list; Strength change over 20 sessions recomputed from price history. Untested rules of thumb |
| Save / load My stocks and Quality lists in the repo | `my-data.json`, same token as the notes page; buttons only, repo should be private |
| Weekly RSI, Quality list and Laggard quality view | Paste symbols from up to three Screener / Dhan queries; tier A = on both main queries, B = on one. Stored in your browser |
| Regime and SL rule columns | Three regimes (Breakout = new money, Extended = manage holdings, Base / pullback = watchlist) with a matching stop rule; Position size pre-selects the stop. Rules are untested rules of thumb |
| Safe publish | A bad build never overwrites good data; hourly and 15-minute failures fall back or drop quietly |
| Watchlist and holdings highlight (your priority) | My stocks tab, stored only in your browser |
| From 52W low, PE, forward PE, PB, Graham value and gap | Graham = sqrt(22.5 x EPS x book value per share) |
| Frozen header and first column, wider view, hide-menu button | |
| Data-age badge, auto-reload every 30 minutes, data notes | |
| Optional Telegram alerts | Off until you add the secrets (see above) |
| Split/bonus jump flag | A 20% one-day move is flagged |
| fetch_history.py and backtest.py | Run on your PC; self-test against the dashboard code |
| Strength Signal (BUY / HOLD / WAIT / AVOID) | Built from what the backtest supported; the old exhaustion Signal is kept as `SIGNAL_MODEL = "legacy"` |
| Excel-style multi-column sort | Shift+click, numbered badges |
| Notes page saving to `notes.md` | Needs your GitHub token once in the browser |
| Moneycontrol chart links, favicon | |
| 15-minute layer and D·1H·15m alignment | Reading aid only |
| Live scorecard, sector tags and concentration, event dates, position size from a stop | Scorecard fills in over months |
| Daily fundamentals history | `fundamentals_history.csv`, for a later valuation test |
| Index list change notes | Who joined or left Nifty 50 / Next 50, kept for 14 days |
| Index strip at the top | Nifty 50, Next 50, Bank Nifty, India VIX; ● = latest hourly bar during the session. Gift Nifty shows the last level and % change, read from Zerodha's public page feed (`GIFT_API` in build_data.py; unofficial, so if it fails only the link shows). The ↗ opens a live page (`GIFT_URL` in index.html) |

**Offered but not done (say the word)**

| Idea | Notes |
|---|---|
| Push retry in `refresh.yml` | Retry the git push up to 3 times. Wait for a second failure first |
| MFI that ignores Yahoo's zero-volume 9:15 bars | Hourly MFI is a little less reliable than the price-based columns |
| Quieter one-line note when NSE blocks options / FII-DII | Not needed while they load |
| Tighter token for Task Scheduler | Replace the classic token with a fine-grained one limited to this repo (Actions: read and write) |
| Scorecard split by market regime | The regime (Nifty above or below its 200 DMA) is already saved in `signal_snapshots.csv`; needs months of data |
| Value ideas test (cheap + strong) | Needs a year or so of `fundamentals_history.csv` first |
| Shrinking repo history | Every refresh is a commit; if the repo gets big, move the data files to a separate branch or squash old history |

| Gift Nifty value in the strip | Done, via Zerodha's public page feed. It updates with each refresh, so it can lag the live page; the ↗ opens the live quote. Unofficial feed: if Zerodha changes it, the strip falls back to the link |

**Decided against**

| Idea | Why |
|---|---|
| Dhan's paid data API | You don't need faster timeframes |
| More short-term indicators, more backtests | The backtest found no value in short-term indicators |
| Regime backtest | You asked for no more backtests |
| Past index membership (point-in-time lists) | Changes about once a year; not worth the effort |
| An automatic sell / exit signal | The data did not support one: AVOID means weak, not "sell" |
| 15-minute backtest | Yahoo keeps only about 60 days of 15-minute bars |

**Known small differences**

- Moving averages can read about 0.3% to 0.5% lower than your TradingView chart, because Yahoo's history is adjusted for dividends and TradingView's default is not.
- Yahoo's hourly volume for the first bar of the day is often zero.
- Yahoo's 15-minute and hourly bars can be published a few minutes late: refresh at :20, not on the hour.

### Pre-trade check: visibility upgrades and how the rules are measured

- **Monthly mode** now uses a 1σ range from ATM implied volatility over 30 days (the nearest-expiry straddle only fits weekly trades).
- **Heavyweights** lists every stock with ▲ / ▼ / •. You can type your own list (for example your fixed eight) in the "Your heavyweights" box; blank uses the 8 largest by market cap.
- **Exit rule** (Gate 6): the card compares the last 1H and 4H close with their 21 EMA and warns if a new entry would start already across it.
- **Size card** shows maximum profit, maximum loss and the win rate needed to break even. A short strike near 0.17 delta wins roughly 80-85% on paper, so a break-even above about 80% leaves little margin.
- **Are the rules any good?** Each build appends one row for the Nifty index to `nifty_check_log.csv`. After a few weeks run `python3 review_check.py`: for each logged day it asks whether Nifty later reached the strike distance (2.0 x ATR over 5 days weekly, 3.5 x over 21 days monthly) and prints breach rates by outlook bucket (bull, sideways, bear) into `check_review.csv`. Small samples are noisy, so read it as evidence building up, not proof. Only daily data is used, because intraday history is too short.
- **Stocks and other indexes:** the check works for any Nifty 50 / Next 50 stock (type the symbol; enter its lot size; no option chain data for stocks, so no straddle or OI wall; gates 2-4 still read Nifty). Bank Nifty, FinNifty, Midcap Nifty and Sensex are not covered yet.

### Today's trade card (top of the Pre-trade check)

- **Score:** "x of 6 gates clear". A gate clears when none of its lines fails or warns; gate 6 also needs your five boxes ticked.
- **Spread:** for the Nifty index only. The short strike is the furthest out of the 2.0 / 3.5 x ATR strike and the edge of the expected range, moved onto the OI wall when the wall is within 200 points. The long leg is the spread width further out (default 300). Lots and quantity come from the Size inputs.
- **Delta:** an estimate (Black-Scholes, one flat ATM IV for all strikes, so skew is ignored). A warning shows above 0.20. Confirm on the real chain.
- **Invalidation:** exit if a 4H or 1H candle closes across its 21 EMA (the two levels are printed), or spot reaches the ATR stop.
- **Copy order block** copies a plain-text list (protection leg first, then the short leg). Dhan has no paste-in basket format, so you read it off while building the basket. A trade that is not GO is marked NOT CLEARED in the copied text.
- **VRP:** gate 3 now also shows ATM IV minus 20-day realised volatility, next to the VIX-based figure.

### Pine v14.3 cross-check (what the check card now follows)

- **Low-VIX debit mode:** VIX 11.5 or below switches to Bull Call Debit / Bear Put Debit (buy ATM, sell one width out), no Iron Condor, sized on the net debit (new input). Above 11.5 it is the credit logic as before.
- **Guards in gate 1:** stretch from the 21 EMA above 1.5 x 1D ATR; the 1D 50 EMA and the last confirmed 1D swing high / low (pivot 10 / 10) within 0.6 x ATR on the side that blocks the trade. The builder writes `rd_ema50d`, `rd_swh`, `rd_swl`.
- **Not mirrored:** the trailing stop (it needs your entry date, which the dashboard does not know) and the Pine arrow, which fires on the chart's own timeframe oscillator. The dashboard uses the 4H or 1D NET instead.

