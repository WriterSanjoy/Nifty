"""Download price history for backtesting. Run this on your own PC (it needs internet):

    python fetch_history.py                 # first time: ~15 years of daily + ~2 years of hourly
    python fetch_history.py --daily-only    # skip the hourly part
    python fetch_history.py --years 10      # shorter daily history

Everything is saved under the folder  history/  (gzip CSV, one file per ticker). That folder is for your PC only: it is
listed in .gitignore and must not be committed (the hourly files would bloat the repo).

Daily data: Yahoo "max" history, adjusted for splits and dividends, trimmed to --years.
Hourly data: Yahoo only serves the last ~730 days of 1-hour bars. Each run MERGES the new bars into the files you
already have, so running this again every few months keeps the hourly history growing past two years.
"""
import argparse
import json
import os
import re
import sys
import time
import datetime as dt

import pandas as pd

import build_data as bd

OUT = "history"
COLS = ["Open", "High", "Low", "Close", "Volume"]


def safe(t):
    return re.sub(r"[^A-Za-z0-9._-]", "_", t)


def path_for(kind, ticker):
    return os.path.join(OUT, kind, safe(ticker) + ".csv.gz")


def load_frame(path, hourly=False):
    """Read one saved file back. Daily index: plain dates. Hourly index: Asia/Kolkata timestamps."""
    df = pd.read_csv(path, index_col=0)
    idx = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
    df.index = idx if hourly else idx.tz_localize(None).normalize()
    return df[COLS].sort_index()


def save_frame(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, compression="gzip")


def download(tickers, interval, period, batch=20, tries=3):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        for attempt in range(tries):
            try:
                raw = yf.download(part, period=period, interval=interval, group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception as e:                       # rate limit or network blip
                print(f"    retry ({e})")
                time.sleep(3 * (attempt + 1))
                raw = None
        if raw is None:
            continue
        for t in part:
            try:
                d = raw[t][COLS].dropna(subset=["Close"])
            except KeyError:
                continue
            if len(d):
                out[t] = d
        print(f"  {interval}: {min(i + batch, len(tickers))}/{len(tickers)} requested, {len(out)} received")
        time.sleep(1.0)
    return out


def clean_daily(d, years):
    idx = pd.to_datetime(d.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    d = d.copy()
    d.index = idx.normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d.index >= d.index[-1] - pd.DateOffset(years=years)]


def clean_hourly(d):
    d = bd.drop_incomplete_hourly(d) if len(d) else d
    idx = pd.to_datetime(d.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    d = d.copy()
    d.index = idx.tz_convert("Asia/Kolkata")
    return d[~d.index.duplicated(keep="last")].sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=15, help="years of daily history to keep (default 15)")
    ap.add_argument("--daily-only", action="store_true")
    ap.add_argument("--hourly-only", action="store_true")
    a = ap.parse_args()

    uni, tickers = {}, {bd.INDEX_TICKER, bd.INDEX_VOLUME_PROXY, bd.VIX_TICKER}
    for key, u in bd.UNIVERSES.items():
        syms, src = bd.load_symbols(u)
        uni[key] = {"name": u["name"], "symbols": syms, "index": u["index"], "etf": u["etf"], "source": src}
        tickers |= {bd.yahoo(s) for s in syms} | {u["index"], u["etf"]}
        print(f"{u['name']}: {len(syms)} symbols ({src})")
    tickers = sorted(tickers)
    os.makedirs(OUT, exist_ok=True)
    manifest = {"fetched": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "universes": uni, "daily": {}, "hourly": {}}
    old = os.path.join(OUT, "manifest.json")
    if os.path.exists(old):                                   # keep notes from a previous run if only one half is run
        try:
            prev = json.load(open(old))
            manifest["daily"], manifest["hourly"] = prev.get("daily", {}), prev.get("hourly", {})
        except Exception:
            pass

    if not a.hourly_only:
        print(f"\nDaily history (max, trimmed to {a.years} years) for {len(tickers)} tickers ...")
        got = download(tickers, "1d", "max")
        for t, d in got.items():
            d = clean_daily(d, a.years)
            save_frame(d, path_for("daily", t))
            manifest["daily"][t] = {"rows": len(d), "first": str(d.index[0].date()), "last": str(d.index[-1].date())}
        missing = [t for t in tickers if t not in got]
        print(f"Daily saved for {len(got)} tickers; missing: {missing or 'none'}")

    if not a.daily_only:
        print(f"\nHourly history (last ~730 days, merged with what you already have) ...")
        stock_tickers = [t for t in tickers if not t.startswith("^")]      # index volume is not used on the hourly side
        got = download(stock_tickers + [bd.INDEX_TICKER], "1h", "729d")
        for t, d in got.items():
            d = clean_hourly(d)
            p = path_for("hourly", t)
            if os.path.exists(p):
                try:
                    d = pd.concat([load_frame(p, hourly=True), d])
                    d = d[~d.index.duplicated(keep="last")].sort_index()
                except Exception as e:
                    print(f"  could not merge {t}: {e}; overwriting")
            save_frame(d, p)
            manifest["hourly"][t] = {"rows": len(d), "first": str(d.index[0]), "last": str(d.index[-1])}
        print(f"Hourly saved for {len(got)} tickers; missing: {[t for t in stock_tickers if t not in got] or 'none'}")

    with open(old, "w") as f:
        json.dump(manifest, f, indent=1)
    size = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(OUT) for x in fs) / 1e6
    print(f"\nDone. {OUT}/ holds {size:.1f} MB. Next: python backtest.py")


if __name__ == "__main__":
    sys.exit(main())
