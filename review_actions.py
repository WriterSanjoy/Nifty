"""Scores the daily Action log against what happened next.

Run after a few weeks of build_data.py runs:   python review_actions.py
Reads action_log.csv (written by build_data.py), downloads daily prices from Yahoo,
and for every logged row measures what happened after the signal day:
  - return after 5 / 10 / 20 trading days (from the close on the signal day)
  - worst drop before day 10 (max adverse excursion, MAE)
  - whether the 2xATR stop was hit within 10 days
Writes action_review.csv (per row) and prints a table per Action and per market mode.
Rows too recent for a horizon are left out of that horizon only.
Small samples (under 30 rows) say very little: treat them as notes, not proof.
"""
import sys
import pandas as pd

LOG = "action_log.csv"
OUT = "action_review.csv"
HORIZONS = (5, 10, 20)


def load_prices(symbols):
    import yfinance as yf
    out = {}
    for s in symbols:
        for t in (s, s + ".NS"):
            try:
                d = yf.download(t, period="2y", interval="1d", auto_adjust=True, progress=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = d.dropna(subset=["Close"])
                if len(d):
                    out[s] = d
                    break
            except Exception:
                continue
    return out


def score(log, prices):
    rows = []
    for _, r in log.iterrows():
        d = prices.get(r["symbol"])
        if d is None:
            continue
        idx = d.index.tz_localize(None) if d.index.tz is not None else d.index
        d = d.set_axis(idx)
        after = d[d.index > pd.Timestamp(r["asof"])]
        base = float(r["close"])
        rec = dict(r)
        for h in HORIZONS:
            rec[f"ret{h}"] = (float(after["Close"].iloc[h - 1]) / base - 1) * 100 if len(after) >= h else None
        w = after.head(10)
        if len(w) >= 10:
            rec["mae10"] = (float(w["Low"].min()) / base - 1) * 100
            stop = float(r["stop2atr"])
            rec["stopped10"] = int(float(w["Low"].min()) <= stop)
        else:
            rec["mae10"] = None
            rec["stopped10"] = None
        rows.append(rec)
    return pd.DataFrame(rows)


def summarise(df, by):
    g = df.groupby(by)
    t = g.agg(n=("symbol", "count"),
              ret5=("ret5", "mean"), ret10=("ret10", "mean"), ret20=("ret20", "mean"),
              win10=("ret10", lambda x: (x.dropna() > 0).mean() * 100 if x.notna().any() else None),
              mae10=("mae10", "mean"), stopped10=("stopped10", lambda x: x.dropna().mean() * 100 if x.notna().any() else None))
    return t.round(1)


def main():
    try:
        log = pd.read_csv(LOG)
    except FileNotFoundError:
        print(f"{LOG} not found. It is written by build_data.py once the Action column is live.")
        return
    prices = load_prices(sorted(log["symbol"].unique()))
    df = score(log, prices)
    if df.empty:
        print("Nothing to score yet (no prices, or no rows).")
        return
    df.to_csv(OUT, index=False)
    print(f"{len(df)} logged signals scored, {df['asof'].nunique()} days: {df['asof'].min()} to {df['asof'].max()}\n")
    print("By Action (ret = average % after N days, win10 = % positive at day 10, stopped10 = % that hit the 2xATR stop):")
    print(summarise(df, "action").to_string(), "\n")
    print("By Action and market mode:")
    print(summarise(df, ["action", "market_mode"]).to_string(), "\n")
    n = df["ret10"].notna().sum()
    if n < 30:
        print(f"Only {n} rows have a 10-day outcome. Too few to judge the rules: keep collecting.")
    print("What to look for: BUY NOW / BUY DIP should beat WAIT and SKIP on ret10 with a lower stopped10.")
    print("If WAIT: PULLBACK stocks did better than BUY NOW, the stretch thresholds are too strict. Change ACT in build_data.py.")


if __name__ == "__main__":
    main()
