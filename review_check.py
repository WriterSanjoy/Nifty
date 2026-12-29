"""Tests the Pre-trade check's inputs against what Nifty did next.

Run after a few weeks of build_data.py runs:   python review_check.py
Reads nifty_check_log.csv (one row per day: close, daily ATR, outlook %, the six NET scores, India VIX), downloads Nifty
daily prices from Yahoo and asks, for every logged day, the question a credit-spread seller cares about:

  Did Nifty reach the short-strike distance (2.0 x ATR for a 5-day weekly trade, 3.5 x ATR for a 21-day monthly trade)
  within the holding period?  Put side: the low fell that far.  Call side: the high rose that far.

Results are grouped by the outlook on the logged day (bull +20% or more, sideways, bear -20% or less). If the outlook means anything,
bull days should breach the PUT side less often than bear days do, and bear days the CALL side less often.
Rows too recent for a horizon are left out of it. Under about 30 rows per group is a note, not proof.
Writes check_review.csv (per row).
"""
import pandas as pd

LOG = "nifty_check_log.csv"
OUT = "check_review.csv"
PLANS = (("weekly", 5, 2.0), ("monthly", 21, 3.5))


def bucket(b):
    return "bull (+20% or more)" if b >= 20 else "bear (-20% or less)" if b <= -20 else "sideways"


def score(log, px):
    px = px.copy()
    px.index = pd.DatetimeIndex(px.index).tz_localize(None) if px.index.tz is not None else pd.DatetimeIndex(px.index)
    rows = []
    for _, r in log.iterrows():
        after = px[px.index > pd.Timestamp(r["asof"])]
        rec = {"asof": r["asof"], "bias": r["bias"], "group": bucket(r["bias"])}
        for name, n, m in PLANS:
            if len(after) >= n:
                w = after.head(n)
                rec[f"{name}_put_breach"] = int(float(w["Low"].min()) <= r["close"] - m * r["atr"])
                rec[f"{name}_call_breach"] = int(float(w["High"].max()) >= r["close"] + m * r["atr"])
            else:
                rec[f"{name}_put_breach"] = rec[f"{name}_call_breach"] = None
        rows.append(rec)
    return pd.DataFrame(rows)


def summarise(df):
    cols = [c for c in df.columns if c.endswith("_breach")]
    t = df.groupby("group").agg(days=("asof", "count"), **{c: (c, lambda x: x.dropna().mean() * 100 if x.notna().any() else None) for c in cols})
    return t.round(0)


def main():
    try:
        log = pd.read_csv(LOG)
    except FileNotFoundError:
        print(f"{LOG} not found. build_data.py writes it once the Pre-trade check update is live.")
        return
    import yfinance as yf
    px = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    df = score(log, px.dropna(subset=["Close"]))
    df.to_csv(OUT, index=False)
    print(f"{len(df)} logged days, {df['asof'].min()} to {df['asof'].max()}\n")
    print("Share of days (%) on which Nifty reached the short-strike distance within the holding period:")
    print(summarise(df).to_string(), "\n")
    print("Reading it: on bull days the put_breach figure should be low; on bear days the call_breach figure should be low;")
    print("if bull days breach the put side as often as sideways days, the outlook adds nothing for the put side.")
    if len(df) < 60:
        print(f"Only {len(df)} days logged. Too few to judge: keep collecting.")


if __name__ == "__main__":
    main()
