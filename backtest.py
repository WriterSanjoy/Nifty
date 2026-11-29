"""Backtest the dashboard's Signal on saved history. Run on your PC after fetch_history.py:

    python backtest.py                      # everything: daily layer, threshold sweep, and the full Signal on the hourly window
    python backtest.py --no-hourly          # daily layer only
    python backtest.py --split 2019-01-01   # in-sample / out-of-sample boundary (default 2020-01-01)
    python backtest.py --universe nifty50   # or next50 (default: both together)

It is an EVENT STUDY, not a trading simulator: it asks "what did stocks do after the Signal changed to X?" and compares
that with other stocks on the same days. Read the Caveats section of the report before trusting any number.

How it stays fast: every indicator is computed ONCE per stock over the whole history (they only look backwards), and the
Signal is then read bar by bar. A self-test first proves that this matches the dashboard's own code on random dates.
Outputs: backtest.html (open it in a browser), plus backtest_out/ with the CSVs behind it.
"""
import argparse
import json
import os
import random
import sys
import datetime as dt

import numpy as np
import pandas as pd

import build_data as bd
from fetch_history import load_frame, path_for, OUT as HIST

P = bd.P
COST_PCT = 0.15            # round-trip cost: brokerage, taxes, slippage. Applied to raw returns only
HORIZONS = [5, 10, 20, 60]  # trading days after entry
MAIN_H = 20
MIN_GAP = 10               # an "event" is the first day in a state; repeats within 10 bars of the last one are dropped
MIN_XS = 20                # need at least this many stocks on a day to form the same-day average


# ------------------------------------------------------------------ daily features (whole series at once)
def base_series(df):
    """Everything that does not depend on the exhaustion thresholds, as full-length series."""
    h, l, c = df["High"], df["Low"], df["Close"]
    v = df["Volume"].fillna(0)
    sma20, sma50, sma200 = (c.rolling(P[k]).mean() for k in ("ma_fast", "ma_mid", "ma_slow"))
    st_dir, _ = bd.supertrend(h, l, c, P["st_len"], P["st_mult"])
    adx_, pdi, mdi = bd.adx(h, l, c, P["adx_len"])
    rsi_ = bd.rsi(c, P["rsi_len"])
    has_vol = v.rolling(60, min_periods=1).sum() > 0
    mfi_ = bd.mfi(h, l, c, v, P["mfi_len"]) if v.sum() > 0 else pd.Series(np.nan, index=c.index)
    obv_ = bd.obv(c, v)
    vol_avg = v.rolling(P["vol_len"]).mean()
    vol_ratio = (v / vol_avg).where(has_vol & (vol_avg > 0))
    fish, trig = bd.fisher(h, l, P["fisher_len"])

    n = np.arange(len(df)) + 1
    full = n >= P["ma_slow"] + 10
    sg = lambda s, a, b: np.where(s > a, 1, np.where(s < b, -1, 0))
    t = [np.where(c > sma50, 1, -1), np.where(sma20 > sma50, 1, -1), st_dir.values.astype(int),
         np.where(adx_ >= P["adx_min"], np.where(pdi > mdi, 1, -1), 0)]
    t5, t6 = np.where(c > sma200, 1, -1), np.where(sma50 > sma200, 1, -1)
    trend = np.where(full, (sum(t) + t5 + t6) / 6, sum(t) / 4)
    m1, m2 = sg(rsi_, 55, 45), sg(mfi_, 55, 45)
    mom = np.where(has_vol, (m1 + m2) / 2, m1)
    vp1 = np.where(obv_ > obv_.rolling(20).mean(), 1, -1)
    vp2 = np.where(c > c.shift(1), 1, -1)
    vscore = np.where(has_vol, np.where(vol_ratio >= 1.2, (vp1 + vp2) / 2, vp1), 0.0)
    score = bd.W_TREND * trend + bd.W_MOM * mom + bd.W_VOL * vscore
    label = np.where(score >= bd.BULL_AT, 2, np.where(score <= bd.BEAR_AT, 0, 1))      # 2 Bullish, 1 Neutral, 0 Bearish

    look = P["rsi_look"]
    fs = np.sign(fish - trig).replace(0, np.nan).ffill().fillna(0)
    B = pd.DataFrame({
        "open": df["Open"], "high": h, "low": l, "close": c, "score": score, "label": label,
        "sma20": sma20, "rsi": rsi_, "adx": adx_, "adx3": adx_.shift(3),
        "rpk": rsi_.rolling(look, min_periods=1).max(), "rlo": rsi_.rolling(look, min_periods=1).min(),
        "fs": fs, "fpk": fish.rolling(10, min_periods=1).max(), "flo": fish.rolling(10, min_periods=1).min(),
    }, index=df.index)
    B["valid"] = n >= bd.MIN_BARS
    return B


def exh_flags(B, p):
    """Exhaustion flag counts (up-move tired, down-move tired) and the one that applies to the stock's label."""
    adxf = ((B["adx"] >= p["adx_mature"]) & (B["adx"] <= B["adx3"])).astype(int)
    up = ((B["rpk"] >= p["rsi_hot"]) & (B["rsi"] <= B["rpk"] - p["rsi_move"])).astype(int) \
        + ((B["fs"] < 0) & (B["fpk"] >= p["fisher_hi"])).astype(int) + adxf
    dn = ((B["rlo"] <= p["rsi_cold"]) & (B["rsi"] >= B["rlo"] + p["rsi_move"])).astype(int) \
        + ((B["fs"] > 0) & (B["flo"] <= -p["fisher_hi"])).astype(int) + adxf
    return up, dn, np.where(B["label"] == 0, dn, up)


# ------------------------------------------------------------------ hourly features
def hourly_daily_snapshot(dfh):
    """Hourly state at the last bar of each session, as a DataFrame indexed by date."""
    h, l, c = dfh["High"], dfh["Low"], dfh["Close"]
    ema_f = c.ewm(span=bd.H["ema_fast"], adjust=False).mean()
    ema_s = c.ewm(span=bd.H["ema_slow"], adjust=False).mean()
    st_dir, _ = bd.supertrend(h, l, c, bd.H["st_len"], bd.H["st_mult"])
    rsi_ = bd.rsi(c, bd.H["rsi_len"])
    run = st_dir.groupby((st_dir != st_dir.shift()).cumsum()).cumcount() + 1        # bars since the last flip, incl. this one
    X = pd.DataFrame({"hclose": c, "st_dir": st_dir.astype(int), "st_bars": run, "ema20": ema_f, "ema50": ema_s,
                      "rsi": rsi_, "ok": np.arange(len(c)) + 1 >= bd.H["min_bars"]}, index=dfh.index)
    X["state"] = np.where((X.st_dir > 0) & (X.hclose > X.ema50), "Up", np.where((X.st_dir < 0) & (X.hclose < X.ema50), "Down", "Mixed"))
    X["dist_ema20"] = (X.hclose / X.ema20 - 1) * 100
    X["date"] = X.index.tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    last = X.groupby("date").tail(1)
    last = last[last.ok].set_index("date")
    return last


def signal_rows(panel_stock, snap):
    """Run the dashboard's own classify_setup + decide_signal for each day that has both daily and hourly data."""
    out = {}
    j = panel_stock.join(snap, how="inner", rsuffix="_h")
    LAB = {2: "Bullish", 1: "Neutral", 0: "Bearish"}
    for dte, r in j.iterrows():
        if not r["valid"]:
            continue
        label = LAB[int(r["label"])]
        hr = {"st_dir": int(r["st_dir"]), "st_bars": int(r["st_bars"]), "rsi": None if r["rsi_h"] != r["rsi_h"] else float(r["rsi_h"]),
              "dist_ema20": float(r["dist_ema20"]), "state": r["state"]}
        hr["setup"] = bd.classify_setup(label, hr)
        d = {"label": label, "exh": int(r["exh"]), "exh_why": ["flags"] * int(r["exh"]), "close": float(r["close"]), "sma20": float(r["sma20"])}
        sig, _ = bd.decide_signal(d, hr)
        out[dte] = (sig + (" ↺" if label == "Bearish" and sig in ("BUY", "WATCH") else ""), hr["setup"])
    return pd.DataFrame(out, index=["signal", "setup"]).T


# ------------------------------------------------------------------ loading
def load_all(universe):
    man = json.load(open(os.path.join(HIST, "manifest.json")))
    syms = []
    for key, u in man["universes"].items():
        if universe in ("all", key):
            syms += [(bd.yahoo(s), s, key) for s in u["symbols"]]
    daily, hourly = {}, {}
    for t, s, key in syms:
        p = path_for("daily", t)
        if os.path.exists(p):
            daily[s] = (load_frame(p), key)
        ph = path_for("hourly", t)
        if os.path.exists(ph):
            hourly[s] = load_frame(ph, hourly=True)
    return daily, hourly, man


def build_panel(daily, with_params=None):
    p = with_params or P
    frames = []
    for sym, (df, uni) in daily.items():
        if len(df) < bd.MIN_BARS + 30:
            continue
        B = base_series(df)
        up, dn, ex = exh_flags(B, p)
        B["exh_up"], B["exh_dn"], B["exh"] = up, dn, ex
        entry = B["open"].shift(-1)
        for hh in HORIZONS:
            B[f"ret{hh}"] = B["close"].shift(-hh) / entry - 1
        B["mae20"] = B["low"].iloc[::-1].rolling(20).min().iloc[::-1].shift(-1) / entry - 1
        B["sym"], B["uni"] = sym, uni
        frames.append(B)
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = panel.reset_index()
    for hh in HORIZONS:                                   # same-day average over all stocks = the "market" baseline
        g = panel.groupby("date")[f"ret{hh}"]
        xs = g.transform("mean").where(g.transform("count") >= MIN_XS)
        panel[f"ex{hh}"] = (panel[f"ret{hh}"] - xs) * 100
        panel[f"ret{hh}"] = panel[f"ret{hh}"] * 100 - COST_PCT
    panel["mae20"] = panel["mae20"] * 100
    panel["ym"] = panel["date"].dt.year * 100 + panel["date"].dt.month
    panel["year"] = panel["date"].dt.year
    return panel[panel["valid"]].reset_index(drop=True)


# ------------------------------------------------------------------ statistics
def tstat(vals):
    vals = pd.Series(vals).dropna()
    return float("nan") if len(vals) < 4 or vals.std() == 0 else vals.mean() / (vals.std() / np.sqrt(len(vals)))


def month_t(sub, col):
    """t-statistic of the mean, computed on monthly averages (stocks move together, so days are not independent)."""
    return tstat(sub.groupby("ym")[col].mean())


def events_of(panel, mask):
    """First day of each run of `mask` per stock, dropping repeats within MIN_GAP bars."""
    keep = []
    for sym, g in panel.assign(_m=mask).groupby("sym", sort=False):
        m = g["_m"].values
        first = m & ~np.r_[False, m[:-1]]
        last_kept = -10**9
        for k in np.where(first)[0]:
            if k - last_kept >= MIN_GAP:
                keep.append(g.index[k])
                last_kept = k
    return panel.loc[keep]


def stat_row(sub, h=MAIN_H, split=None):
    e = sub.dropna(subset=[f"ex{h}"])
    if not len(e):
        return None
    r = {"n": len(e), "months": e["ym"].nunique(), "mean_ex": e[f"ex{h}"].mean(), "median_ex": e[f"ex{h}"].median(),
         "hit": (e[f"ex{h}"] > 0).mean() * 100, "p10": e[f"ex{h}"].quantile(0.10), "mean_raw": e[f"ret{h}"].mean(),
         "t": month_t(e, f"ex{h}"), "mae": e["mae20"].median()}
    if split is not None:
        a, b = e[e["date"] < split], e[e["date"] >= split]
        r["is"] = a[f"ex{h}"].mean() if len(a) else np.nan
        r["oos"] = b[f"ex{h}"].mean() if len(b) else np.nan
        r["n_is"], r["n_oos"] = len(a), len(b)
    return r


def lift(panel, a, b, h=MAIN_H, lo=None, hi=None):
    """Mean same-day-relative return of days in A minus days in B (all days, month-averaged), with a t-stat."""
    d = panel.dropna(subset=[f"ex{h}"])
    if lo is not None:
        d = d[d["date"] >= lo]
    if hi is not None:
        d = d[d["date"] < hi]
    A = d[a.reindex(d.index, fill_value=False)].groupby("ym")[f"ex{h}"].mean()
    Bm = d[b.reindex(d.index, fill_value=False)].groupby("ym")[f"ex{h}"].mean()
    diff = (A - Bm).dropna()
    return (diff.mean() if len(diff) else np.nan), tstat(diff), int(a.reindex(d.index, fill_value=False).sum())


def verdict(l_is, t_is, l_oos, t_oos, expect):
    s = lambda x: np.sign(x) == expect
    if not (l_is == l_is and l_oos == l_oos):
        return "not enough data"
    if s(l_is) and s(l_oos) and abs(t_is) >= 2 and abs(t_oos) >= 2:
        return "supported in both periods"
    if s(l_is) and s(l_oos):
        return "right direction in both, but weak"
    if s(l_oos):
        return "right direction only out-of-sample"
    return "NOT supported"


# ------------------------------------------------------------------ report helpers
def f1(x, d=1, sign=False):
    if x is None or x != x:
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def md_table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def state_masks(P_):
    L, E, C = P_["label"], P_["exh"], P_["close"] > P_["sma20"]
    return {
        "Bullish, exhaustion 0–1": (L == 2) & (E < 2),
        "Bullish, tired (2+ flags)": (L == 2) & (E >= 2),
        "Neutral": L == 1,
        "Bearish, exhaustion 0–1": (L == 0) & (E < 2),
        "Bearish, tired (2+ flags)": (L == 0) & (E >= 2),
        "Bearish, tired + close above 20 DMA": (L == 0) & (E >= 2) & C,
    }


def sweep(panel, split):
    nar = panel[["date", "ym", "ex20"]]              # lift() only needs these; a narrow frame keeps the sweep quick
    base = dict(rsi_hot=P["rsi_hot"], rsi_cold=P["rsi_cold"], rsi_move=P["rsi_move"], fisher_hi=P["fisher_hi"], adx_mature=P["adx_mature"])
    grid = [(75, 25), (70, 30), (80, 20)], [2.0, 1.5, 2.5], [6, 4, 8], [40, 35, 45]
    rows = []
    for hot, cold in grid[0]:
        for fh in grid[1]:
            for mv in grid[2]:
                for am in grid[3]:
                    p = dict(base, rsi_hot=hot, rsi_cold=cold, fisher_hi=fh, rsi_move=mv, adx_mature=am)
                    up, dn, e = exh_flags(panel, p)
                    e = pd.Series(e, index=panel.index)
                    res = {"rsi_hot/cold": f"{hot}/{cold}", "fisher": fh, "rsi_move": mv, "adx": am}
                    for name, L in (("bull", 2), ("bear", 0)):
                        tired = (panel["label"] == L) & (e >= 2)
                        rest = (panel["label"] == L) & (e < 2)
                        for tag, lo, hi in (("is", None, split), ("oos", split, None)):
                            l, t, n = lift(nar, tired, rest, lo=lo, hi=hi)
                            res[f"{name}_lift_{tag}"], res[f"{name}_t_{tag}"] = l, t
                        res[f"{name}_n"] = int(tired.sum())
                    rows.append(res)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ self-test against the dashboard's own code
def selftest(daily, hourly, k=40, seed=7):
    rng = random.Random(seed)
    bad, n_ok, n_h = [], 0, 0
    syms = [s for s in daily if len(daily[s][0]) > 400]
    for _ in range(k):
        s = rng.choice(syms)
        df = daily[s][0]
        i = rng.randrange(bd.MIN_BARS + 20, len(df) - 1)
        B = base_series(df.iloc[:i + 1])           # truncated history: identical by construction if nothing looks ahead
        Bf = base_series(df)
        _, _, ex_t = exh_flags(B, P)
        _, _, ex_f = exh_flags(Bf, P)
        a = bd.analyze(df.iloc[:i + 1])
        ok = (a["label"] == {2: "Bullish", 1: "Neutral", 0: "Bearish"}[int(Bf["label"].iloc[i])] and abs(a["score"] - round(float(Bf["score"].iloc[i]), 2)) < 0.011
              and a["exh"] == int(ex_f[i]) and abs(a["close"] - float(Bf["close"].iloc[i])) < 0.011)
        ok = ok and int(B["label"].iloc[-1]) == int(Bf["label"].iloc[i]) and int(ex_t[-1]) == int(ex_f[i])      # no look-ahead
        if ok:
            n_ok += 1
        else:
            bad.append((s, str(df.index[i].date()), a["label"], a["score"], a["exh"], int(Bf["label"].iloc[i]), round(float(Bf["score"].iloc[i]), 2), int(ex_f[i])))
    hs = [s for s in hourly if s in daily and len(hourly[s]) > 600]
    for _ in range(min(k, 25) if hs else 0):
        s = rng.choice(hs)
        dfh = hourly[s]
        snap = hourly_daily_snapshot(dfh)
        dte = rng.choice(list(snap.index[5:]))
        cut = dfh[dfh.index.tz_convert("Asia/Kolkata").tz_localize(None).normalize() <= dte]
        ar = bd.analyze_hourly(cut)
        row = snap.loc[dte]
        if ar is None or ar["state"] != row["state"] or ar["st_bars"] != int(row["st_bars"]) or ar["st_dir"] != int(row["st_dir"]):
            bad.append((s, str(dte.date()), "hourly", ar and ar["state"], row["state"]))
        else:
            n_h += 1
    return n_ok, n_h, bad


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="all", choices=["all", "nifty50", "next50"])
    ap.add_argument("--split", default="2020-01-01")
    ap.add_argument("--no-hourly", action="store_true")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--out", default="backtest_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = dt.datetime.now()

    if not os.path.exists(os.path.join(HIST, "manifest.json")):
        print("No history/ folder found. Run  python fetch_history.py  first.")
        return 1
    daily, hourly, man = load_all(a.universe)
    if len(daily) < 20:
        print(f"Only {len(daily)} stocks have daily history; need at least 20. Run fetch_history.py again.")
        return 1
    print(f"Loaded daily history for {len(daily)} stocks" + ("" if a.no_hourly else f" and hourly for {len(hourly)}"))

    if not a.skip_selftest:
        ok_d, ok_h, bad = selftest(daily, {} if a.no_hourly else hourly)
        print(f"Self-test against the dashboard's own code: daily {ok_d} ok, hourly {ok_h} ok, {len(bad)} mismatches")
        if bad:
            for b in bad[:8]:
                print("   MISMATCH", b)
            print("Stopping: the backtest must reproduce the dashboard exactly. Send me this output.")
            return 2

    panel = build_panel(daily)
    split = pd.Timestamp(a.split)
    d0, d1 = panel["date"].min(), panel["date"].max()
    if not (d0 + pd.DateOffset(years=3) < split < d1 - pd.DateOffset(years=1)):
        split = d0 + (d1 - d0) / 2
        print(f"  note: split date moved to {split.date()} so both periods have enough data")
    print(f"Panel: {len(panel):,} stock-days, {d0.date()} to {d1.date()}, {panel['sym'].nunique()} stocks ({(dt.datetime.now()-t0).seconds}s)")

    S = state_masks(panel)
    md = []
    add = md.append
    add("# Backtest report\n")
    add(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. **Data:** {panel['sym'].nunique()} stocks, daily {d0.date()} to {d1.date()}"
        f" ({len(panel):,} stock-days). **Split:** in-sample before {split.date()}, out-of-sample after. "
        f"**Entry:** next day's open after the signal day; **cost:** {COST_PCT}% round trip on raw returns. "
        f"**Excess** = the stock's return minus the average of all stocks over the same days (so market direction cancels).\n")

    # --- expectation checks
    add("## 1. Does the logic behave as designed?\n")
    add("Each line compares **all days** in one state with all days in another (20-trading-day return, relative to the same-day average of all stocks, averaged by month). "
        "*IS* = in-sample period, *OOS* = out-of-sample. *t* around 2 or more (either sign) is the usual bar for \"unlikely to be chance\"; with this much overlap treat even that cautiously.\n")
    checks = [
        ("Bullish and tired (2+ flags) does worse than Bullish with 0–1 flags", S["Bullish, tired (2+ flags)"], S["Bullish, exhaustion 0–1"], -1),
        ("Bearish and tired (2+ flags) does better than Bearish with 0–1 flags", S["Bearish, tired (2+ flags)"], S["Bearish, exhaustion 0–1"], +1),
        ("Bearish, tired and back above the 20 DMA does better than Bearish and tired", S["Bearish, tired + close above 20 DMA"], S["Bearish, tired (2+ flags)"], +1),
        ("Bullish (0–1 flags) does better than Bearish (0–1 flags)", S["Bullish, exhaustion 0–1"], S["Bearish, exhaustion 0–1"], +1),
    ]
    rows = []
    for name, A, Bm, exp in checks:
        l1, t1, n1 = lift(panel, A, Bm, hi=split)
        l2, t2, n2 = lift(panel, A, Bm, lo=split)
        rows.append([name, "higher" if exp > 0 else "lower", f"{f1(l1,2,True)} (t {f1(t1)})", f"{f1(l2,2,True)} (t {f1(t2)})", n1 + n2, verdict(l1, t1, l2, t2, exp)])
    add(md_table(["Claim", "Expected", "IS difference, % pts (t)", "OOS difference, % pts (t)", "Days in first state", "Result"], rows))

    # --- events table
    add(f"\n## 2. First day in each state: what happened next ({MAIN_H} trading days)\n")
    add(f"An event is the first day a stock enters the state (repeats within {MIN_GAP} bars are dropped). *Mean/median excess* are in % points vs the same-day average. "
        "*Hit %* = share of events that beat the average. *P10* = the weak end (1 in 10 events did worse than this). "
        "*Worst dip* = median of the lowest price reached within 20 days of entry, vs the entry price. *Months* = how many different months the events come from (few months means the result rests on a few market episodes).\n")
    rows, ev_all = [], []
    for name, m in S.items():
        ev = events_of(panel, m)
        ev_all.append(ev.assign(state=name))
        r = stat_row(ev, MAIN_H, split)
        if r:
            rows.append([name, r["n"], r["months"], f1(r["mean_ex"], 2, True), f1(r["is"], 2, True), f1(r["oos"], 2, True), f1(r["median_ex"], 2, True),
                         f1(r["hit"], 0), f1(r["p10"], 1, True), f1(r["mean_raw"], 2, True), f1(r["t"]), f1(r["mae"], 1)])
    add(md_table(["State", "Events", "Months", "Mean excess", "IS", "OOS", "Median excess", "Hit %", "P10", "Mean raw (net of cost)", "t (monthly)", "Worst dip %"], rows))
    pd.concat(ev_all).drop(columns=["valid"], errors="ignore").to_csv(os.path.join(a.out, "events_daily_layer.csv"), index=False)

    add("\n### Other horizons (mean excess, % points)\n")
    rows = []
    for name, m in S.items():
        ev = events_of(panel, m)
        rows.append([name] + [f1(stat_row(ev, h)["mean_ex"], 2, True) if stat_row(ev, h) else "–" for h in HORIZONS])
    add(md_table(["State"] + [f"{h} days" for h in HORIZONS], rows))

    add("\n### Year by year (events, 20-day mean excess, % points; n in brackets)\n")
    keyst = ["Bullish, tired (2+ flags)", "Bearish, tired (2+ flags)", "Bearish, tired + close above 20 DMA"]
    yrs = sorted(panel["year"].unique())
    rows = []
    for name in keyst:
        ev = events_of(panel, S[name]).dropna(subset=["ex20"])
        row = [name]
        for y in yrs:
            e = ev[ev["year"] == y]
            row.append(f"{e['ex20'].mean():+.1f} ({len(e)})" if len(e) >= 3 else "–")
        rows.append(row)
    add(md_table(["State"] + [str(y) for y in yrs], rows))

    # --- sweep
    print("Threshold sweep ...")
    sw = sweep(panel, split)
    sw.to_csv(os.path.join(a.out, "sweep_grid.csv"), index=False)
    add("\n## 3. Are the thresholds a lucky pick?\n")
    add("Each row changes ONE setting from the dashboard default (marked **default**) and re-measures the same thing as claims 1 and 2: the difference in 20-day excess return between tired and not-tired days. "
        "For the Bullish side a negative number is good (tired stocks lag); for the Bearish side a positive number is good. "
        "If neighbouring values give similar numbers, the setting is not a knife-edge. If one value looks much better than its neighbours, distrust it. The full 81-combination grid is in `sweep_grid.csv`.\n")
    dflt = {"rsi_hot/cold": f"{P['rsi_hot']}/{P['rsi_cold']}", "fisher": P["fisher_hi"], "rsi_move": P["rsi_move"], "adx": P["adx_mature"]}
    rows = []
    for col, vals in (("rsi_hot/cold", ["70/30", "75/25", "80/20"]), ("fisher", [1.5, 2.0, 2.5]), ("rsi_move", [4, 6, 8]), ("adx", [35, 40, 45])):
        for v in vals:
            sub = sw[(sw[col] == v) & np.all([sw[k] == dflt[k] for k in dflt if k != col], axis=0)]
            if not len(sub):
                continue
            r = sub.iloc[0]
            tag = " **default**" if v == dflt[col] else ""
            rows.append([f"{col} = {v}{tag}", f1(r["bull_lift_is"], 2, True), f1(r["bull_lift_oos"], 2, True), int(r["bull_n"]),
                         f1(r["bear_lift_is"], 2, True), f1(r["bear_lift_oos"], 2, True), int(r["bear_n"])])
    add(md_table(["Setting", "Bullish tired: IS", "OOS", "days", "Bearish tired: IS", "OOS", "days"], rows))

    # --- full signal on the hourly window
    if not a.no_hourly and hourly:
        print("Full Signal on the hourly window ...")
        parts = []
        for sym, (df, uni) in daily.items():
            if sym not in hourly:
                continue
            snap = hourly_daily_snapshot(hourly[sym])
            ps = panel[panel["sym"] == sym].set_index("date")
            if not len(snap) or not len(ps):
                continue
            sg = signal_rows(ps, snap)
            if len(sg):
                parts.append(ps.join(sg, how="inner").assign(sym=sym).reset_index())
        if parts:
            W = pd.concat(parts, ignore_index=True)
            w0, w1 = W["date"].min(), W["date"].max()
            mid = w0 + (w1 - w0) / 2
            W.to_csv(os.path.join(a.out, "signal_days_hourly_window.csv"), index=False)
            add(f"\n## 4. The full Signal, including the hourly layer\n")
            add(f"Hourly history only reaches back to {w0.date()}, so this covers {w0.date()} to {w1.date()} ({W['sym'].nunique()} stocks, {len(W):,} stock-days). "
                f"It runs the dashboard's own `classify_setup` and `decide_signal` on each day's closing hourly state. It is a short window, so it is **weaker evidence** than sections 1 to 3; "
                f"the halves below are {w0.date()} to {mid.date()} and {mid.date()} to {w1.date()}.\n")
            sigs = ["BUY", "BUY ↺", "WATCH", "WATCH ↺", "HOLD", "WAIT", "REDUCE", "AVOID"]
            rows = []
            for s in sigs:
                m = W["signal"] == s
                if not m.any():
                    continue
                ev = events_of(W, m)
                r = stat_row(ev, MAIN_H)
                alld = W[m].dropna(subset=["ex20"])
                rows.append([s, int(m.sum()), len(ev), f1(alld["ex20"].mean(), 2, True), f1(r["mean_ex"], 2, True) if r else "–", f1(r["hit"], 0) if r else "–",
                             f1(r["p10"], 1, True) if r else "–", f1(r["mean_raw"], 2, True) if r else "–", f1(r["mae"], 1) if r else "–"])
            add(md_table(["Signal", "Days", "Events", "Mean excess, all days", "Mean excess, events", "Hit % (events)", "P10", "Mean raw (events, net)", "Worst dip %"], rows))
            def hl_lift(A, Bm, exp, name):
                l1, t1, _ = lift(W, A, Bm, hi=mid)
                l2, t2, n = lift(W, A, Bm, lo=mid)
                return [name, "higher" if exp > 0 else "lower", f"{f1(l1,2,True)} (t {f1(t1)})", f"{f1(l2,2,True)} (t {f1(t2)})", n, verdict(l1, t1, l2, t2, exp)]
            sig = W["signal"]
            add("\n**Claims about the full Signal** (all days, 20-day excess, two halves of the window):\n")
            add(md_table(["Claim", "Expected", "First half (t)", "Second half (t)", "Days", "Result"], [
                hl_lift(sig == "REDUCE", sig == "HOLD", -1, "REDUCE does worse than HOLD"),
                hl_lift(sig == "BUY", sig == "HOLD", +1, "BUY does better than HOLD"),
                hl_lift(sig.isin(["WATCH ↺", "BUY ↺"]), sig == "AVOID", +1, "WATCH/BUY ↺ does better than AVOID"),
                hl_lift(sig.isin(["BUY", "HOLD", "WATCH"]), sig.isin(["WAIT", "AVOID", "REDUCE"]), +1, "BUY/HOLD/WATCH (daily Bullish) does better than WAIT/AVOID/REDUCE"),
            ]))
        else:
            add("\n## 4. The full Signal, including the hourly layer\n\nNo overlap between daily and hourly history was found, so this section was skipped.\n")

    add("""
## Caveats: read before trusting any number

- **Survivorship bias.** Only stocks that are in the Nifty 50 / Next 50 today are tested. Companies that fell out of the index are missing, which flatters every result, especially for buying weakness. Treat gains as optimistic.
- **Not a trading simulation.** There are no stops, position sizing, or exits. It measures what stocks did after a state began, relative to other stocks that day. A good number here is a reason to build exit rules, not proof of a profitable system.
- **Overlap and clustering.** Stocks move together, so 500 events may come from only a few dozen market episodes. The *Months* column and the monthly *t* are there to show that. Few months means weak evidence.
- **Many tests, one history.** The more rows you read, the more likely one looks good by luck. Judge by consistency (IS and OOS agree, neighbouring settings agree, most years agree), not by the best row.
- **Data quality.** Yahoo's adjusted history can contain errors for splits and demergers. A handful of extreme events can move a mean; the median and P10 columns are less sensitive.
- **Hourly window is short** (about two years), so section 4 can only say "consistent so far".
- **Past behaviour is not a forecast,** and this is not investment advice.
""")
    text = "\n".join(md)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if bd.build_guide(os.path.join(a.out, "report.md"), "backtest.html"):
        h = open("backtest.html", encoding="utf-8").read().replace("Nifty Trend Dashboard: Guide", "Nifty Trend Dashboard: Backtest")
        open("backtest.html", "w", encoding="utf-8").write(h)
    print(f"\nDone in {(dt.datetime.now()-t0).seconds}s. Open backtest.html in your browser. CSVs are in {a.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
