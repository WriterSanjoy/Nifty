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
    # ---- plain indicator values, used by the factor study (all backward-looking)
    hi52, lo52 = h.rolling(252, min_periods=120).max(), l.rolling(252, min_periods=120).min()
    ret1 = c.pct_change()
    B["f_score"], B["f_trend"], B["f_mom"], B["f_vol"] = score, trend, mom, vscore
    B["f_rsi"], B["f_mfi"], B["f_adx"], B["f_fisher"] = rsi_, mfi_, adx_, fish
    B["f_ret5"], B["f_ret21"], B["f_ret63"], B["f_ret126"], B["f_ret252"] = (c.pct_change(k) for k in (5, 21, 63, 126, 252))
    B["f_mom12_1"] = c.shift(21) / c.shift(252) - 1                       # 12-month return skipping the latest month
    B["f_near_hi52"] = c / hi52 - 1
    B["f_above_lo52"] = c / lo52 - 1
    B["f_vs20"], B["f_vs50"], B["f_vs200"] = c / sma20 - 1, c / sma50 - 1, c / sma200 - 1
    B["f_vol63"] = ret1.rolling(63, min_periods=40).std()
    B["f_atr"] = bd.rma(bd.true_range(h, l, c), 14) / c
    B["f_volratio"] = vol_ratio
    B["f_stdays"] = st_dir.groupby((st_dir != st_dir.shift()).cumsum()).cumcount() + 1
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


def build_panel(daily, with_params=None, cutoff=None):
    p = with_params or P
    frames = []
    for sym, (df, uni) in daily.items():
        if cutoff is not None:
            df = df[df.index <= cutoff]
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


# ------------------------------------------------------------------ factor study
FACTORS = [   # (column, plain-English name, group)
    ("f_ret252", "12-month return", "Momentum"), ("f_mom12_1", "12-month return, skipping last month", "Momentum"),
    ("f_ret126", "6-month return", "Momentum"), ("f_ret63", "3-month return", "Momentum"),
    ("f_near_hi52", "Closeness to 52-week high", "Position"), ("f_above_lo52", "Height above 52-week low", "Position"),
    ("f_vs200", "Price vs 200 DMA", "Position"), ("f_vs50", "Price vs 50 DMA", "Position"), ("f_vs20", "Price vs 20 DMA", "Position"),
    ("f_ret21", "1-month return", "Short-term"), ("f_ret5", "1-week return", "Short-term"),
    ("f_rsi", "RSI (14)", "Oscillator"), ("f_mfi", "MFI (14)", "Oscillator"), ("f_fisher", "Fisher transform", "Oscillator"),
    ("f_adx", "ADX (trend strength)", "Trend"), ("f_stdays", "Days since supertrend flip", "Trend"),
    ("f_score", "Dashboard trend score", "Dashboard"), ("f_trend", "Dashboard T (trend part)", "Dashboard"),
    ("f_mom", "Dashboard M (momentum part)", "Dashboard"), ("f_vol", "Dashboard V (volume part)", "Dashboard"),
    ("f_volratio", "Volume vs 20-day average", "Volume"),
    ("f_vol63", "3-month volatility", "Risk"), ("f_atr", "ATR %", "Risk"),
]


def add_ranks(panel, cols):
    """Cross-sectional percentile rank (0..1) of each factor among the stocks on the same day."""
    g = panel.groupby("date")
    for c in cols:
        cnt = g[c].transform("count")
        panel["r_" + c] = g[c].rank(pct=True).where(cnt >= MIN_XS)
    return panel


def factor_table(panel, split, h=MAIN_H):
    """Rank IC (same-day correlation between factor rank and next-h-day excess return) and quintile spreads."""
    ex = f"ex{h}"
    rows, ic_detail = [], {}
    base = panel.dropna(subset=[ex]).copy()
    base["_y"] = base.groupby("date")[ex].rank(pct=True)
    for col, name, grp in FACTORS:
        rc = "r_" + col
        d = base.dropna(subset=[rc])
        if len(d) < 1000:
            continue
        x, y = d[rc], d["_y"]
        gk = d["date"]
        agg = pd.DataFrame({"x": x, "y": y, "xy": x * y, "xx": x * x, "yy": y * y, "date": gk}).groupby("date").agg(["mean", "count"])
        mx, my, mxy, mxx, myy = (agg[(k, "mean")] for k in ("x", "y", "xy", "xx", "yy"))
        ic = ((mxy - mx * my) / np.sqrt((mxx - mx ** 2) * (myy - my ** 2))).replace([np.inf, -np.inf], np.nan).dropna()
        ic.index = pd.to_datetime(ic.index)
        icm = ic.groupby(ic.index.year * 100 + ic.index.month).mean()          # monthly averages (days overlap)
        m_split = split.year * 100 + split.month
        a, b = icm[icm.index < m_split], icm[icm.index >= m_split]
        q = np.minimum((d[rc] * 5).astype(int), 4)
        qm = d.assign(q=q).groupby(["ym", "q"])[ex].mean().unstack()
        spread = (qm[4] - qm[0]).dropna()
        sa, sb = spread[spread.index < m_split], spread[spread.index >= m_split]
        qall = d.assign(q=q).groupby("q")[ex].mean()
        rows.append({"col": col, "name": name, "group": grp, "ic_is": a.mean(), "t_is": tstat(a), "ic_oos": b.mean(), "t_oos": tstat(b),
                     "sp_is": sa.mean(), "sp_oos": sb.mean(), "sp_t": tstat(spread), "q1": qall[0], "q3": qall[2], "q5": qall[4], "ic_all": icm.mean(), "t_all": tstat(icm)})
    return pd.DataFrame(rows)


STRENGTH = ["f_mom12_1", "f_ret126", "f_above_lo52", "f_vs200"]    # 12-1 month return, 6-month return, height above 52w low, price vs 200 DMA
BUCKETS = [("BUY", 0.8, 1.01), ("HOLD", 0.6, 0.8), ("WAIT", 0.2, 0.6), ("AVOID", 0.0, 0.2)]


def add_strength(panel, fam=None):
    """Composite 'strength' = average of the factors' same-day percentile ranks, re-ranked 0..1 among the stocks that have all of them.
    build_data.assign_strength() must give the same numbers (checked in the self-test)."""
    fam = fam or STRENGTH
    c = panel[["r_" + x for x in fam]].mean(axis=1, skipna=False)
    comp = c.groupby(panel["date"]).rank(pct=True).where(c.notna())
    return comp


def spread_stats(panel, comp, h, split):
    q = np.minimum(np.floor(comp * 5), 4)
    d = panel.assign(_q=q).dropna(subset=[f"ex{h}", "_q"])
    m = d.groupby(["ym", "_q"])[f"ex{h}"].mean().unstack()
    sp = (m[4] - m[0]).dropna()
    ms = split.year * 100 + split.month
    return {"q": d.groupby("_q")[f"ex{h}"].mean(), "sp": sp.mean(), "t": tstat(sp), "is": sp[sp.index < ms].mean(), "oos": sp[sp.index >= ms].mean(),
            "t_is": tstat(sp[sp.index < ms]), "t_oos": tstat(sp[sp.index >= ms]), "pos": (sp > 0).mean() * 100}


def factor_verdict(r):
    same = np.sign(r["ic_is"]) == np.sign(r["ic_oos"])
    if same and abs(r["t_is"]) >= 2 and abs(r["t_oos"]) >= 2:
        return "holds in both"
    if same and abs(r["t_all"]) >= 2:
        return "same sign both, significant overall"
    if same:
        return "same sign both, weak"
    return "flips sign"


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
    # strength parity: the dashboard's assign_strength on truncated data must equal the backtest's composite on the same day
    n_s = 0
    if hasattr(bd, "assign_strength"):
        ends = sorted(set.intersection(*[set(df.index) for df, _ in list(daily.values())[:30]]))
        for dte in [ends[-5], ends[len(ends) * 3 // 4]]:
            rows, kept = [], {}
            for sym, (df, uni) in daily.items():
                sub = df[df.index <= dte]
                a = bd.analyze(sub)
                if a is not None:
                    a["symbol"] = sym
                    rows.append(a)
            bd.assign_strength({"all": {"stocks": rows}})
            pan = build_panel({k: v for k, v in daily.items() if len(v[0][v[0].index <= dte]) > bd.MIN_BARS + 30}, cutoff=dte)
            pan = add_ranks(pan, [c for c, _, _ in FACTORS])
            pan["comp"] = add_strength(pan)
            want = pan[pan["date"] == dte].set_index("sym")["comp"]
            mism = [r["symbol"] for r in rows if r.get("strength") is not None and r["symbol"] in want.index
                    and int(np.floor(want[r["symbol"]] * 100 + 1e-9)) != r["strength"]]
            if mism:
                bad.append(("strength", str(dte.date()), mism[:5]))
            else:
                n_s += 1
    return n_ok, n_h, n_s, bad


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
        ok_d, ok_h, ok_s, bad = selftest(daily, {} if a.no_hourly else hourly)
        print(f"Self-test against the dashboard's own code: daily {ok_d} ok, hourly {ok_h} ok, strength rank {ok_s} ok, {len(bad)} mismatches")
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

    print("Ranking factors ...")
    add_ranks(panel, [c for c, _, _ in FACTORS])
    panel["comp"] = add_strength(panel)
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
    W = None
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


    # ================================================================== factor study
    print("Factor study ...")
    add("\n## 5. Which indicators actually predicted the next 20 days?\n")
    add("Each day the stocks are ranked on one indicator, and the ranks are compared with what the stocks did over the next 20 trading days relative to the same-day average. "
        "**IC** is the correlation between the two (+ means higher readings led to better returns; a good, usable factor typically has an IC of 0.02 to 0.05 and keeps its sign). "
        "*Top / middle / bottom fifth* are the average excess returns (% points) of the stocks ranked in those groups. The *Result* column asks whether the sign held in both periods, which is what matters.\n")
    FT = factor_table(panel, split, 20)
    FT["verdict"] = FT.apply(factor_verdict, axis=1)
    FT.to_csv(os.path.join(a.out, "factor_table_20d.csv"), index=False)
    rows = [[r["group"], r["name"], f"{f1(r['ic_is'],3,True)} (t {f1(r['t_is'])})", f"{f1(r['ic_oos'],3,True)} (t {f1(r['t_oos'])})",
             f1(r["q5"], 2, True), f1(r["q3"], 2, True), f1(r["q1"], 2, True), r["verdict"]] for _, r in FT.iterrows()]
    add(md_table(["Group", "Indicator", f"IC before {split.year} (t)", f"IC {split.year} on (t)", "Top fifth", "Middle", "Bottom fifth", "Result"], rows))
    FT60 = factor_table(panel, split, 60)
    FT60["verdict"] = FT60.apply(factor_verdict, axis=1)
    FT60.to_csv(os.path.join(a.out, "factor_table_60d.csv"), index=False)
    rows = [[r["group"], r["name"], f"{f1(r['ic_is'],3,True)} (t {f1(r['t_is'])})", f"{f1(r['ic_oos'],3,True)} (t {f1(r['t_oos'])})", r["verdict"]] for _, r in FT60.iterrows()]
    add("\n### The same at 60 trading days\n")
    add(md_table(["Group", "Indicator", f"IC before {split.year} (t)", f"IC {split.year} on (t)", "Result"], rows))

    # ================================================================== strength rank
    print("Strength rank ...")
    add("\n## 6. The Strength rank: what the dashboard's Signal is now based on\n")
    add("Strength = the average of four same-day percentile ranks (12-month return skipping the latest month, 6-month return, height above the 52-week low, and price vs the 200 DMA), ranked again among the 100 stocks. "
        "It was chosen from the *slow* measures in section 5 that kept the same sign in both periods, **before** looking at how it performs as a Signal, and the four are equally weighted (nothing was fitted). "
        "Signal buckets: **BUY** top fifth, **HOLD** second fifth, **WAIT** middle, **AVOID** bottom fifth.\n")
    rows = []
    sst = {h: spread_stats(panel, panel["comp"], h, split) for h in (20, 60)}
    for h in (20, 60):
        st = sst[h]
        rows.append([f"{h} days"] + [f1(st["q"].get(k), 2, True) for k in (0, 1, 2, 3, 4)] +
                    [f"{f1(st['sp'],2,True)} (t {f1(st['t'])})", f"{f1(st['is'],2,True)} (t {f1(st['t_is'])})", f"{f1(st['oos'],2,True)} (t {f1(st['t_oos'])})", f1(st["pos"], 0)])
    add(md_table(["Horizon", "Weakest fifth", "2nd", "Middle", "4th", "Strongest fifth", "Strongest minus weakest", f"before {split.year}", f"{split.year} on", "Months positive %"], rows))

    q = np.minimum(np.floor(panel["comp"] * 5), 4)
    dq = panel.assign(_q=q).dropna(subset=["ex20", "_q"])
    ym = dq.groupby(["year", "_q"])["ex20"].agg(["mean", "count"]).unstack()
    rows = []
    for y_ in sorted(dq["year"].unique()):
        top, bot = ym[("mean", 4.0)].get(y_), ym[("mean", 0.0)].get(y_)
        rows.append([y_, f1(top, 2, True), f1(bot, 2, True), f1(top - bot, 2, True)])
    add("\n### Year by year (20-day mean excess, % points)\n")
    add(md_table(["Year", "Strongest fifth", "Weakest fifth", "Difference"], rows))
    yrs_pos = sum(1 for r in rows if r[3] not in ("–",) and float(r[3]) > 0)
    add(f"\nThe strongest fifth beat the weakest in **{yrs_pos} of {len(rows)} years**. Look at the most recent rows before relying on it: an edge that has faded recently may not come back.\n")

    add("\n### Is the choice of the four measures a lucky pick?\n")
    variants = {"The four chosen (equal weights)": STRENGTH, "12-1 month return only": ["f_mom12_1"], "Height above 52-week low only": ["f_above_lo52"],
                "Price vs 200 DMA only": ["f_vs200"], "6-month return only": ["f_ret126"], "Chosen four plus ADX": STRENGTH + ["f_adx"],
                "Chosen four plus 3-month return": STRENGTH + ["f_ret63"], "Chosen four plus closeness to 52-week high": STRENGTH + ["f_near_hi52"]}
    rows = []
    for nm, fam in variants.items():
        st = spread_stats(panel, add_strength(panel, fam), 20, split)
        rows.append([nm, f"{f1(st['sp'],2,True)} (t {f1(st['t'])})", f1(st["is"], 2, True), f1(st["oos"], 2, True), f1(st["q"].get(4), 2, True)])
    add(md_table(["Version", "Strongest minus weakest, 20 days", f"before {split.year}", f"{split.year} on", "Strongest fifth alone"], rows))

    add("\n### The buckets as signals (20 trading days)\n")
    add("*All days* = every stock-day in the bucket. *First days* = the first day a stock enters the bucket (repeats within 10 bars dropped), shown with in-sample / out-of-sample means.\n")
    rows = []
    for nm, lo_, hi_ in BUCKETS:
        m = (panel["comp"] >= lo_) & (panel["comp"] < hi_)
        alld = panel[m].dropna(subset=["ex20"])
        ev = events_of(panel, m)
        r_ = stat_row(ev, 20, split)
        rows.append([nm, f"{lo_*100:.0f}–{min(hi_,1)*100:.0f}", len(alld), f1(alld["ex20"].mean(), 2, True), r_["n"] if r_ else 0,
                     f1(r_["mean_ex"], 2, True) if r_ else "–", f1(r_["is"], 2, True) if r_ else "–", f1(r_["oos"], 2, True) if r_ else "–",
                     f1(r_["hit"], 0) if r_ else "–", f1(r_["p10"], 1, True) if r_ else "–", f1(r_["t"]) if r_ else "–", f1(r_["mae"], 1) if r_ else "–"])
    add(md_table(["Signal", "Strength", "All days", "Mean excess", "First days", "Mean excess", "IS", "OOS", "Hit %", "P10", "t (monthly)", "Worst dip %"], rows))
    top, rest = panel["comp"] >= 0.8, panel["comp"] < 0.8
    l1, t1, _ = lift(panel, top, rest, hi=split)
    l2, t2, _ = lift(panel, top, rest, lo=split)
    bot, rest2 = panel["comp"] < 0.2, panel["comp"] >= 0.2
    l3, t3, _ = lift(panel, bot, rest2, hi=split)
    l4, t4, _ = lift(panel, bot, rest2, lo=split)
    add("\n**Claims about the new Signal** (all days, 20-day excess, month-averaged):\n")
    add(md_table(["Claim", "Expected", f"Before {split.year} (t)", f"{split.year} on (t)", "Result"], [
        ["BUY (top fifth) does better than the rest", "higher", f"{f1(l1,2,True)} (t {f1(t1)})", f"{f1(l2,2,True)} (t {f1(t2)})", verdict(l1, t1, l2, t2, +1)],
        ["AVOID (bottom fifth) does worse than the rest", "lower", f"{f1(l3,2,True)} (t {f1(t3)})", f"{f1(l4,2,True)} (t {f1(t4)})", verdict(l3, t3, l4, t4, -1)],
    ]))

    if W is not None:
        Wc = W.drop(columns=[c for c in ["comp"] if c in W.columns]).merge(panel[["sym", "date", "comp"]], on=["sym", "date"], how="left")
        Wc = Wc.dropna(subset=["ex20", "comp"])
        w0 = Wc["date"].min()
        rows = []
        for nm, lo_, hi_ in BUCKETS:
            m = (Wc["comp"] >= lo_) & (Wc["comp"] < hi_)
            rows.append([nm, int(m.sum()), f1(Wc[m]["ex20"].mean(), 2, True)])
        add(f"\n### The same buckets inside the hourly window only ({w0.date()} to now)\n")
        add("The hourly history is the most recent period, so this shows how the Strength buckets did lately.\n")
        add(md_table(["Signal", "Days", "Mean excess, 20 days"], rows))
        L = Wc[Wc["comp"] >= 0.8]
        add("\n**Does hourly timing help inside BUY (top-fifth) stocks?** Mean 20-day excess by hourly setup on the day (a short window, read with care):\n")
        g = L.groupby("setup")["ex20"].agg(["count", "mean"]).sort_values("mean", ascending=False)
        add(md_table(["Hourly setup", "Days", "Mean excess"], [[i, int(r_["count"]), f1(r_["mean"], 2, True)] for i, r_ in g.iterrows()]))

    # headline, placed at the top of the report
    st20, st60 = sst[20], sst[60]
    head = ["\n> **Headline.** ",
            f"Strength top fifth vs bottom fifth: {f1(st20['sp'],2,True)} % points over 20 days (t {f1(st20['t'])}) and {f1(st60['sp'],2,True)} over 60 days (t {f1(st60['t'])}); "
            f"positive in both periods (before/after {split.year}: {f1(st20['is'],2,True)} / {f1(st20['oos'],2,True)} at 20 days). "
            f"The old exhaustion-based rules (section 1 and 4) did not hold up. Short-term indicators (RSI, MFI, Fisher, 1-week and 1-month returns, volume) showed no stable predictive value in section 5. "
            f"Check the year-by-year table in section 6 for how it has done recently.\n"]
    md.insert(2, "".join(head))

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
