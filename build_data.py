#!/usr/bin/env python3
"""
Nifty trend dashboard - data builder (daily candles, Nifty 50 first).

Fetches daily OHLCV, computes indicators and a grouped trend score for each
stock plus the index, and writes data.json / data.js for index.html.

    pip install yfinance pandas numpy
    python build_data.py

The data source is isolated in fetch_prices(), so it can later be swapped for
Dhan's historical-data API without touching any indicator logic.
"""
import json
import os
import math
import time
import sys
import datetime as dt

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
P = dict(
    ma_fast=20, ma_mid=50, ma_slow=200,
    st_len=10, st_mult=3.0,
    adx_len=14, adx_min=25,
    rsi_len=14, mfi_len=14,
    vol_len=20,
    # exhaustion checks (has the up-move already run its course?)
    # Up-move tired:   Fisher turned down after peaking >= fisher_hi; RSI peaked >= rsi_hot, now rsi_move lower.
    # Down-move tired: Fisher turned up after a low <= -fisher_hi;   RSI fell to <= rsi_cold, now rsi_move higher.
    fisher_len=9, fisher_hi=2.0,
    rsi_hot=75, rsi_cold=25, rsi_move=6, rsi_look=10,    # peaks / lows are taken over the last rsi_look sessions
    adx_mature=40,                    # ADX at or above this and no longer rising
)
W_TREND, W_MOM, W_VOL = 0.5, 0.3, 0.2      # composite weights
BULL_AT, BEAR_AT = 0.35, -0.35             # label thresholds

INDEX_TICKER = "^NSEI"
INDEX_VOLUME_PROXY = "NIFTYBEES.NS"        # index volume on Yahoo is unreliable
VIX_TICKER = "^INDIAVIX"
BANK_TICKER = "^NSEBANK"

# Verify against NSE's current constituents before relying on this list;
# the index is reconstituted twice a year.
NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TMPV", "TATASTEEL",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
]

# Nifty Next 50 as published for 30 Mar 2026. Fallback only: the script first tries NSE's live list.
NEXT50 = [
    "ABB", "ADANIENSOL", "ADANIGREEN", "ADANIPOWER", "AMBUJACEM",
    "BAJAJHLDNG", "BANKBARODA", "BOSCHLTD", "BPCL", "BRITANNIA",
    "CANBK", "CGPOWER", "CHOLAFIN", "CUMMINSIND", "DIVISLAB",
    "DLF", "DMART", "ENRIN", "GAIL", "GODREJCP",
    "HAL", "HDFCAMC", "HINDZINC", "HYUNDAI", "INDHOTEL",
    "IOC", "IRFC", "JINDALSTEL", "LODHA", "LTIM",
    "MAZDOCK", "MOTHERSON", "MUTHOOTFIN", "PFC", "PIDILITIND",
    "PNB", "RECLTD", "SHREECEM", "SIEMENS", "SOLARINDS",
    "TATACAP", "TATAPOWER", "TMCV", "TORNTPHARM", "TVSMOTOR",
    "UNIONBANK", "UNITDSPR", "VBL", "VEDL", "ZYDUSLIFE",
]

MIN_BARS = 80          # fewer daily candles than this: the stock is skipped as "too little history"
# If Yahoo uses a different ticker than NSE's symbol, add it here, e.g. {"VAML": "VAML"}.
TICKER_OVERRIDES = {}
yahoo = lambda sym: TICKER_OVERRIDES.get(sym, sym) + ".NS"

LIST_URL = "https://www.niftyindices.com/IndexConstituent/{}.csv"
UNIVERSES = {
    "nifty50": dict(name="Nifty 50", index="^NSEI", etf="NIFTYBEES.NS",
                    csv="ind_nifty50list", fallback=NIFTY50),
    "next50": dict(name="Nifty Next 50", index="^NSMIDCP", etf="JUNIORBEES.NS",
                   csv="ind_niftynext50list", fallback=NEXT50),
}


# -------------------------------------------------------------- indicators
def rma(s, n):
    """Wilder's smoothing."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def rsi(c, n):
    d = c.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    rs = rma(up, n) / rma(dn, n)
    return 100 - 100 / (1 + rs)


def adx(h, l, c, n):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr_ = rma(true_range(h, l, c), n)
    pdi = 100 * rma(pdm, n) / atr_
    mdi = 100 * rma(mdm, n) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n), pdi, mdi


def supertrend(h, l, c, n, m):
    """Returns (direction series: +1 up / -1 down / 0 warm-up, line series)."""
    atr_ = rma(true_range(h, l, c), n)
    hl2 = ((h + l) / 2).values
    a = atr_.values
    ub, lb, cv = hl2 + m * a, hl2 - m * a, c.values
    N = len(cv)
    fub, flb = ub.copy(), lb.copy()
    dirn = np.zeros(N, dtype=int)
    line = np.full(N, np.nan)
    valid = np.where(~np.isnan(a))[0]
    if len(valid) == 0:
        return pd.Series(dirn, index=c.index), pd.Series(line, index=c.index)
    s = valid[0]
    dirn[s], line[s] = 1, flb[s]
    for i in range(s + 1, N):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or cv[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or cv[i - 1] < flb[i - 1]) else flb[i - 1]
        if dirn[i - 1] == 1:
            dirn[i] = -1 if cv[i] < flb[i] else 1
        else:
            dirn[i] = 1 if cv[i] > fub[i] else -1
        line[i] = flb[i] if dirn[i] == 1 else fub[i]
    return pd.Series(dirn, index=c.index), pd.Series(line, index=c.index)


def mfi(h, l, c, v, n):
    tp = (h + l + c) / 3
    mf, d = tp * v, tp.diff()
    pos = mf.where(d > 0, 0.0).rolling(n).sum()
    neg = mf.where(d < 0, 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg)


def obv(c, v):
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


def fisher(h, l, n):
    """Ehlers' Fisher Transform of the median price over n bars. Returns (fisher, trigger),
    where the trigger is the previous bar's value, so 'Fisher crosses below its trigger'
    means Fisher has turned down."""
    mid = ((h + l) / 2).values
    s = pd.Series(mid)
    hi, lo = s.rolling(n).max().values, s.rolling(n).min().values
    N = len(mid)
    fish = np.full(N, np.nan)
    v_prev, f_prev = 0.0, 0.0
    for i in range(N):
        if np.isnan(hi[i]) or hi[i] == lo[i]:
            continue
        v = 0.33 * 2 * ((mid[i] - lo[i]) / (hi[i] - lo[i]) - 0.5) + 0.67 * v_prev
        v = max(min(v, 0.999), -0.999)
        f = 0.5 * np.log((1 + v) / (1 - v)) + 0.5 * f_prev
        fish[i], v_prev, f_prev = f, v, f
    f_ser = pd.Series(fish, index=h.index)
    return f_ser, f_ser.shift(1)


def divergence(price, osc, look=10, prior=30):
    """+1 bullish (lower price low, higher oscillator low), -1 bearish, else 0.
    Deliberately simple: compares the last `look` bars with the `prior` bars before."""
    if len(price) < look + prior:
        return 0
    pr, po = price.iloc[-look:], price.iloc[-(look + prior):-look]
    orc, opr = osc.iloc[-look:], osc.iloc[-(look + prior):-look]
    if pr.min() < po.min() and orc.min() > opr.min():
        return 1
    if pr.max() > po.max() and orc.max() < opr.max():
        return -1
    return 0


def sgn(x, pos, neg):
    return 1 if x > pos else (-1 if x < neg else 0)


def cross_state(fast, slow):
    """(+1 if fast is above slow else -1, sessions since the last cross)."""
    d = np.sign(fast - slow).dropna()
    d = d[d != 0].values
    if len(d) == 0:
        return 0, 0
    ch = np.where(d[1:] != d[:-1])[0]
    days = int(len(d) - 1 - (ch[-1] + 1)) if len(ch) else int(len(d))
    return int(d[-1]), days


# ----------------------------------------------------------------- analysis
def analyze(df, vol=None, bench=None):
    """df: columns Open, High, Low, Close, Volume (daily, ascending).
    vol: optional volume series to use instead (index proxy)."""
    if df is None or len(df) < MIN_BARS:
        return None
    n_bars = len(df)
    full = n_bars >= P["ma_slow"] + 10      # False for recent listings: no 200 DMA yet
    h, l, c = df["High"], df["Low"], df["Close"]
    v = (vol if vol is not None else df["Volume"]).reindex(df.index).fillna(0)

    sma_f, sma_m, sma_s = (c.rolling(P[k]).mean() for k in ("ma_fast", "ma_mid", "ma_slow"))
    st_dir, st_line = supertrend(h, l, c, P["st_len"], P["st_mult"])
    adx_, pdi, mdi = adx(h, l, c, P["adx_len"])
    rsi_ = rsi(c, P["rsi_len"])
    has_vol = v.tail(60).sum() > 0
    mfi_ = mfi(h, l, c, v, P["mfi_len"]) if has_vol else pd.Series(np.nan, index=c.index)
    obv_ = obv(c, v)
    vol_avg = v.rolling(P["vol_len"]).mean()

    bbw = (4 * c.rolling(20).std()) / c.rolling(20).mean()          # Bollinger bandwidth
    squeeze = bool(bbw.iloc[-1] <= bbw.tail(120).quantile(0.10))
    hi52, lo52 = h.tail(252).max(), l.tail(252).min()

    last = lambda s: float(s.iloc[-1])
    close = last(c)
    vol_ratio = float(v.iloc[-1] / vol_avg.iloc[-1]) if has_vol and vol_avg.iloc[-1] > 0 else np.nan

    # ---- grouped scores, each -1..+1
    trend_parts = [
        1 if close > last(sma_m) else -1,
        1 if last(sma_f) > last(sma_m) else -1,
        int(st_dir.iloc[-1]),
        (1 if last(pdi) > last(mdi) else -1) if last(adx_) >= P["adx_min"] else 0,
    ]
    if full:                                  # the two checks that need 200 sessions of history
        trend_parts += [1 if close > last(sma_s) else -1,
                        1 if last(sma_m) > last(sma_s) else -1]
    trend = sum(trend_parts) / len(trend_parts)

    mom_parts = [sgn(last(rsi_), 55, 45)]
    if has_vol:
        mom_parts.append(sgn(last(mfi_), 55, 45))
    mom = sum(mom_parts) / len(mom_parts)

    if has_vol:
        vol_parts = [1 if obv_.iloc[-1] > obv_.rolling(20).mean().iloc[-1] else -1]
        if vol_ratio == vol_ratio and vol_ratio >= 1.2:
            vol_parts.append(1 if c.iloc[-1] > c.iloc[-2] else -1)
        vscore = sum(vol_parts) / len(vol_parts)
    else:
        vscore = 0.0

    score = W_TREND * trend + W_MOM * mom + W_VOL * vscore
    label = "Bullish" if score >= BULL_AT else ("Bearish" if score <= BEAR_AT else "Neutral")

    # ---- timing / early-warning flags
    flips = np.where(st_dir.values != st_dir.values[-1])[0]
    st_days = int(len(st_dir) - 1 - flips[-1]) if len(flips) else int(len(st_dir))
    cross200 = np.sign(c - sma_s).tail(6)
    crossed_200 = 0
    if cross200.nunique() > 1:
        crossed_200 = int(cross200.iloc[-1])  # +1 crossed above, -1 crossed below recently

    try:                                                      # weekly RSI: Friday closes, the latest (possibly partial) week included
        wk = c.resample("W-FRI").last().dropna()
        rsi_w = float(rsi(wk, P["rsi_len"]).iloc[-1]) if len(wk) > P["rsi_len"] * 2 else float("nan")
    except Exception:
        rsi_w = float("nan")
    rsi_div = divergence(c, rsi_)
    mfi_div = divergence(c, mfi_) if has_vol else 0

    # ---- exhaustion checks (feed the Signal). Both sides are computed; the one that matters
    # for this stock is kept: a Bearish stock is checked for a tired DOWN-move (a possible bottom),
    # every other stock for a tired UP-move (a possible top).
    fish_, fish_trig = fisher(h, l, P["fisher_len"])
    fish_state, fish_days = cross_state(fish_, fish_trig)
    fish_peak, fish_low = float(fish_.tail(10).max()), float(fish_.tail(10).min())
    look = rsi_.tail(P["rsi_look"])
    rsi_peak, rsi_low, rsi_now = float(look.max()), float(look.min()), last(rsi_)
    adx_now, adx_prev = last(adx_), float(adx_.iloc[-4])
    adx_txt = f"ADX {adx_now:.0f} and no longer rising" if (adx_now >= P["adx_mature"] and adx_now <= adx_prev) else None

    up_why, dn_why = [], []
    if rsi_peak >= P["rsi_hot"] and rsi_now <= rsi_peak - P["rsi_move"]:
        up_why.append(f"daily RSI rolled over from {rsi_peak:.0f} (now {rsi_now:.0f})")
    if fish_state < 0 and fish_peak >= P["fisher_hi"]:
        up_why.append(f"Fisher turned down after peaking at {fish_peak:.1f}")
    if rsi_low <= P["rsi_cold"] and rsi_now >= rsi_low + P["rsi_move"]:
        dn_why.append(f"daily RSI bounced from {rsi_low:.0f} (now {rsi_now:.0f})")
    if fish_state > 0 and fish_low <= -P["fisher_hi"]:
        dn_why.append(f"Fisher turned up after bottoming at {fish_low:.1f}")
    if adx_txt:                                   # direction-neutral: a mature trend either way
        up_why.append(adx_txt)
        dn_why.append(adx_txt)
    exh_side = "down" if label == "Bearish" else "up"
    exh_why = dn_why if exh_side == "down" else up_why
    # (the RSI/MFI divergence flag is deliberately not counted here: it is too noisy to drive the Signal)

    # ---- moving-average cross state, risk and relative-strength context
    ma2050, ma2050_d = cross_state(sma_f, sma_m)
    ma50200, ma50200_d = cross_state(sma_m, sma_s)
    atr_pct = float(rma(true_range(h, l, c), 14).iloc[-1] / close * 100)
    st_dist = (close - last(st_line)) / close * 100          # +ve: stop below price (uptrend)
    prior = c.iloc[-21:-1]
    breakout = 1 if close > prior.max() else (-1 if close < prior.min() else 0)
    rs63 = None                                              # 3-month return minus Nifty's
    if bench is not None and len(c) > 64:
        b = bench.reindex(c.index).ffill()
        if b.iloc[-1] == b.iloc[-1] and b.iloc[-64] == b.iloc[-64]:
            rs63 = float((c.iloc[-1] / c.iloc[-64] - 1) * 100 - (b.iloc[-1] / b.iloc[-64] - 1) * 100)

    # raw inputs for the Strength rank (ranked across all stocks later, in assign_strength)
    fx_mom = float(c.iloc[-22] / c.iloc[-253] - 1) if len(c) >= 253 else None        # 12-month return skipping the latest month
    fx_ret126 = float(c.iloc[-1] / c.iloc[-127] - 1) if len(c) >= 127 else None      # 6-month return
    fx_lo52 = float(close / lo52 - 1) if len(c) >= 120 else None                     # height above the 52-week low
    fx_vs200 = float(close / last(sma_s) - 1) if last(sma_s) == last(sma_s) else None

    def fx_at(k):
        """The same four Strength inputs as they stood k sessions ago (for the Strength change columns)."""
        cc, ll = c.iloc[:-k], l.iloc[:-k]
        n = len(cc)
        sv = sma_s.iloc[-1 - k] if len(sma_s) > k else float("nan")
        return [float(cc.iloc[-22] / cc.iloc[-253] - 1) if n >= 253 else None,
                float(cc.iloc[-1] / cc.iloc[-127] - 1) if n >= 127 else None,
                float(cc.iloc[-1] / ll.tail(252).min() - 1) if n >= 120 else None,
                float(cc.iloc[-1] / sv - 1) if sv == sv else None]
    fx_hist = {str(k): fx_at(k) for k in STRENGTH_LOOKBACKS}

    # ---- weekly stretch and the recent trading range (feed the Action column)
    ws = wk_up = None
    try:
        wkc = c.resample("W-FRI").last().dropna()
        if len(wkc) >= 40:
            e21 = wkc.ewm(span=21, adjust=False).mean()
            ws = float((wkc.iloc[-1] / e21.iloc[-1] - 1) * 100)                 # % above the weekly 21 EMA
            wk_up = bool(wkc.iloc[-1] > e21.iloc[-1] and e21.iloc[-1] > e21.iloc[-5])
    except Exception:
        pass
    rhi15, rlo15 = float(h.tail(15).max()), float(l.tail(15).min())
    hi15_prior = float(h.iloc[-16:-1].max()) if len(h) > 16 else rhi15           # the 15 sessions before today
    atr_abs = float(rma(true_range(h, l, c), 14).iloc[-1])

    r = lambda x, d=2: None if x != x else round(float(x), d)
    return {
        "ws": None if ws is None else r(ws, 1), "wk_up": wk_up, "ds20": r((close / last(sma_f) - 1) * 100, 1),
        "rhi15": r(rhi15), "rlo15": r(rlo15), "hi15_prior": r(hi15_prior), "rng15": r((rhi15 - rlo15) / close * 100, 1),
        "atr_abs": r(atr_abs),
        "fx_mom": fx_mom, "fx_ret126": fx_ret126, "fx_lo52": fx_lo52, "fx_vs200": fx_vs200, "fx_hist": fx_hist,
        "close": r(close), "chg1d": r((close / last(c.shift(1)) - 1) * 100),
        "label": label, "score": r(score, 2),
        "trend": r(trend), "mom": r(mom), "volscore": r(vscore),
        "st_dir": int(st_dir.iloc[-1]), "st_days": st_days, "st_line": r(last(st_line)),
        "adx": r(last(adx_), 1), "pdi": r(last(pdi), 1), "mdi": r(last(mdi), 1),
        "rsi": r(last(rsi_), 1), "mfi": r(last(mfi_), 1), "rsi_w": r(rsi_w, 1),
        "vol_ratio": r(vol_ratio),
        "sma20": r(last(sma_f)), "sma50": r(last(sma_m)), "sma200": r(last(sma_s)),
        "vs200": r((close / last(sma_s) - 1) * 100, 1),
        "from_hi52": r((close / hi52 - 1) * 100, 1),
        "from_lo52": r((close / lo52 - 1) * 100, 1),
        "squeeze": squeeze, "rsi_div": rsi_div, "mfi_div": mfi_div,
        "crossed_200": crossed_200, "bars": n_bars, "short_history": not full,
        "fisher": r(last(fish_)), "fisher_dir": fish_state, "fisher_days": fish_days,
        "fisher_peak": r(fish_peak, 1), "rsi_peak": r(rsi_peak, 0),
        "exh": len(exh_why), "exh_why": exh_why, "exh_side": exh_side,
        "ma_20_50": ma2050, "ma_20_50_days": ma2050_d,
        "ma_50_200": ma50200, "ma_50_200_days": ma50200_d,
        "atr_pct": r(atr_pct), "st_dist": r(st_dist, 1), "breakout": breakout,
        "low10": r(float(l.tail(10).min())), "low20": r(float(l.tail(20).min())), "hh22": r(float(h.tail(22).max())),   # for the stop ideas in Position size
        "rs63": None if rs63 is None else r(rs63, 1),
        "spark": [round(float(x), 2) for x in c.tail(60)],
    }


def breadth(rows):
    n = len(rows)
    if n == 0:
        return {}
    pct = lambda f: round(100 * sum(1 for x in rows if f(x)) / n, 1)
    return {
        "n": n,
        "above50": pct(lambda x: x["close"] > x["sma50"]),
        "above200": pct(lambda x: x["sma200"] is not None and x["close"] > x["sma200"]),
        "st_up": pct(lambda x: x["st_dir"] == 1),
        "adx_trending": pct(lambda x: (x["adx"] or 0) >= P["adx_min"]),
        "bullish": sum(1 for x in rows if x["label"] == "Bullish"),
        "neutral": sum(1 for x in rows if x["label"] == "Neutral"),
        "bearish": sum(1 for x in rows if x["label"] == "Bearish"),
    }


# -------------------------------------------------------------------- data
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))     # India has no DST, so a fixed offset is safe
DAILY_FINAL = dt.time(15, 45)    # after this (IST) a daily candle is treated as final
SESSION_END = dt.time(15, 30)


def now_ist():
    return dt.datetime.now(IST)


def drop_incomplete_daily(d):
    """During market hours Yahoo returns today's half-finished candle. Drop it so that every
    indicator is computed on completed sessions only."""
    if len(d) < 2:
        return d
    n = now_ist()
    if d.index[-1].date() == n.date() and n.time() < DAILY_FINAL:
        return d.iloc[:-1]
    return d


def expected_last_session(n):
    """Most recent weekday whose daily candle should be final by time n (holidays not known)."""
    d = n.date()
    if n.weekday() < 5 and n.time() >= DAILY_FINAL:
        return d
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def fetch_prices(tickers, period="2y"):
    """Daily OHLCV per ticker via Yahoo Finance. Swap this function to use Dhan."""
    import yfinance as yf
    raw = yf.download(tickers, period=period, interval="1d", group_by="ticker",
                      auto_adjust=True, progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            d = drop_incomplete_daily(d)
            if len(d):
                out[t] = d
        except KeyError:
            pass
    return out


# ------------------------------------------------------------ market context
HISTORY_FILE = "history.json"       # grows daily: PCR and FII/DII flows (NSE gives only "today")
NSE_HOME = "https://www.nseindia.com"
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOME + "/option-chain",
}


def vix_stats(df):
    if df is None or len(df) < 30:
        return None
    c = df["Close"]
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    pct_rank = float((c.tail(252) < last).mean() * 100)
    # regime bands are rules of thumb, not statistics
    regime = "Low" if last < 13 else ("Normal" if last < 18 else ("Elevated" if last < 24 else "High"))
    return {
        "value": round(last, 2), "chg1d": round((last / prev - 1) * 100, 1),
        "sma20": round(float(c.tail(20).mean()), 2), "pct_rank_1y": round(pct_rank),
        "regime": regime, "spark": [round(float(x), 2) for x in c.tail(60)],
    }


def nse_session():
    import requests
    s = requests.Session()
    s.headers.update(NSE_HEADERS)
    s.get(NSE_HOME, timeout=15)          # sets the cookies NSE's API insists on
    return s


def _oi_summary(rows, spot):
    call_oi, put_oi, iv_by = {}, {}, {}
    call_chg = put_chg = 0.0
    for d in rows:
        k = float(d["strikePrice"])
        ce, pe = d.get("CE"), d.get("PE")
        if ce:
            call_oi[k] = float(ce.get("openInterest") or 0)
            call_chg += float(ce.get("changeinOpenInterest") or 0)
        if pe:
            put_oi[k] = float(pe.get("openInterest") or 0)
            put_chg += float(pe.get("changeinOpenInterest") or 0)
        ivs = [float(x.get("impliedVolatility") or 0) for x in (ce, pe) if x]
        ivs = [v for v in ivs if v > 0]
        if ivs:
            iv_by[k] = sum(ivs) / len(ivs)
    tc, tp = sum(call_oi.values()), sum(put_oi.values())
    strikes = sorted(set(call_oi) | set(put_oi))
    pain = {K: sum(call_oi.get(s, 0) * max(K - s, 0) + put_oi.get(s, 0) * max(s - K, 0)
                   for s in strikes) for K in strikes}
    above = {k: v for k, v in call_oi.items() if k >= spot}
    below = {k: v for k, v in put_oi.items() if k <= spot}
    atm = min(iv_by, key=lambda k: abs(k - spot)) if iv_by else None
    return {
        "pcr": tp / tc if tc else None,
        "max_pain": min(pain, key=pain.get) if pain else None,
        "resistance": max(above, key=above.get) if above else None,   # biggest call OI at/above spot
        "support": max(below, key=below.get) if below else None,      # biggest put OI at/below spot
        "call_chg": call_chg, "put_chg": put_chg,
        "atm_iv": iv_by.get(atm) if atm is not None else None,
    }


def _nse_json(s, url):
    r = s.get(url, timeout=20)
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f"HTTP {r.status_code}, not JSON, body starts {r.text[:100]!r}")


def _chain_v3(s):
    """Newer NSE endpoints: one call for the expiry list, then one per expiry (nearest three)."""
    info = _nse_json(s, NSE_HOME + "/api/option-chain-contract-info?symbol=NIFTY")
    expiries = info["expiryDates"]
    rows, spot = [], None
    for exp in expiries[:3]:
        rec = _nse_json(s, f"{NSE_HOME}/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry={exp}")["records"]
        spot = float(rec["underlyingValue"])
        rows += [dict(d, expiryDate=exp) for d in rec["data"]]
    if not rows:
        raise RuntimeError("no rows returned")
    return spot, rows, expiries


def _chain_legacy(s):
    rec = _nse_json(s, NSE_HOME + "/api/option-chain-indices?symbol=NIFTY")["records"]
    if not rec.get("data"):
        raise RuntimeError("no rows returned")
    return float(rec["underlyingValue"]), rec["data"], rec["expiryDates"]


def _load_chain(s):
    s.get(NSE_HOME + "/option-chain", timeout=15)      # extra cookie warm-up, like the website does
    errs = []
    for name, fn in (("v3", _chain_v3), ("legacy", _chain_legacy)):
        try:
            return fn(s)
        except Exception as e:
            errs.append(f"{name} endpoint: {e}")
    raise RuntimeError(" | ".join(errs))


def _straddle(rows, spot, expiry):
    """ATM straddle of the nearest expiry: last price of the call plus the put at the strike closest to spot.
    Returns (strike, straddle, days to expiry) or None. The straddle is the market's own price for 'how far can it move by expiry'."""
    best = None
    for d in rows:
        ce, pe = d.get("CE"), d.get("PE")
        if not ce or not pe:
            continue
        a, b = float(ce.get("lastPrice") or 0), float(pe.get("lastPrice") or 0)
        if a <= 0 or b <= 0:
            continue
        k = float(d["strikePrice"])
        if best is None or abs(k - spot) < abs(best[0] - spot):
            best = (k, a + b)
    if not best:
        return None
    try:
        dte = (dt.datetime.strptime(expiry, "%d-%b-%Y").date() - now_ist().date()).days
    except ValueError:
        dte = None
    return best[0], best[1], dte


def fetch_option_summary(s):
    spot, data, expiries = _load_chain(s)
    near = expiries[0]
    n = _oi_summary([d for d in data if d["expiryDate"] == near], spot)
    st = _straddle([d for d in data if d["expiryDate"] == near], spot, near)
    a = _oi_summary(data, spot)
    pcr = n["pcr"]
    bias = None if pcr is None else ("Put-heavy" if pcr >= 1.2 else ("Call-heavy" if pcr <= 0.8 else "Balanced"))
    rnd = lambda x, d=2: None if x is None else round(x, d)
    return {
        "expiry": near, "spot": round(spot, 1),
        "pcr_near": rnd(pcr), "pcr_all": rnd(a["pcr"]), "bias": bias,
        "max_pain": n["max_pain"], "support": n["support"], "resistance": n["resistance"],
        "call_oi_chg_lakh": round(n["call_chg"] / 1e5, 1), "put_oi_chg_lakh": round(n["put_chg"] / 1e5, 1),
        "atm_iv": rnd(n["atm_iv"], 1), "expiries": list(expiries[:3]),
        "straddle": None if not st else {"strike": st[0], "price": round(st[1], 1), "dte": st[2],
                                         "pct": round(st[1] / spot * 100, 2), "low": round(spot - st[1]), "high": round(spot + st[1]),
                                         "iv_pts": None if not (n["atm_iv"] and st[2] is not None and st[2] >= 0) else round(spot * n["atm_iv"] / 100 * math.sqrt(max(st[2], 1) / 365))},
    }


def fetch_fii_dii(s):
    j = s.get(NSE_HOME + "/api/fiidiiTradeReact", timeout=20).json()
    out = {}
    for x in j:
        key = "fii" if "FII" in str(x["category"]).upper() else "dii"
        out[key] = float(str(x["netValue"]).replace(",", ""))
        out["date"] = dt.datetime.strptime(x["date"], "%d-%b-%Y").strftime("%Y-%m-%d")
    if "fii" not in out or "dii" not in out:
        raise ValueError("unexpected FII/DII payload")
    return out


FII_FUT_URL = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{}.csv"


def parse_participant_oi(text):
    """FII row of NSE's participant-wise open interest file -> {'long','short'} for index futures, or None."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(text)))
    for i, row in enumerate(rows):
        if row and row[0].strip().lower().startswith("client type"):
            head = [c.strip().lower() for c in row]
            try:
                il, is_ = head.index("future index long"), head.index("future index short")
            except ValueError:
                return None
            for r in rows[i + 1:]:
                if r and r[0].strip().upper() == "FII":
                    num = lambda x: float(str(x).replace(",", "").strip())
                    return {"long": num(r[il]), "short": num(r[is_])}
    return None


def fetch_fii_fut(s):
    """Latest FII index-futures long and short contracts. NSE publishes one small CSV a day (after the close). Tries the last few weekdays."""
    d = now_ist().date()
    last_err = None
    for _ in range(8):
        if d.weekday() < 5:
            try:
                r = s.get(FII_FUT_URL.format(d.strftime("%d%m%Y")), timeout=20)
                if r.status_code == 200:
                    v = parse_participant_oi(r.text)
                    if v:
                        v["date"] = d.strftime("%Y-%m-%d")
                        return v
                last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = str(e)
        d -= dt.timedelta(days=1)
    raise RuntimeError(f"participant OI file not found ({last_err})")


def fut_summary(hist):
    days = sorted(k for k, v in hist.items() if "fut_long" in v)
    if not days:
        return None
    g = lambda d: (hist[d]["fut_long"], hist[d]["fut_short"])
    lo, sh = g(days[-1])
    net = lambda d: g(d)[0] - g(d)[1]
    return {"date": days[-1], "long": round(lo), "short": round(sh), "pct_long": round(100 * lo / (lo + sh), 1) if lo + sh else None,
            "net": round(net(days[-1])), "net_chg": round(net(days[-1]) - net(days[-2])) if len(days) > 1 else None,
            "n_days": len(days), "recent": [{"d": d, "net": round(net(d)), "pct": round(100 * g(d)[0] / (g(d)[0] + g(d)[1]), 1)} for d in days[-10:]]}


def realized_vol(close, n):
    """Annualised close-to-close volatility in %, over the last n sessions."""
    if close is None or len(close) < n + 1:
        return None
    r = np.log(close.astype(float)).diff().dropna().tail(n)
    return float(r.std(ddof=1) * math.sqrt(252) * 100)


def vrp_stats(vix, nifty_close):
    """Implied (India VIX) minus realised volatility of Nifty: the variance risk premium. Positive: options are priced above what the index has been moving."""
    if not vix:
        return None
    rv20, rv10 = realized_vol(nifty_close, 20), realized_vol(nifty_close, 10)
    if rv20 is None:
        return None
    sp = vix["value"] - rv20
    view = ("Implied well above realised: option premiums are rich" if sp >= 4 else
            "Implied above realised: premiums slightly rich" if sp >= 1 else
            "About fair: implied and realised are close" if sp > -1 else
            "Realised above implied: the market is moving more than options price in")
    return {"rv20": round(rv20, 1), "rv10": None if rv10 is None else round(rv10, 1), "spread": round(sp, 1), "view": view}


def load_history():
    try:
        with open(HISTORY_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def update_history(hist, opts, flows, asof, fut=None):
    if opts and asof:
        e = hist.setdefault(asof, {})
        for k in ("pcr_near", "pcr_all", "max_pain"):
            e[k] = opts[k]
    if flows:
        e = hist.setdefault(flows["date"], {})
        e["fii"], e["dii"] = flows["fii"], flows["dii"]
    if fut:
        e = hist.setdefault(fut["date"], {})
        e["fut_long"], e["fut_short"] = fut["long"], fut["short"]
    for k in sorted(hist)[:-400]:
        del hist[k]


def flow_summary(hist):
    days = sorted(k for k, v in hist.items() if "fii" in v and "dii" in v)
    if not days:
        return None
    tot = lambda key, n: round(sum(hist[d][key] for d in days[-n:]))
    return {
        "date": days[-1], "fii": round(hist[days[-1]]["fii"]), "dii": round(hist[days[-1]]["dii"]),
        "fii_5d": tot("fii", 5), "dii_5d": tot("dii", 5),
        "fii_20d": tot("fii", 20), "dii_20d": tot("dii", 20),
        "n_days": len(days),
        "recent": [{"d": d, "fii": round(hist[d]["fii"]), "dii": round(hist[d]["dii"])} for d in days[-10:]],
    }


def build_market(data, asof):
    errors, opts, flows, fut = [], None, None, None
    vix = vix_stats(data.get(VIX_TICKER))
    nd = data.get(INDEX_TICKER)
    vrp = vrp_stats(vix, nd["Close"] if nd is not None else None)
    if vix is None:
        errors.append("India VIX unavailable")
    try:
        s = nse_session()
    except Exception as e:
        s = None
        errors.append(f"NSE connection failed: {e}")
    if s:
        try:
            opts = fetch_option_summary(s)
        except Exception as e:
            errors.append(f"Option chain failed: {e}")
        try:
            flows = fetch_fii_dii(s)
        except Exception as e:
            errors.append(f"FII/DII failed: {e}")
        try:
            fut = fetch_fii_fut(s)
        except Exception as e:
            errors.append(f"FII index futures failed: {e}")
    hist = load_history()
    update_history(hist, opts, flows, asof, fut)
    with open(HISTORY_FILE, "w") as f:
        json.dump(hist, f, separators=(",", ":"))
    pdays = sorted(k for k, v in hist.items() if "pcr_near" in v)[-30:]
    return {
        "vix": vix, "vrp": vrp, "options": opts, "flows": flow_summary(hist), "fii_fut": fut_summary(hist),
        "pcr_hist": [{"d": d, "pcr": hist[d]["pcr_near"]} for d in pdays],
        "errors": errors,
    }


# ------------------------------------------- heavyweights and Bank Nifty alignment, event calendar
HEAVY_N = 8                                   # how many of the largest stocks (by market cap) count as the heavyweights
HEAVY_FALLBACK = {"nifty50": ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARL", "ITC", "LT"], "next50": []}   # used only when market caps are missing
EVENTS_FILE = "events.json"                   # your own dates: [{"date": "2027-02-05", "text": "RBI policy decision"}]
EVENT_WINDOW_DAYS = 45


def build_alignment(universes, fund, data):
    """Are the largest stocks and Bank Nifty on the same side as the index? Fills u['align'] for each universe."""
    bank = analyze(data.get(BANK_TICKER)) if data.get(BANK_TICKER) is not None else None
    for key, u in universes.items():
        by = {r["symbol"]: r for r in u["stocks"]}
        caps = sorted(((fund.get(sym) or {}).get("mcap") or 0, sym) for sym in by)
        heavy = [sym for c, sym in reversed(caps) if c > 0][:HEAVY_N]
        src = "largest by market cap"
        if len(heavy) < HEAVY_N // 2:
            heavy, src = [x for x in HEAVY_FALLBACK.get(key, []) if x in by], "fixed list (market caps unavailable)"
        hv = [{"s": x, "label": by[x]["label"], "chg": by[x]["chg1d"], "a50": bool(by[x]["close"] > by[x]["sma50"])} for x in heavy]
        nb = sum(1 for x in hv if x["label"] == "Bullish")
        idx = u.get("index")
        il = idx["label"] if idx else None
        bl = bank["label"] if bank else None
        share = nb / len(hv) if hv else None
        if il is None:
            verdict = None
        elif il == "Bullish" and (share is None or share >= 0.6) and bl in (None, "Bullish"):
            verdict = "Aligned bullish: the index, the heavyweights and Bank Nifty agree"
        elif il == "Bullish":
            verdict = "Narrow strength: the index is Bullish but " + ("the heavyweights" if share is not None and share < 0.6 else "Bank Nifty") + " do not confirm it"
        elif il == "Bearish" and (share is None or share <= 0.4) and bl in (None, "Bearish"):
            verdict = "Aligned bearish: the index, the heavyweights and Bank Nifty agree"
        elif il == "Bearish" and share is not None and share >= 0.6:
            verdict = "Heavyweights are stronger than the index: a base may be forming"
        else:
            verdict = "Mixed: no clear lead from the heavyweights or Bank Nifty"
        u["align"] = {"heavy": hv, "heavy_src": src, "n_bull": nb, "index_label": il, "verdict": verdict,
                      "bank": None if not bank else {"label": bl, "chg1d": bank["chg1d"], "above50": bool(bank["close"] > bank["sma50"]), "rsi": bank["rsi"]}}


def build_events(opts, fund, universes, today):
    """Soonest-first list of dates that can move the index: Nifty expiries, results of the heavyweights, and your own events.json."""
    ev = []
    for e in ((opts or {}).get("expiries") or [])[:2]:
        try:
            d = dt.datetime.strptime(e, "%d-%b-%Y").date()
            ev.append((d, "Nifty option expiry", "expiry"))
        except ValueError:
            pass
    heavy = {x["s"] for u in universes.values() for x in (u.get("align") or {}).get("heavy", [])}
    res = {}
    for sym in sorted(heavy):
        v = (fund.get(sym) or {}).get("next_results")
        if v:
            try:
                res.setdefault(dt.date.fromisoformat(v), []).append(sym)
            except ValueError:
                pass
    for d, syms in res.items():                       # one line per date, so a results season does not push out the macro dates
        ev.append((d, "Results: " + ", ".join(syms) + " (Yahoo date: check)", "results"))
    for x in (_load_json(EVENTS_FILE) or []):
        try:
            ev.append((dt.date.fromisoformat(x["date"]), str(x["text"]), "macro"))
        except Exception:
            pass
    out = [{"date": d.isoformat(), "days": (d - today).days, "text": t, "kind": k} for d, t, k in sorted(ev) if 0 <= (d - today).days <= EVENT_WINDOW_DAYS]
    return out[:10]


# ------------------------------------------------------------- hourly (1H)
H = dict(
    ema_fast=20, ema_slow=50,        # hourly EMAs
    st_len=10, st_mult=3.0,          # hourly supertrend
    adx_len=14, rsi_len=14, mfi_len=14,
    fresh=6,                         # a supertrend flip within this many bars (about one session) is "fresh"
    pull_rsi=50,                     # "Pullback": hourly RSI below this while price is under the 1H 20 EMA
    hot_rsi=72,                      # "Extended": hourly RSI at or above this
    min_bars=120,                    # fewer hourly bars than this: the stock is left out of the tab
)
M15 = dict(
    ema_fast=20, ema_slow=50, st_len=10, st_mult=3.0,
    adx_len=14, rsi_len=14, mfi_len=14,
    fresh=8,                         # a flip within this many 15-minute bars (about two hours) is "fresh"
    pull_rsi=50, hot_rsi=75,
    min_bars=200,
)
M15_PERIOD = "30d"                   # Yahoo keeps only about 60 days of 15-minute bars
HOURLY_PERIOD = "6mo"                # Yahoo allows hourly history for the last 730 days


def drop_incomplete_hourly(d):
    """Keep only completed hourly bars (in IST). A bar is complete once its hour has ended; the
    last bar of the session ends at 15:30, not an hour after it starts."""
    if not len(d):
        return d
    d = d.copy()
    d.index = d.index.tz_localize(IST) if d.index.tz is None else d.index.tz_convert(IST)
    n = now_ist()
    keep = []
    for s in d.index.to_pydatetime():
        end = min(s + dt.timedelta(hours=1), s.replace(hour=15, minute=30, second=0, microsecond=0))
        keep.append(end <= n)
    return d[np.array(keep, dtype=bool)]


def drop_incomplete_intraday(d, minutes):
    """Completed bars only (IST). A bar is complete once its interval has ended; the last bar of the session ends at 15:30."""
    if not len(d):
        return d
    d = d.copy()
    d.index = d.index.tz_localize(IST) if d.index.tz is None else d.index.tz_convert(IST)
    n = now_ist()
    keep = [min(s + dt.timedelta(minutes=minutes), s.replace(hour=15, minute=30, second=0, microsecond=0)) <= n
            for s in d.index.to_pydatetime()]
    return d[np.array(keep, dtype=bool)]


def fetch_m15(tickers, period=M15_PERIOD, batch=40):
    """15-minute OHLCV per ticker via Yahoo Finance, fetched in batches. Returns {ticker: DataFrame}."""
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(part, period=period, interval="15m", group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception:
                time.sleep(2)
        if raw is None:
            continue
        for t in part:
            try:
                d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            except KeyError:
                continue
            d = drop_incomplete_intraday(d, 15)
            if len(d):
                out[t] = d
    return out


def fetch_hourly(tickers, period=HOURLY_PERIOD):
    """1-hour OHLCV per ticker via Yahoo Finance. Swap this function to use Dhan's intraday API
    (60-minute candles) later; it only has to return {ticker: DataFrame} like fetch_prices()."""
    import yfinance as yf
    raw = yf.download(tickers, period=period, interval="1h", group_by="ticker",
                      auto_adjust=True, progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        except KeyError:
            continue
        d = drop_incomplete_hourly(d)
        if len(d):
            out[t] = d
    return out


def analyze_hourly(df, p=None):
    """Trend state, momentum and distance from the EMAs for one instrument. p = parameter set: H for hourly bars, M15 for 15-minute bars."""
    p = p or H
    if df is None or len(df) < p["min_bars"]:
        return None
    h, l, c = df["High"], df["Low"], df["Close"]
    v = df["Volume"].fillna(0)
    ema_f = c.ewm(span=p["ema_fast"], adjust=False).mean()
    ema_s = c.ewm(span=p["ema_slow"], adjust=False).mean()
    st_dir, _ = supertrend(h, l, c, p["st_len"], p["st_mult"])
    adx_, pdi, mdi = adx(h, l, c, p["adx_len"])
    rsi_ = rsi(c, p["rsi_len"])
    has_vol = v.tail(60).sum() > 0
    mfi_ = mfi(h, l, c, v, p["mfi_len"]) if has_vol else pd.Series(np.nan, index=c.index)

    close, d = float(c.iloc[-1]), int(st_dir.iloc[-1])
    flips = np.where(st_dir.values != d)[0]
    st_bars = int(len(st_dir) - 1 - flips[-1]) if len(flips) else int(len(st_dir))
    f, s = float(ema_f.iloc[-1]), float(ema_s.iloc[-1])
    state = "Up" if (d > 0 and close > s) else ("Down" if (d < 0 and close < s) else "Mixed")
    r = lambda x, n=2: None if x != x else round(float(x), n)
    return {
        "close": r(close), "state": state, "st_dir": d, "st_bars": st_bars,
        "ema20": r(f), "ema50": r(s),
        "dist_ema20": r((close / f - 1) * 100), "dist_ema50": r((close / s - 1) * 100),
        "rsi": r(rsi_.iloc[-1], 1), "mfi": r(mfi_.iloc[-1], 1), "adx": r(adx_.iloc[-1], 1),
        "atr_pct": r(rma(true_range(h, l, c), 14).iloc[-1] / close * 100),
        "spark": [round(float(x), 2) for x in c.tail(60)],
    }


def classify_setup(daily_label, hr, p=None):
    """Combine the daily trend label with the hourly state into one plain-language setup.
    The rules are deliberately simple and live here so they are easy to change."""
    p = p or H
    up = hr["st_dir"] > 0
    fresh = hr["st_bars"] <= p["fresh"]
    rsi_h = hr["rsi"] if hr["rsi"] is not None else 50
    if daily_label == "Bullish":
        if up and fresh:
            return "Re-entry trigger"        # hourly turned up inside a daily uptrend
        if not up and fresh:
            return "Early warning"           # hourly just turned down inside a daily uptrend
        if up and rsi_h >= p["hot_rsi"]:
            return "Extended"
        if up and hr["dist_ema20"] < 0 and rsi_h < p["pull_rsi"]:
            return "Pullback"                # dip inside an uptrend, hourly trend still up
        if up:
            return "Trend intact"
        return "Hourly weak"                 # hourly trend has been down for a while
    if daily_label == "Bearish":
        return "Bounce in downtrend" if (up and fresh) else "Downtrend: avoid"
    return "No daily trend"


M15_FIELDS = ["state", "st_dir", "st_bars", "dist_ema20", "dist_ema50", "rsi", "mfi", "adx", "atr_pct"]


def _arrow(x):
    return 1 if x == "Up" or x == "Bullish" else (-1 if x == "Down" or x == "Bearish" else 0)


def add_m15(out, tickers_by_row):
    """Add 15-minute columns to each hourly row plus a three-timeframe alignment (daily, 1-hour, 15-minute).
    Everything here is optional: any failure leaves the hourly block exactly as it was."""
    md = fetch_m15(sorted({t for t in tickers_by_row.values() if t}))
    if not md:
        raise RuntimeError("no 15-minute data returned")
    _RADAR_CACHE["m15"] = md
    got = 0
    for r in out["stocks"]:
        m = analyze_hourly(md.get(tickers_by_row.get(r["symbol"])), M15)
        if not m:
            continue
        got += 1
        for k in M15_FIELDS:
            r["m_" + k] = m[k]
        r["m_setup"] = classify_setup(r["daily_label"], m, M15)
        r["align"] = _arrow(r["daily_label"]) + _arrow(r["state"]) + _arrow(m["state"])
    for key, ih in out["indices"].items():
        m = analyze_hourly(md.get(tickers_by_row.get("idx:" + key)), M15)
        if m:
            for k in M15_FIELDS:
                ih["m_" + k] = m[k]
            ih["m_setup"] = classify_setup(ih["daily_label"], m, M15)
            ih["align"] = _arrow(ih["daily_label"]) + _arrow(ih["state"]) + _arrow(m["state"])
    if got < 0.5 * len(out["stocks"]):
        raise RuntimeError(f"only {got} of {len(out['stocks'])} stocks had 15-minute data")
    last = max(d.index[-1] for d in md.values())
    out["m15"] = {"last_bar": last.strftime("%Y-%m-%d %H:%M"), "params": M15, "stocks": got}


SIGNALS = ["BUY", "WATCH", "HOLD", "WAIT", "REDUCE", "AVOID"]


def decide_signal(d, hr):
    """One plain-language signal per stock, plus the reason.
    d = the stock's daily analysis, hr = its hourly analysis (with 'setup').
    Where the timeframes disagree, the daily 'maturity' checks win: an hourly re-entry inside
    an exhausted daily move is not treated as a buy. Thresholds live in P and H at the top."""
    label, setup, exh = d["label"], hr["setup"], d["exh"]
    mature = "; ".join(d["exh_why"])
    hourly_down = setup in ("Early warning", "Hourly weak")
    if label == "Bearish":
        # d["exh"] counts signs that the DOWN-move is tired (a possible bottom). There is no
        # sell or short signal: the bearish side only ever moves AVOID -> WATCH -> BUY (early).
        if exh >= 2:
            turned = hr["state"] == "Up" and d["close"] > d["sma20"]
            if turned:
                return "BUY", (f"Early reversal entry, against the daily Bearish trend (higher risk). The down-move "
                               f"looks exhausted ({mature}), the hourly trend is up and price is back above the daily 20 DMA")
            return "WATCH", (f"Daily Bearish, but the down-move looks exhausted ({mature}). A base may be forming. "
                             f"Wait for the hourly trend to turn up and price to get back above the daily 20 DMA before buying")
        note = f" (one sign the down-move is tiring: {mature})" if exh == 1 else ""
        return "AVOID", f"Daily trend is Bearish{note}"
    if label != "Bullish":
        return "WAIT", "No clear daily trend"
    if exh >= 2:
        if hourly_down:
            return "REDUCE", f"Daily up-move looks exhausted ({mature}) and the hourly trend is turning down"
        return "WAIT", (f"Daily up-move looks mature ({mature}). Hourly says: {setup}. "
                        f"Avoid a fresh entry; if you hold, consider tightening the stop")
    if hourly_down:
        return "WAIT", f"Daily Bullish, but the hourly trend is down ({setup}). Wait for the hourly to turn up"
    if exh == 0 and setup == "Re-entry trigger":
        return "BUY", "Daily Bullish with no exhaustion flags; hourly supertrend just turned up"
    if exh == 0 and setup == "Pullback":
        return "WATCH", "Daily Bullish with no exhaustion flags; dip forming on the hourly. Wait for the hourly to turn up"
    note = f" One exhaustion flag: {mature}." if exh == 1 else ""
    return "HOLD", f"Daily Bullish, hourly {setup}. No fresh entry signal.{note}"


# ------------------------------------------------------------ Strength rank and the Signal
# The Signal is driven by a Strength rank (0 to 100), because that is what the backtest supported:
#   12-1 month return, 6-month return, height above the 52-week low, and price vs the 200 DMA, each turned into a
#   percentile among the 100 stocks, averaged, and ranked again. The earlier exhaustion-based logic did NOT hold up
#   (see the Backtest section of the guide) and stays available as SIGNAL_MODEL = "legacy".
SIGNAL_MODEL = "strength"        # "strength" (default) or "legacy" (the earlier exhaustion + hourly rules)
STRENGTH_COLS = ["fx_mom", "fx_ret126", "fx_lo52", "fx_vs200"]
STRENGTH_LOOKBACKS = (10, 20)     # sessions back for the Strength change columns
STRENGTH_MIN_STOCKS = 20         # a factor is ranked only if at least this many stocks have it


def assign_strength(universes):
    """Add r["strength"] (0..100, or None) to every stock row. Ranks are taken across BOTH universes together,
    exactly as the backtest does (backtest.py checks that the two agree)."""
    rows = [r for u in universes.values() for r in u["stocks"]]
    df = pd.DataFrame([{c: r.get(c) for c in STRENGTH_COLS} for r in rows], dtype=float)
    ranks = pd.DataFrame({c: (df[c].rank(pct=True) if df[c].notna().sum() >= STRENGTH_MIN_STOCKS else np.nan) for c in STRENGTH_COLS})
    comp = ranks.mean(axis=1, skipna=False)
    comp = comp.rank(pct=True).where(comp.notna())
    for r, v in zip(rows, comp):
        r["strength"] = None if v != v else int(math.floor(v * 100 + 1e-9))
    # the same ranking as it stood 10 and 20 sessions ago, so the change in Strength can be shown
    for k in STRENGTH_LOOKBACKS:
        dk = pd.DataFrame([dict(zip(STRENGTH_COLS, (r.get("fx_hist") or {}).get(str(k)) or [None] * 4)) for r in rows], dtype=float)
        rk = pd.DataFrame({c: (dk[c].rank(pct=True) if dk[c].notna().sum() >= STRENGTH_MIN_STOCKS else np.nan) for c in STRENGTH_COLS})
        ck = rk.mean(axis=1, skipna=False)
        ck = ck.rank(pct=True).where(ck.notna())
        for r, v in zip(rows, ck):
            old = None if v != v else int(math.floor(v * 100 + 1e-9))
            r[f"str_d{k}"] = (r["strength"] - old) if (old is not None and r.get("strength") is not None) else None
    for r in rows:
        r.pop("fx_hist", None)


def decide_strength(d, hr=None):
    """BUY = top fifth by Strength, HOLD = second fifth, WAIT = the middle, AVOID = bottom fifth.
    Hourly data only adds a timing note: the backtest found no reliable timing edge in it."""
    s = d.get("strength")
    if s is None:
        return "WAIT", "Not enough price history to rank this stock (needs about a year of daily data)"
    t = f" Hourly timing: {hr['setup']}." if hr else ""
    if s >= 80:
        return "BUY", f"Strength {s}/100: top fifth of the 100 stocks on 6 to 12 month momentum, height above the 52-week low and position vs the 200 DMA.{t}"
    if s >= 60:
        return "HOLD", f"Strength {s}/100: second fifth. Stronger than most, but not a standout entry.{t}"
    if s >= 20:
        return "WAIT", f"Strength {s}/100: middle of the pack, no edge either way.{t}"
    return "AVOID", f"Strength {s}/100: bottom fifth of the 100 stocks.{t}"


def decide(d, hr=None):
    return decide_signal(d, hr) if SIGNAL_MODEL == "legacy" else decide_strength(d, hr)


REGIME_VS200_MAX = 40          # % above the 200 DMA that counts as stretched (Regime 2)
REGIMES = {1: ("Breakout", "New money", "2 x ATR below entry; switch to the Chandelier trail once up 1-2 ATR", "atr"),
           2: ("Extended", "Manage holdings", "10-day low or 2 x ATR; smaller position, consider partial profits", "low10"),
           3: ("Base / pullback", "Watchlist", "20-day low or 50 DMA, whichever is closer; wait for a breakout before buying", "low20")}


def regime_of(r):
    """Returns (regime, why, warnings). warnings = number of warning signs for Regime 2, else None. Regime is 1, 2, 3 or None; checked in this order: 2, 1, 3 (first match wins).
    2 Extended: BUY/HOLD with a warning sign.  1 Breakout: BUY, at highs, trending, volume, strong RS, few warnings.
    3 Base / pullback: not Bearish and not AVOID, and either not trending, Neutral, or a dip inside an uptrend.
    why lists the condition(s) that put the stock there, so the thresholds can be tuned."""
    sig, lab = r.get("signal"), r.get("label")
    g = lambda k, d=None: r.get(k) if r.get(k) is not None else d
    if sig in ("BUY", "HOLD"):
        w = []
        if g("rsi_div", 0) < 0: w.append("bear RSI div")
        if g("mfi_div", 0) < 0: w.append("bear MFI div")
        if g("exh", 0) >= 2: w.append(f"Exh {g('exh')}")
        if g("vs200", 0) > REGIME_VS200_MAX: w.append(f"{g('vs200'):.0f}% above 200 DMA")
        if g("rsi", 0) >= 70: w.append(f"RSI {g('rsi'):.0f}")
        if w:
            return 2, ", ".join(w), len(w)
    if (sig == "BUY" and (g("breakout", 0) > 0 or g("from_hi52", -99) >= -3) and g("exh", 0) <= 1 and g("adx", 0) >= 25
            and g("vol_ratio", 0) >= 1.0 and g("rs_rank", 0) >= 80):
        return 1, ("20-day breakout" if g("breakout", 0) > 0 else f"{g('from_hi52'):.1f}% from 52w high") + f", ADX {g('adx'):.0f}, RS {g('rs_rank')}", None
    if lab != "Bearish" and sig != "AVOID" and sig is not None:
        dip = (-20 <= g("from_hi52", 0) <= -3 and 40 <= g("rsi", 0) <= 60 and g("sma50") is not None and r["close"] > g("sma50"))
        why = []
        if g("adx", 99) < 25: why.append(f"ADX {g('adx'):.0f}")
        if lab == "Neutral": why.append("Trend Neutral")
        if dip: why.append(f"{g('from_hi52'):.0f}% dip, RSI {g('rsi'):.0f}")
        if why:
            return 3, ", ".join(why), None
    if sig in ("BUY", "HOLD") and lab == "Bearish":
        return None, "daily Trend is Bearish", None
    if sig in ("BUY", "HOLD"):
        return None, "BUY/HOLD but not a breakout (check ADX, volume, RS rank)", None
    return None, None, None


# ------------------------------------------------------------ Action: one plain label per stock, plus a plan in rupees
# The Signal answers "is this a leader?" (Strength rank). The Action adds "is NOW a sensible time?" by reading the weekly
# stretch, the recent range, the regime, the hourly state and the market mode together, the way a chartist works top-down.
# These thresholds are judgement calls, NOT backtested. The daily Action log (action_log.csv) and review_actions.py exist
# so that you can see how each Action actually worked out before trusting it.
ACT = dict(
    ws_ext=15,          # % above the weekly 21 EMA that counts as stretched
    rsi_w_ext=75,       # weekly RSI at or above this is stretched
    ds_ext=8,           # % above the daily 20 DMA
    vs200_ext=40,       # % above the 200 DMA
    ext_needed=2,       # how many stretch signs make a leader "extended"
    leader=60,          # Strength needed to be considered at all (HOLD tier and above)
    break_vol=1.2,      # volume vs 20-day average needed to call a range break real
    coil_atr=3.0,       # a 15-day range under this many daily ATRs is a "coil" (tight base)
    mkt_adx=22,         # Nifty ADX below this = range / grinding market
)
ACT_ORDER = ["BUY NOW", "BUY SMALL", "BUY DIP", "WAIT: PULLBACK", "WAIT: BREAK", "WAIT: TREND", "HOLD", "SKIP", "AVOID"]


def market_mode(idx):
    """Trending / Range (grinding) / Weak, from the Nifty index analysis."""
    if not idx:
        return {"mode": None, "why": "index data unavailable"}
    adx_v, lab = idx.get("adx") or 0, idx.get("label")
    below50 = idx.get("sma50") is not None and idx["close"] < idx["sma50"]
    if lab == "Bearish" or below50:
        return {"mode": "Weak", "why": f"Nifty is {'Bearish' if lab == 'Bearish' else 'below its 50 DMA'} (ADX {adx_v:.0f})"}
    if adx_v < ACT["mkt_adx"]:
        return {"mode": "Range", "why": f"Nifty ADX {adx_v:.0f} is under {ACT['mkt_adx']}: no strong trend, a grinding market where breakouts fail more often"}
    return {"mode": "Trending", "why": f"Nifty {lab}, ADX {adx_v:.0f}"}


def decide_action(r, hr=None, mm=None):
    """Returns (action, plan, why). r = daily row (with strength, regime), hr = hourly row or None, mm = market_mode dict."""
    g = lambda k, d=None: r.get(k) if r.get(k) is not None else d
    s, close = g("strength"), g("close")
    if s is None or close is None:
        return None, "", "not enough history"
    atr_abs = g("atr_abs", close * g("atr_pct", 2) / 100)
    stop2 = close - 2 * atr_abs
    pc = lambda x: f"{(x / close - 1) * 100:+.1f}%"
    if g("label") == "Bearish" or s < 20:
        return "AVOID", "", f"Strength {s}, trend {g('label')}"
    if s < ACT["leader"]:
        return "SKIP", "", f"Strength {s}: not a leader"
    # ---- evidence
    ext = []
    if g("ws", 0) >= ACT["ws_ext"]: ext.append(f"{g('ws'):.0f}% above the weekly 21 EMA")
    if g("rsi_w", 0) >= ACT["rsi_w_ext"]: ext.append(f"weekly RSI {g('rsi_w'):.0f}")
    if g("ds20", 0) >= ACT["ds_ext"]: ext.append(f"{g('ds20'):.0f}% above the 20 DMA")
    if g("vs200", 0) >= ACT["vs200_ext"]: ext.append(f"{g('vs200'):.0f}% above the 200 DMA")
    if g("exh", 0) >= 2: ext.append(f"Exh {g('exh')}")
    extended = len(ext) >= ACT["ext_needed"]
    rhi, rlo, sma20, sma50, low10 = g("rhi15"), g("rlo15"), g("sma20"), g("sma50"), g("low10")
    breaking = (g("hi15_prior") is not None and close > g("hi15_prior") and g("vol_ratio", 0) >= ACT["break_vol"] and g("adx", 0) >= 20)
    hr_state = hr.get("state") if hr else None
    in_pull = sma20 is not None and sma50 is not None and close <= sma20 * 1.01 and close >= sma50 and hr_state != "Down"
    coil = g("rng15") is not None and g("atr_pct") and g("rng15") <= ACT["coil_atr"] * g("atr_pct")
    near_hi = rhi is not None and close >= rhi * 0.985
    hx = f"1H ADX {hr['adx']:.0f}" if hr and hr.get("adx") is not None else None
    facts = [f"Strength {s}", f"RSI wk {g('rsi_w'):.0f}" if g("rsi_w") is not None else None,
             f"{g('ws'):.0f}% over weekly 21 EMA" if g("ws") is not None else None,
             f"15d range {rlo:.0f}-{rhi:.0f}" if rhi else None, hx]
    facts = "; ".join(x for x in facts if x)
    sl = f"stop {stop2:.0f} ({pc(stop2)}, 2xATR)"
    tight = f"; tight stop below 10-day low {low10:.0f} ({pc(low10)})" if low10 and low10 < close else ""
    range_mkt = mm and mm.get("mode") == "Range"
    weak_mkt = mm and mm.get("mode") == "Weak"
    if g("label") != "Bullish":
        return "WAIT: TREND", f"Leader, but the daily trend is {g('label')}. Wait for the trend to turn Bullish" + (f" or a break above {rhi:.0f}" if rhi else ""), facts
    if extended:
        why = "Extended: " + ", ".join(ext) + ". " + facts
        if in_pull:
            return "BUY DIP", f"Pulled back to the 20 DMA {sma20:.0f}: a smaller position; {sl}{tight}", why
        if breaking:
            return "BUY SMALL", f"Breaking {g('hi15_prior'):.0f} on volume but already stretched: small size; {sl}", why
        return "WAIT: PULLBACK", (f"Do not chase. Lower-risk entry near the 20 DMA {sma20:.0f} ({pc(sma20)})" +
                                  (f"; or a break above {rhi:.0f} on volume" if rhi else "") + f". If held: trail {sl}"), why
    why = facts
    if breaking:
        if range_mkt or weak_mkt:
            return "BUY SMALL", f"Breaking {g('hi15_prior'):.0f} on volume, but the market is {mm['mode'].lower()}: half size; {sl}", why
        return "BUY NOW", f"Breaking {g('hi15_prior'):.0f} on volume; {sl}{tight}", why
    if in_pull:
        return "BUY DIP", f"At the 20 DMA {sma20:.0f} in an uptrend; {sl}{tight}", why
    if coil or near_hi:
        return "WAIT: BREAK", f"Coiling. Buy a break above {rhi:.0f} on volume; the idea fails below {rlo:.0f}; {sl}", why
    return "HOLD", f"Trend intact, no fresh entry. If held: trail below the 10-day low {low10:.0f}" if low10 else "Trend intact, no fresh entry", why


def apply_actions(universes, hourly):
    """Add act / act_plan / act_why to every daily row and to its hourly row, and market_mode for the page."""
    first = next(iter(universes.values()), None)
    mm = market_mode(first["index"] if first else None)
    hmap = {x["symbol"]: x for x in (hourly or {}).get("stocks", [])}
    for u in universes.values():
        for r in u["stocks"]:
            hr = hmap.get(r["symbol"])
            r["act"], r["act_plan"], r["act_why"] = decide_action(r, hr, mm)
            if hr is not None:
                hr["act"], hr["act_plan"], hr["act_why"] = r["act"], r["act_plan"], r["act_why"]
    return mm


ACTION_LOG = "action_log.csv"
ACTION_COLS = ["asof", "symbol", "universe", "action", "strength", "close", "stop2atr", "trigger", "market_mode"]


def append_action_log(universes, asof, mm, folder="."):
    """One row per stock per day (a later run on the same day replaces it). review_actions.py scores these against what happened next."""
    lines = []
    for key, u in universes.items():
        for r in u["stocks"]:
            if not r.get("act"):
                continue
            atr_abs = r.get("atr_abs") or r["close"] * (r.get("atr_pct") or 2) / 100
            lines.append(",".join([asof, r["symbol"], key, r["act"].replace(",", ";"), str(r.get("strength")), str(r["close"]),
                                   f"{r['close'] - 2 * atr_abs:.2f}", str(r.get("rhi15") or ""), (mm.get("mode") or "")]))
    _replace_rows(os.path.join(folder, ACTION_LOG), ",".join(ACTION_COLS), asof, lines)


# ------------------------------------------------------------ Radar: your TradingView "Positional Credit Spread Scanner v8", ported
# Same rules as the Pine script: on each of six timeframes (15m, 30m, 1H, 4H, 1D, 1W) four indicators score +1 / 0 / -1:
#   ADX(14) above 25 with +DI above or below -DI;  RSI(14) above 52 or below 48;  MFI(14, hlc3) above 52 or below 48;
#   Fisher(9) above or below its previous value.   The four scores add up to NET (-4..+4) for that timeframe.
# OUTLOOK % = weighted NET, 4H / 1D / 1W carry 80%.  Daily "BUY zone" = daily NET 3+, outlook +20% or more, close above the 21 EMA.
# Differences from TradingView: completed bars only; the weekly bar is the Friday-close resample of daily data; the 4H bars are built
# from Yahoo's hourly bars (09:15-13:15 and 13:15-15:30, like TradingView's NSE session); 15m and 30m cover only the last 30 days.
RADAR = dict(adx_thr=25, rsi_hi=52, rsi_lo=48, mfi_hi=52, mfi_lo=48, fisher_len=9, ema=21,
             bull_at=20, strong_at=50, arrow_at=3, atr_mult=2.0, atr_mult_vix=2.5, vix_high=20.0, m30_period="30d")
RADAR_W = (("15m", 0.05), ("30m", 0.05), ("1H", 0.10), ("4H", 0.25), ("1D", 0.30), ("1W", 0.25))
_RADAR_CACHE = {}
NIFTY_LOG = "nifty_check_log.csv"          # one row a day for the Nifty index: the inputs of the Pre-trade check, so review_check.py can test them later
NIFTY_LOG_COLS = ["asof", "close", "atr", "bias", "n15", "n30", "n1h", "n4h", "n1d", "n1w", "vix"]
RADAR_LOG = "radar_log.csv"
RADAR_LOG_COLS = ["asof", "symbol", "universe", "bias", "arrow", "action"]


def fetch_intraday(tickers, interval, minutes, period, batch=40):
    """Completed intraday bars (IST) per ticker, like fetch_m15 but for any Yahoo interval."""
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(part, period=period, interval=interval, group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception:
                time.sleep(2)
        if raw is None:
            continue
        for t in part:
            try:
                d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            except KeyError:
                continue
            d = drop_incomplete_intraday(d, minutes)
            if len(d):
                out[t] = d
    return out


_OHLCV = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


def to_weekly(d):
    if d is None or not len(d):
        return None
    return d.resample("W-FRI").agg(_OHLCV).dropna(subset=["Close"])


def to_4h(h1):
    """NSE 4H bars from hourly bars: the 09:15 to 13:15 bar and the 13:15 to close bar of each day."""
    if h1 is None or not len(h1):
        return None
    key = np.array([f"{x:%Y-%m-%d}" + ("b" if x.hour >= 13 else "a") for x in h1.index.to_pydatetime()])
    g = h1.groupby(key)
    out = g.agg(_OHLCV)
    out.index = h1.index.to_series().groupby(key).first().loc[out.index].values
    return out.sort_index()


def tf_score(df):
    """[adx, rsi, mfi, fisher, net] for one timeframe, or None when there is too little data."""
    if df is None or len(df) < 60:
        return None
    h, l, c = df["High"], df["Low"], df["Close"]
    v = df["Volume"].fillna(0)
    adx_, pdi, mdi = adx(h, l, c, P["adx_len"])
    ax = adx_.iloc[-1]
    a = (1 if pdi.iloc[-1] > mdi.iloc[-1] else -1) if (ax == ax and ax > RADAR["adx_thr"]) else 0
    rv = rsi(c, P["rsi_len"]).iloc[-1]
    r = 1 if rv > RADAR["rsi_hi"] else (-1 if rv < RADAR["rsi_lo"] else 0)
    m = 0
    if v.tail(60).sum() > 0:                                  # no volume (spot index): MFI is FLAT, as on TradingView
        mv = mfi(h, l, c, v, P["mfi_len"]).iloc[-1]
        m = 1 if mv > RADAR["mfi_hi"] else (-1 if mv < RADAR["mfi_lo"] else 0)
    f, trig = fisher(h, l, RADAR["fisher_len"])
    fv, tv = f.iloc[-1], trig.iloc[-1]
    fs = 0 if (fv != fv or tv != tv) else (1 if fv > tv else (-1 if fv < tv else 0))
    return [a, r, m, fs, a + r + m + fs]


def radar_verdict(b):
    return ("STRONG BULL" if b >= RADAR["strong_at"] else "MILD BULL" if b >= RADAR["bull_at"] else
            "STRONG BEAR" if b <= -RADAR["strong_at"] else "MILD BEAR" if b <= -RADAR["bull_at"] else "SIDEWAYS")


def radar_call(act, bias, tfs):
    """One plain sentence that joins the Action with the timeframe picture (or None)."""
    if act is None or act in ("SKIP", "AVOID"):
        return None
    low = sum((tfs.get(k) or [0] * 5)[4] for k in ("15m", "30m", "1H"))
    if act in ("BUY NOW", "BUY SMALL", "BUY DIP"):
        if bias >= RADAR["bull_at"] and low > -4:
            return "Confirmed: higher and lower timeframes agree"
        if bias >= RADAR["bull_at"]:
            return "Higher timeframes up, lower ones down: a pullback is under way. Wait for the 1H and 30m to turn, or go in small"
        if bias > -RADAR["bull_at"]:
            return f"Mixed timeframes (outlook {bias:+d}%): half size, or wait for the 4H and daily to improve"
        return f"Conflict: timeframes are against it (outlook {bias:+d}%). Skip for now"
    if act.startswith("WAIT"):
        if bias >= RADAR["bull_at"]:
            return "Timeframes support it: act when the Plan level is reached"
        if bias > -RADAR["bull_at"]:
            return f"Not yet: outlook is mixed ({bias:+d}%), the Plan level alone is not enough"
        return f"Wait: timeframes are bearish ({bias:+d}%)"
    if act == "HOLD":
        if bias <= -RADAR["bull_at"]:
            return f"Weakening (outlook {bias:+d}%): tighten the stop"
        return "Trend and timeframes agree" if bias >= RADAR["bull_at"] else f"Momentum is mixed ({bias:+d}%): keep the stop"
    return None


def radar_fill(r, frames, vix):
    """Set the rd_* fields on a daily row (stock or index) from its six timeframe frames."""
    tfs = {k: tf_score(frames.get(k)) for k, _ in RADAR_W}
    miss = [k for k, _ in RADAR_W if tfs[k] is None]
    ws = sum(w * (tfs[k][4] if tfs[k] else 0) for k, w in RADAR_W)
    bias = int(math.floor(ws / 4 * 100 + 0.5))
    d = frames.get("1D")
    ema = float(d["Close"].ewm(span=RADAR["ema"], adjust=False).mean().iloc[-1]) if d is not None else None
    close, d_net = r["close"], (tfs["1D"][4] if tfs["1D"] else 0)
    arrow = 0
    if ema is not None:
        if d_net >= RADAR["arrow_at"] and bias >= RADAR["bull_at"] and close > ema:
            arrow = 1
        elif d_net <= -RADAR["arrow_at"] and bias <= -RADAR["bull_at"] and close < ema:
            arrow = -1
    ax4, ax1 = (tfs["4H"] or [1])[0], (tfs["1D"] or [1])[0]
    lean = ("Bullish lean" if bias >= RADAR["bull_at"] and ema is not None and close > ema else
            "Bearish lean" if bias <= -RADAR["bull_at"] and ema is not None and close < ema else
            "Range" if (ax4 == 0 and ax1 == 0) else "No setup")
    mult = RADAR["atr_mult_vix"] if (vix is not None and vix >= RADAR["vix_high"]) else RADAR["atr_mult"]
    atr_abs = r.get("atr_abs") or close * (r.get("atr_pct") or 2) / 100
    if d is not None and len(d) > 60:                         # Pine v14.3 guards: 1D 50 EMA, 1D swing high/low (pivot 10/10), stretch from the 21 EMA in 1D ATRs
        lb = 10
        hi, lo = d["High"].to_numpy(float), d["Low"].to_numpy(float)
        swh = swl = None
        for i in range(len(d) - lb - 1, lb - 1, -1):          # last CONFIRMED pivot: needs lb bars on each side
            if swh is None and hi[i] >= hi[i - lb:i + lb + 1].max():
                swh = float(hi[i])
            if swl is None and lo[i] <= lo[i - lb:i + lb + 1].min():
                swl = float(lo[i])
            if swh is not None and swl is not None:
                break
        r["rd_ema50d"] = round(float(d["Close"].ewm(span=50, adjust=False).mean().iloc[-1]), 2)
        r["rd_swh"] = None if swh is None else round(swh, 2)
        r["rd_swl"] = None if swl is None else round(swl, 2)
    for k in ("1H", "4H"):                                    # the exit rule is "a 1H or 4H candle closes across the 21 EMA": keep both levels
        f = frames.get(k)
        if f is not None and len(f) > RADAR["ema"]:
            r["rd_ema" + k.lower()] = round(float(f["Close"].ewm(span=RADAR["ema"], adjust=False).mean().iloc[-1]), 2)
            r["rd_c" + k.lower()] = round(float(f["Close"].iloc[-1]), 2)
    r.update(rd_bias=bias, rd_verdict=radar_verdict(bias), rd_tf={k: tfs[k] for k, _ in RADAR_W}, rd_arrow=arrow, rd_lean=lean,
             rd_stop=round(close - mult * atr_abs, 2), rd_mult=mult, rd_miss=miss, rd_ema=None if ema is None else round(ema, 2))
    return tfs


def build_radar(universes, uni, data, asof, folder="."):
    """Timeframe scores for every stock and both indices. Needs the hourly and 15-minute bars cached by build_hourly; the 30m bars are fetched here."""
    tick = sorted({yahoo(r["symbol"]) for u in universes.values() for r in u["stocks"]} | {x["cfg"]["index"] for x in uni.values()})
    hd, md = _RADAR_CACHE.get("hd") or {}, _RADAR_CACHE.get("m15") or {}
    if not hd:
        hd = fetch_hourly(tick)
    try:
        m30 = fetch_intraday(tick, "30m", 30, RADAR["m30_period"])
    except Exception:
        m30 = {}
    vd = data.get(VIX_TICKER)
    vix = float(vd["Close"].iloc[-1]) if vd is not None and len(vd) else None
    lines, got = [], 0

    def frames(t):
        d1, h1 = data.get(t), hd.get(t)
        return {"15m": md.get(t), "30m": m30.get(t), "1H": h1, "4H": to_4h(h1), "1D": d1, "1W": to_weekly(d1)}
    for key, u in universes.items():
        if u.get("index") and u["index"].get("close"):
            radar_fill(u["index"], frames(uni[key]["cfg"]["index"]), vix)
        for r in u["stocks"]:
            tfs = radar_fill(r, frames(yahoo(r["symbol"])), vix)
            r["rd_call"] = radar_call(r.get("act"), r["rd_bias"], tfs)
            got += 1
            lines.append(",".join([asof, r["symbol"], key, str(r["rd_bias"]), str(r["rd_arrow"]), (r.get("act") or "").replace(",", ";")]))
    if asof:
        _replace_rows(os.path.join(folder, RADAR_LOG), ",".join(RADAR_LOG_COLS), asof, lines)
        first = next(iter(universes.values()), None)
        ix = first.get("index") if first else None
        if ix and ix.get("rd_tf"):
            nets = [("" if (ix["rd_tf"].get(k) is None) else str(ix["rd_tf"][k][4])) for k in ("15m", "30m", "1H", "4H", "1D", "1W")]
            atr = ix.get("atr_abs") or ix["close"] * (ix.get("atr_pct") or 1) / 100
            _replace_rows(os.path.join(folder, NIFTY_LOG), ",".join(NIFTY_LOG_COLS), asof,
                          [",".join([asof, str(ix["close"]), f"{atr:.2f}", str(ix["rd_bias"])] + nets + ["" if vix is None else f"{vix:.2f}"])])
    have = {k: sum(1 for t in tick if src.get(t) is not None) for k, src in (("15m", md), ("30m", m30), ("1H", hd))}
    return {"vix": vix, "stocks": got, "have": have}


def early_turn(r):
    """Technical half of the Early turn tag (the Quality half is the user's own Screener list, checked in the page):
    not yet a BUY, 20/50 crossed up within 15 sessions, price above the 50 DMA, weekly RSI at 50 or more."""
    if r.get("signal") in (None, "BUY"):
        return None
    d, rw = r.get("ma_20_50_days"), r.get("rsi_w")
    if r.get("ma_20_50") == 1 and d is not None and d <= 15 and rw is not None and rw >= 50 \
            and r.get("sma50") is not None and r["close"] > r["sma50"]:
        return f"20/50 up {d}d, weekly RSI {rw:.0f}, above the 50 DMA"
    return None


def apply_regimes(r):
    r["turn_why"] = early_turn(r)
    r["turn"] = 1 if r["turn_why"] else None
    n, why, k = regime_of(r)
    r["rg"], r["rg_why"], r["rg_n"] = n, why, k
    r["rg_name"], r["rg_use"], r["rg_sl"], r["rg_m"] = REGIMES[n] if n else (None, None, None, None)


def build_hourly(uni, universes):
    tick = set()
    for x in uni.values():
        tick |= {yahoo(s) for s in x["symbols"]} | {x["cfg"]["index"]}
    hd = fetch_hourly(sorted(tick))
    _RADAR_CACHE["hd"] = hd                       # reused by the Radar, so the hourly bars are downloaded once
    last = max((d.index[-1] for d in hd.values()), default=None)
    out = {"last_bar": last.strftime("%Y-%m-%d %H:%M") if last is not None else None,
           "params": H, "indices": {}, "stocks": [], "missing": []}
    for key, x in uni.items():
        ih = analyze_hourly(hd.get(x["cfg"]["index"]))
        if ih:
            idx_daily = universes[key]["index"]
            lab = idx_daily["label"] if idx_daily else "Neutral"
            ih.update(name=x["cfg"]["name"], daily_label=lab, setup=classify_setup(lab, ih))
            if idx_daily and SIGNAL_MODEL == "legacy":        # the Strength rank is for stocks, not indices
                ih["signal"], ih["why"] = decide_signal(idx_daily, ih)
            out["indices"][key] = ih
        for r in universes[key]["stocks"]:
            hr = analyze_hourly(hd.get(yahoo(r["symbol"])))
            if hr is None:
                out["missing"].append(r["symbol"])
                continue
            hr.update(symbol=r["symbol"], universe=key, daily_label=r["label"], daily_score=r["score"],
                      rs_rank=r.get("rs_rank"), setup=classify_setup(r["label"], hr),
                      d_rsi=r["rsi"], d_adx=r["adx"], d_fisher_dir=r["fisher_dir"], exh=r["exh"], exh_side=r["exh_side"],
                      strength=r.get("strength"), sector=r.get("sector"), event=r.get("event"), event_days=r.get("event_days"))
            hr["signal"], hr["why"] = decide(r, hr)
            r["signal"], r["why"] = hr["signal"], hr["why"]       # daily tabs show it too
            apply_regimes(r)
            for k in ("turn", "turn_why", "str_d10", "str_d20", "rg", "rg_why", "rg_n", "rg_name", "rg_use", "rg_sl", "rg_m"):
                hr[k] = r[k]
            out["stocks"].append(hr)
    out["m15"] = None
    try:                                                      # optional 15-minute layer; never blocks the build
        rows = {r["symbol"]: yahoo(r["symbol"]) for r in out["stocks"]}
        rows.update({"idx:" + k: x["cfg"]["index"] for k, x in uni.items()})
        add_m15(out, rows)
        print(f"15-minute: {out['m15']['stocks']} stocks, last completed bar {out['m15']['last_bar']}")
    except Exception as e:
        for r in out["stocks"]:
            for k in list(r):
                if k.startswith("m_") or k == "align":
                    del r[k]
        for ih in out["indices"].values():
            for k in list(ih):
                if k.startswith("m_") or k == "align":
                    del ih[k]
        out["m15"] = None
        out["m15_note"] = f"15-minute data unavailable this run ({e}). Hourly and daily data are fine."
        print("15-minute data problem:", e)
    return out


# ------------------------------------------------------- fundamentals (PE, PB, Graham)
FUND_FILE = "fundamentals.json"
FUND_MAX_AGE_H = 20          # fundamentals change slowly: refetch about once a day, not on every hourly run
GRAHAM_K = 22.5


def _num(v):
    try:
        v = float(v)
        return v if v == v and abs(v) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _epoch_date(v):
    """Yahoo gives some dates as epoch seconds. Returns 'YYYY-MM-DD' (IST) or None."""
    try:
        return dt.datetime.fromtimestamp(float(v), IST).strftime("%Y-%m-%d") if v else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _one_fund(sym):
    import yfinance as yf
    info = yf.Ticker(yahoo(sym)).info or {}
    return {"eps": _num(info.get("trailingEps")), "bvps": _num(info.get("bookValue")),
            "pe": _num(info.get("trailingPE")), "fpe": _num(info.get("forwardPE")),
            "pb": _num(info.get("priceToBook")), "feps": _num(info.get("forwardEps")),
            "sector": info.get("sector") or None, "mcap": _num(info.get("marketCap")),
            "next_results": _epoch_date(info.get("earningsTimestampStart") or info.get("earningsTimestamp")),
            "ex_div": _epoch_date(info.get("exDividendDate"))}


def graham_number(eps, bvps, ltp=None, pb=None):
    """Graham number = sqrt(22.5 * EPS * book value per share).
    Book value per share is Yahoo's bookValue; if that is missing it is ltp / priceToBook, which is the same
    quantity written the way your Excel formula does it. Returns None when EPS or book value is not positive."""
    if bvps is None and ltp and pb:
        bvps = ltp / pb
    if eps is None or bvps is None or eps <= 0 or bvps <= 0:
        return None
    return (GRAHAM_K * eps * bvps) ** 0.5


def load_fundamentals(symbols, stamp, fetch=None, workers=6):
    """Return ({symbol: values}, fetched_stamp, note). Uses the cached file when it is fresh; on failures keeps the
    previous values for that stock. Never raises: fundamentals are an extra, not a reason to reject a build."""
    cache = _load_json(FUND_FILE) or {}
    data, fetched = cache.get("data", {}), cache.get("fetched")
    fresh = False
    if fetched:
        try:
            age = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M") - dt.datetime.strptime(fetched, "%Y-%m-%d %H:%M")
            fresh = (age < dt.timedelta(hours=FUND_MAX_AGE_H) and all(s in data for s in symbols)
                     and all("sector" in data[s] and "mcap" in data[s] for s in symbols))     # an older cache without sector/event dates/market cap is refetched once
        except ValueError:
            pass
    if fresh:
        return data, fetched, None
    fetch = fetch or _one_fund
    from concurrent.futures import ThreadPoolExecutor
    got, failed = {}, []

    def work(sym):
        try:
            v = fetch(sym)
            return sym, (v if any(x is not None for x in v.values()) else None)
        except Exception:
            return sym, None
    with ThreadPoolExecutor(workers) as ex:
        for sym, v in ex.map(work, symbols):
            if v:
                got[sym] = v
            else:
                failed.append(sym)
    fresh_n = len(got)
    for sym in failed:                       # keep what we had
        if sym in data:
            got[sym] = data[sym]
    note = None
    if fresh_n < 0.5 * len(symbols):
        note = (f"Fundamentals (PE, PB, Graham) could not be refreshed: Yahoo returned data for only {fresh_n} of "
                f"{len(symbols)} stocks. Showing the last good values" + (f" from {fetched}." if fetched else "."))
        return (data or got), fetched, note   # old file and old date stay, so the next run tries again
    with open(FUND_FILE, "w") as f:
        json.dump({"fetched": stamp, "data": got}, f, separators=(",", ":"))
    if failed:
        note = f"Fundamentals missing for {len(failed)} stock(s) today (previous values kept where available): " + ", ".join(sorted(failed)[:12])
    return got, stamp, note


EVENT_RESULTS_DAYS, EVENT_DIV_DAYS = 21, 14        # show a results or ex-dividend date only when it is this close


def upcoming_events(f, today):
    """Soonest-first list of (days, text) for results and ex-dividend dates that are close. Yahoo's dates for Indian
    companies can be estimates, so the dashboard labels them 'check'."""
    ev = []
    for key, label, span in (("next_results", "Results", EVENT_RESULTS_DAYS), ("ex_div", "Ex-div", EVENT_DIV_DAYS)):
        v = f.get(key)
        if not v:
            continue
        try:
            d = dt.date.fromisoformat(v)
        except ValueError:
            continue
        days = (d - today).days
        if 0 <= days <= span:
            ev.append((days, f"{label} {d.strftime('%d %b')}"))
    return sorted(ev)


def apply_fundamentals(rows, fund):
    today = now_ist().date()
    for r in rows:
        f = fund.get(r["symbol"]) or {}
        ev = upcoming_events(f, today)
        r["sector"] = f.get("sector")
        r["event"] = " · ".join(t for _, t in ev) or None
        r["event_days"] = ev[0][0] if ev else None
        g = graham_number(f.get("eps"), f.get("bvps"), r["close"], f.get("pb"))
        r.update({"eps": f.get("eps"), "pe": f.get("pe"), "fpe": f.get("fpe"), "pb": f.get("pb"),
                  "bvps": f.get("bvps"), "graham": None if g is None else round(g, 1),
                  "graham_gap": None if g is None or not r["close"] else round((g / r["close"] - 1) * 100, 1)})


# --------------------------- daily fundamentals history (so value ideas can be tested later, from your own data)
FUND_HIST_FILE = "fundamentals_history.csv"
FUND_HIST_COLS = ["asof", "symbol", "close", "eps", "pe", "fpe", "pb", "bvps", "sector"]


def _replace_rows(path, header, asof, new_lines):
    """Rewrite one date's rows in a CSV (one set of rows per date; later runs on the same date replace them)."""
    keep = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        keep = [ln for ln in lines[1:] if ln and not ln.startswith(asof + ",")]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(header + "\n" + "\n".join(keep + new_lines) + "\n")


def append_fund_history(universes, asof, folder="."):
    import csv, io
    lines = []
    for u in universes.values():
        for r in u["stocks"]:
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow([asof, r["symbol"], r.get("close"), r.get("eps"), r.get("pe"), r.get("fpe"),
                                                         r.get("pb") if r.get("pb") is None else round(r["pb"], 3), r.get("bvps") if r.get("bvps") is None else round(r["bvps"], 2), r.get("sector") or ""])
            lines.append(buf.getvalue())
    _replace_rows(os.path.join(folder, FUND_HIST_FILE), ",".join(FUND_HIST_COLS), asof, lines)


# ---------------------------------- live scorecard: what the Strength buckets did after each daily snapshot
SNAP_FILE = "signal_snapshots.csv"
SNAP_COLS = ["asof", "symbol", "universe", "strength", "signal", "regime"]
SCORE_HORIZONS = (5, 20, 60)
SCORE_BUCKETS = ("BUY", "HOLD", "WAIT", "AVOID")


def nifty_regime(close):
    """'above 200 DMA' or 'below 200 DMA' for the Nifty index, '' when there is not enough history."""
    if close is None or len(close) < 200:
        return ""
    return "above 200 DMA" if float(close.iloc[-1]) > float(close.rolling(200).mean().iloc[-1]) else "below 200 DMA"


def append_snapshot(universes, asof, regime, folder="."):
    lines = []
    for key, u in universes.items():
        for r in u["stocks"]:
            lines.append(",".join([asof, r["symbol"], key, "" if r.get("strength") is None else str(r["strength"]),
                                   r.get("signal") or "", regime]))
    _replace_rows(os.path.join(folder, SNAP_FILE), ",".join(SNAP_COLS), asof, lines)


def build_scorecard(data, folder=".", yahoo_fn=None):
    """Forward results of the daily Strength snapshots. For each snapshot day t and stock: enter at the next day's open,
    exit at the close N trading days after t, and subtract the average of all snapshot stocks over the same window,
    so the numbers are 'vs the average stock' (costs cancel out). Returns a dict for data.json."""
    yahoo_fn = yahoo_fn or yahoo
    path = os.path.join(folder, SNAP_FILE)
    out = {"since": None, "last": None, "days": 0, "horizons": {}}
    if not os.path.exists(path):
        return out
    snaps = pd.read_csv(path, dtype={"asof": str, "symbol": str})
    if snaps.empty:
        return out
    snaps["strength"] = pd.to_numeric(snaps["strength"], errors="coerce")
    out.update(since=str(snaps["asof"].min()), last=str(snaps["asof"].max()), days=int(snaps["asof"].nunique()))
    recs = []
    for sym, g in snaps.groupby("symbol"):
        df = data.get(yahoo_fn(sym))
        if df is None or len(df) < 3:
            continue
        dates = pd.Index(pd.to_datetime(df.index).strftime("%Y-%m-%d"))
        pos = dates.get_indexer(g["asof"].tolist())
        o, c = df["Open"].to_numpy(float), df["Close"].to_numpy(float)
        for (_, row), i in zip(g.iterrows(), pos):
            if i < 0 or i + 1 >= len(df):
                continue
            rec = {"asof": row["asof"], "signal": row["signal"], "strength": row["strength"]}
            for n in SCORE_HORIZONS:
                rec[n] = c[i + n] / o[i + 1] - 1 if i + n < len(df) and o[i + 1] > 0 else np.nan
            recs.append(rec)
    R = pd.DataFrame(recs)
    for n in SCORE_HORIZONS:
        entry = {"dates": 0, "buckets": None}
        if len(R) and R[n].notna().any():
            ok = R[R[n].notna()].copy()
            ok["ex"] = (ok[n] - ok.groupby("asof")[n].transform("mean")) * 100
            entry["dates"] = int(ok["asof"].nunique())
            entry["buckets"] = {}
            for b in SCORE_BUCKETS:
                x = ok[ok["signal"] == b]["ex"]
                entry["buckets"][b] = {"n": int(len(x)), "avg": None if not len(x) else round(float(x.mean()), 2),
                                       "hit": None if not len(x) else round(float((x > 0).mean() * 100))}
        out["horizons"][str(n)] = entry
    return out


# ------------------------------------------------ top strip: Nifty 50, Next 50, Bank Nifty, India VIX
GIFT_API = "https://zerodha.com/api/market?symbol=GIFTNIFTY"     # public JSON of daily candles, found via the browser Network tab


def fetch_gift():
    """Latest GIFT Nifty level and change versus the previous close, from Zerodha's public market page feed.
    Unofficial, so it is wrapped to never break the build: any problem returns None and the strip shows only the link."""
    try:
        import requests
        hdr = {"User-Agent": NSE_HEADERS["User-Agent"], "Accept": "application/json, text/plain, */*",
               "Accept-Language": "en-US,en;q=0.9", "Referer": "https://zerodha.com/market/giftnifty/",
               "Origin": "https://zerodha.com"}
        ses = requests.Session()
        try:                                              # open the page first so the feed sees the same cookies a browser has
            ses.get("https://zerodha.com/market/giftnifty/", headers={"User-Agent": hdr["User-Agent"], "Accept": "text/html,*/*",
                                                                      "Accept-Language": hdr["Accept-Language"]}, timeout=20)
        except Exception:
            pass
        r = ses.get(GIFT_API, headers=hdr, timeout=20)
        if r.status_code != 200:
            print(f"  Gift Nifty not read: HTTP {r.status_code}; reply starts: {r.text[:120]!r}")
            return None
        try:
            c = r.json()["GIFTNIFTY"]["data"]["candles"]
        except Exception:
            print(f"  Gift Nifty not read: reply was not the expected JSON; starts: {r.text[:120]!r}")
            return None
        if len(c) < 2:
            return None
        last, prev = c[-1], c[-2]
        px, pc = float(last[4]), float(prev[4])
        if not (px > 1000 and pc > 1000) or abs(px / pc - 1) > 0.12:      # sanity: reject junk values
            return None
        return {"name": "Gift Nifty", "close": round(px, 2), "chg": round((px / pc - 1) * 100, 2), "live": False,
                "t": str(last[0])[:10], "gift": True}
    except Exception as e:
        print("  Gift Nifty not read:", e)
        return None


def build_strip(data, asof):
    """Last level and change for the four headline instruments. During the session the latest completed hourly bar is
    used (change versus the last daily close); after the close the daily close is used. Never raises."""
    items = [("Nifty 50", INDEX_TICKER), ("Next 50", UNIVERSES["next50"]["index"]),
             ("Bank Nifty", BANK_TICKER), ("India VIX", VIX_TICKER)]
    try:
        hr = fetch_hourly([t for _, t in items])
    except Exception:
        hr = {}
    out = []
    for name, t in items:
        d = data.get(t)
        if d is None or len(d) < 2:
            continue
        close, prev = float(d["Close"].iloc[-1]), float(d["Close"].iloc[-2])
        px, chg, live, when = close, (close / prev - 1) * 100, False, asof
        h = hr.get(t)
        if h is not None and len(h) and asof and h.index[-1].strftime("%Y-%m-%d") > asof:
            px, chg, live, when = float(h["Close"].iloc[-1]), (float(h["Close"].iloc[-1]) / close - 1) * 100, True, h.index[-1].strftime("%Y-%m-%d %H:%M")
        out.append({"name": name, "close": round(px, 2), "chg": round(chg, 2), "live": live, "t": when})
    g = fetch_gift()
    if g:
        out.append(g)
    return out


# --------------------------------------------- permanent signal history (one small CSV per year)
HISTORY_KEEP_YEARS = None        # None = keep everything. Set e.g. 5 to delete yearly files older than 5 years.
HISTORY_WARN_MB = 20             # print a warning when all signal_history_*.csv files together exceed this
HISTORY_COLS = ["t", "symbol", "universe", "from", "to", "label", "px", "why"]


def append_signal_history(changes, stamp, folder="."):
    """Append every signal change to signal_history_<year>.csv. Unlike signals.json (14-day window for the page),
    this is the permanent record for a forward test: each row has the time, the change and the price at that moment.
    A year file stays small (roughly 1 MB or less), so it is also easy to delete old years by hand."""
    import csv
    import glob
    import os
    if changes:
        path = os.path.join(folder, f"signal_history_{stamp[:4]}.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            for c in reversed(changes):               # oldest first
                w.writerow(c)
    files = sorted(glob.glob(os.path.join(folder, "signal_history_*.csv")))
    if HISTORY_KEEP_YEARS:
        cutoff = int(stamp[:4]) - HISTORY_KEEP_YEARS
        for fp in files[:]:
            try:
                yr = int(os.path.basename(fp)[15:19])
            except ValueError:
                continue
            if yr <= cutoff:
                os.remove(fp)
                files.remove(fp)
                print(f"  note: pruned old signal history {os.path.basename(fp)} (HISTORY_KEEP_YEARS={HISTORY_KEEP_YEARS})")
    mb = sum(os.path.getsize(fp) for fp in files) / 1e6
    if mb > HISTORY_WARN_MB:
        print(f"  note: signal history files total {mb:.1f} MB; set HISTORY_KEEP_YEARS or delete old years")
    return mb


# ------------------------------------------------- safe publish, signal log, alerts
SIGNALS_FILE = "signals.json"    # last signal per stock + a short log of changes (written only after a good build)
LOG_DAYS = 14
LOG_MAX = 400
MIN_SHARE = 0.90                 # a universe must keep at least 90% of its stocks, or the build is rejected
JUMP_PCT = 20                    # a 1-day move this big is flagged: often an unadjusted split or bonus


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def validate_build(universes, uni, asof, prev):
    """Return a list of problems. If there are any, the old data files are left untouched."""
    problems = []
    if not asof:
        problems.append("no Nifty index data from Yahoo")
    for key, u in universes.items():
        n, want = len(u["stocks"]), len(uni[key]["symbols"])
        if n < MIN_SHARE * want:
            problems.append(f"{u['name']}: only {n} of {want} stocks analysed")
        pu = (prev or {}).get("universes", {}).get(key)
        if pu and n < MIN_SHARE * len(pu["stocks"]):
            problems.append(f"{u['name']}: {n} stocks now vs {len(pu['stocks'])} in the last good build")
    return problems


def update_signal_log(store, stocks, universes, stamp):
    """Compare today's signals with the stored ones. Returns (changes, new_store)."""
    store = store or {}
    if store and store.get("model", "legacy") != SIGNAL_MODEL:       # signal rules changed: start a fresh baseline, keep the old log
        store = {"log": store.get("log", []), "last_run": store.get("last_run")}
    prev = store.get("current", {})
    cur, changes = {}, []
    for s in stocks:
        sym = s["symbol"]
        cur[sym] = {"signal": s["signal"], "label": s["daily_label"]}
        old = prev.get(sym)
        if old and old["signal"] != s["signal"]:
            changes.append({"t": stamp, "symbol": sym, "universe": s["universe"],
                            "from": old["signal"], "to": s["signal"], "label": s["daily_label"],
                            "px": s.get("close"), "why": s.get("why", "")})
    log = store.get("log", [])
    first = not prev
    log = (changes + log)
    cutoff = (dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M") - dt.timedelta(days=LOG_DAYS)).strftime("%Y-%m-%d %H:%M")
    log = [e for e in log if e["t"] >= cutoff][:LOG_MAX]
    new = {"model": SIGNAL_MODEL, "current": cur, "log": log, "last_run": stamp}
    info = {"previous_run": store.get("last_run"), "latest": changes, "log": log, "log_days": LOG_DAYS, "first_run": first}
    return info, new


def alert_text(changes, only=None):
    """Lines worth a phone alert: anything newly BUY / WATCH / REDUCE, or leaving BUY."""
    keep = []
    for c in changes:
        if only and c["symbol"] not in only:
            continue
        if c["to"] in ("BUY", "WATCH", "REDUCE") or c["from"] == "BUY":
            mark = " (counter-trend)" if c["label"] == "Bearish" and c["to"] in ("BUY", "WATCH") else ""
            keep.append(f"{c['symbol']}: {c['from']} -> {c['to']}{mark}")
    return keep


def send_alerts(changes, stamp):
    """Optional Telegram alert. Needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in the environment
    (GitHub: Settings > Secrets). ALERT_SYMBOLS (comma separated) limits it to your own stocks."""
    import os
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return
    only = {x.strip().upper() for x in os.environ.get("ALERT_SYMBOLS", "").split(",") if x.strip()} or None
    lines = alert_text(changes, only)
    if not lines:
        return
    try:
        import requests
        msg = f"Nifty dashboard, {stamp} IST\n" + "\n".join(lines)
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": msg[:3500]}, timeout=15)
        r.raise_for_status()
        print(f"Alert sent for {len(lines)} change(s)")
    except Exception as e:
        print("  note: alert not sent:", e)


# ------------------------------------------------------------------- guide page
GUIDE_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nifty Trend Dashboard: Guide</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 100 100%27%3E%3Ctext y=%27.9em%27 font-size=%2790%27%3E%F0%9F%93%8A%3C/text%3E%3C/svg%3E">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2330;--muted:#6b7686;--line:#e3e7ee;--accent:#2457d6;--code:#eef1f6}
@media (prefers-color-scheme:dark){:root{--bg:#10141b;--card:#171d27;--ink:#e6eaf1;--muted:#8c97a8;--line:#262e3b;--accent:#7ea2ff;--code:#202836}}
*{box-sizing:border-box}
html{scroll-padding-top:60px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.top{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;z-index:2}
.top a{color:var(--accent);text-decoration:none;font-weight:600}
.wrap{max-width:940px;margin:0 auto;padding:16px 16px 60px}
article{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 26px 26px}
h1{font-size:26px;margin:18px 0 8px}
h2{font-size:20px;margin:30px 0 8px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:22px 0 6px}
p,li{margin:6px 0}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.9em}
pre{background:var(--code);padding:12px;border-radius:8px;overflow-x:auto}
pre code{padding:0;background:none}
table{border-collapse:collapse;margin:12px 0;font-size:14px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--code)}
a{color:var(--accent)}
.toc{margin:12px 0 4px;font-size:13px;color:var(--muted);line-height:2}
.toc a{margin-right:14px;white-space:nowrap}
</style></head><body>
<div class="top"><span>Guide &amp; signal logic</span><a href="index.html">&larr; Back to the dashboard</a></div>
<div class="wrap"><article id="doc">{{BODY}}</article></div>
<script>
(function(){
  var doc = document.getElementById('doc'), hs = doc.querySelectorAll('h2');
  if(hs.length < 3) return;
  var box = document.createElement('div'); box.className = 'toc'; box.appendChild(document.createTextNode('Jump to: '));
  hs.forEach(function(h){
    if(!h.id) return;
    var a = document.createElement('a'); a.href = '#' + h.id; a.textContent = h.textContent; box.appendChild(a);
    box.appendChild(document.createTextNode(' '));      // a space lets the links wrap onto the next line
  });
  var h1 = doc.querySelector('h1'); if(h1) h1.insertAdjacentElement('afterend', box);
})();
</script></body></html>"""


def build_guide(readme="README.md", out="guide.html"):
    """Render README.md into a self-contained guide.html. The dashboard links to it, so the
    guide always matches the README. Uses the 'markdown' package when installed; otherwise
    the README is shown as plain text."""
    import html
    import os
    if not os.path.exists(readme):
        return False
    with open(readme, encoding="utf-8") as f:
        text = f.read()
    try:
        import markdown
        body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    except ImportError:
        body = "<pre style='white-space:pre-wrap'>" + html.escape(text) + "</pre>"
        print("  note: 'markdown' is not installed, so guide.html shows the README as plain text "
              "(fix: pip install markdown)")
    with open(out, "w", encoding="utf-8") as f:
        f.write(GUIDE_TEMPLATE.replace("{{BODY}}", body))
    return True


# -------------------------------------------------------------------- main
def load_symbols(u):
    """Prefer NSE's published constituent list so index reconstitutions are picked up
    automatically; fall back to the built-in list if it can't be fetched."""
    try:
        import csv
        import io
        import requests
        r = requests.get(LIST_URL.format(u["csv"]), headers={"User-Agent": NSE_HEADERS["User-Agent"]}, timeout=15)
        r.raise_for_status()
        rows = csv.DictReader(io.StringIO(r.content.decode("utf-8-sig")))
        syms = [x["Symbol"].strip() for x in rows
                if x.get("Symbol") and not x["Symbol"].strip().upper().startswith("DUMMY")]
        if 45 <= len(syms) <= 55:
            return syms, "NSE live list"
    except Exception:
        pass
    return list(u["fallback"]), "built-in list (check against NSE)"


def main():
    uni = {}
    for key, u in UNIVERSES.items():
        syms, src = load_symbols(u)
        uni[key] = {"cfg": u, "symbols": syms, "source": src}
        print(f"{u['name']}: {len(syms)} symbols from {src}")

    tickers = {INDEX_TICKER, INDEX_VOLUME_PROXY, VIX_TICKER, BANK_TICKER}
    for x in uni.values():
        tickers |= {yahoo(s) for s in x["symbols"]} | {x["cfg"]["index"], x["cfg"]["etf"]}
    data = fetch_prices(sorted(tickers))
    nifty_close = data[INDEX_TICKER]["Close"] if INDEX_TICKER in data else None

    universes, jumps = {}, []
    for key, x in uni.items():
        cfg = x["cfg"]
        idx_df = data.get(cfg["index"])
        bench = idx_df["Close"] if idx_df is not None else nifty_close   # relative strength vs own index

        rows, missing = [], []
        for s in x["symbols"]:
            df = data.get(yahoo(s))
            res = analyze(df, bench=bench)
            if res is None:
                why = "no Yahoo data" if df is None else f"only {len(df)} sessions"
                missing.append(f"{s} ({why})")
                continue
            res["symbol"] = s
            rows.append(res)
        rs = [r["rs63"] for r in rows if r["rs63"] is not None]
        for r in rows:
            r["rs_rank"] = None if r["rs63"] is None else round(100 * sum(1 for v in rs if v <= r["rs63"]) / len(rs))
        rows.sort(key=lambda r: r["score"], reverse=True)
        for r in rows:
            r["jump"] = abs(r["chg1d"] or 0) >= JUMP_PCT
        jumps.extend(f"{r['symbol']} moved {r['chg1d']:+.1f}% in one session; check for a split or bonus that Yahoo has not adjusted"
                     for r in rows if r["jump"])

        idx = None
        if idx_df is not None:
            proxy = data.get(cfg["etf"])
            idx = analyze(idx_df, vol=proxy["Volume"] if proxy is not None else None)
            if idx:
                idx["symbol"] = cfg["name"]
        universes[key] = {
            "name": cfg["name"], "source": x["source"], "index": idx,
            "breadth": breadth(rows), "stocks": rows, "missing": missing,
        }
        print(f"  {cfg['name']}: {len(rows)} analysed; no data: {missing or 'none'}; "
              f"index {'ok' if idx else 'unavailable'}")

    assign_strength(universes)
    for u in universes.values():                       # daily-only Signal; build_hourly adds the hourly timing note later
        for r in u["stocks"]:
            r["signal"], r["why"] = decide(r, None)

    asof = data[INDEX_TICKER].index[-1].strftime("%Y-%m-%d") if INDEX_TICKER in data else None

    prev = _load_json("data.json")
    problems = validate_build(universes, uni, asof, prev)
    if problems:
        print("BUILD REJECTED, existing data files left unchanged:")
        for pr in problems:
            print("  -", pr)
        sys.exit(1)

    warnings = list(jumps)
    stamp0 = now_ist().strftime("%Y-%m-%d %H:%M")
    all_syms = [r["symbol"] for u in universes.values() for r in u["stocks"]]
    fund, fund_at, fnote = load_fundamentals(all_syms, stamp0)
    if fnote:
        warnings.append(fnote)
    for u in universes.values():
        apply_fundamentals(u["stocks"], fund)
    try:
        build_alignment(universes, fund, data)
    except Exception as e:
        warnings.append(f"Heavyweight alignment not updated: {e}")
    if asof and not (fnote and "could not be refreshed" in fnote):
        try:
            append_fund_history(universes, asof)
        except Exception as e:
            warnings.append(f"Fundamentals history not saved: {e}")
    today_s = now_ist().strftime("%Y-%m-%d")           # who joined or left an index; the note stays visible for 14 days
    list_changes = [c for c in ((prev or {}).get("list_changes") or [])
                    if (now_ist().date() - dt.date.fromisoformat(c["date"])).days <= 14]
    for key, x in uni.items():
        old = ((prev or {}).get("constituents") or {}).get(key)
        if old:
            new = set(x["symbols"])
            added, removed = sorted(new - set(old)), sorted(set(old) - new)
            if added or removed:
                list_changes.append({"date": today_s, "text": f"{UNIVERSES[key]['name']} list changed: " +
                                     "; ".join(p for p in ((f"added {', '.join(added)}" if added else ""),
                                                           (f"removed {', '.join(removed)}" if removed else "")) if p)})
    for c in list_changes:
        warnings.append(f"{c['text']} (on {c['date']}). A newly listed stock has little price history, so Strength and some indicators appear only after about a year.")
    exp = expected_last_session(now_ist()).strftime("%Y-%m-%d")
    if asof and asof < exp:
        warnings.append(f"Latest daily candle is {asof}, but {exp} should be available. "
                        f"Yahoo can lag by a day; if {exp} was a market holiday, ignore this.")
    hourly = None
    try:
        hourly = build_hourly(uni, universes)
        if hourly.get("m15_note"):
            warnings.append(hourly["m15_note"])
        print(f"Hourly: {len(hourly['stocks'])} stocks, last completed bar {hourly['last_bar']}; "
              f"no hourly data: {hourly['missing'] or 'none'}")
        total = sum(len(u["stocks"]) for u in universes.values())
        if len(hourly["stocks"]) < MIN_SHARE * total:
            raise RuntimeError(f"only {len(hourly['stocks'])} of {total} stocks had hourly data")
    except Exception as e:
        old = (prev or {}).get("hourly")
        if old and old.get("stocks"):
            hourly = old
            old_sig = {x["symbol"]: x for x in old["stocks"]}
            if SIGNAL_MODEL == "legacy":
                for u in universes.values():          # keep the last good signals visible on the daily tabs
                    for r in u["stocks"]:
                        o = old_sig.get(r["symbol"])
                        if o:
                            r["signal"], r["why"] = o.get("signal"), o.get("why")
            warnings.append(f"Hourly refresh failed ({e}). The 1-Hour tab shows the last good run "
                            f"(last bar {old.get('last_bar')}); daily data is fresh.")
        else:
            hourly = None
            warnings.append(f"Hourly data failed: {e}")
        print("Hourly data problem:", e)

    market_mode_info = None
    try:
        market_mode_info = apply_actions(universes, hourly)
        if asof:
            append_action_log(universes, asof, market_mode_info)
    except Exception as e:                                   # the Action column is an add-on: never block the build
        warnings.append(f"Action column not updated: {e}")
        print("Action problem:", e)

    radar_info = None
    try:                                                     # the Radar is an add-on too: never block the build
        radar_info = build_radar(universes, uni, data, asof)
        print(f"Radar: {radar_info['stocks']} stocks; timeframes available {radar_info['have']}")
        short = [k for k, n in radar_info["have"].items() if n < 0.5 * radar_info["stocks"]]
        if short:
            warnings.append("Radar: little " + ", ".join(short) + " data this run, so those timeframes count as neutral for most stocks.")
    except Exception as e:
        warnings.append(f"Radar not updated: {e}")
        print("Radar problem:", e)

    now = now_ist()
    stamp = now.strftime("%Y-%m-%d %H:%M")
    changes, new_store = None, None
    if hourly and hourly is not (prev or {}).get("hourly"):
        changes, new_store = update_signal_log(_load_json(SIGNALS_FILE), hourly["stocks"], universes, stamp)
    elif prev:
        changes = prev.get("changes")                  # hourly not refreshed: keep the last log as it was

    try:
        strip = build_strip(data, asof)
    except Exception as e:
        strip = (prev or {}).get("strip") or []
        warnings.append(f"Index strip not updated: {e}")
    scorecard = None
    try:
        if asof:
            append_snapshot(universes, asof, nifty_regime(nifty_close))
        scorecard = build_scorecard(data)
    except Exception as e:
        warnings.append(f"Live scorecard not updated: {e}")
        scorecard = (prev or {}).get("scorecard")
    out = {
        "generated_at": stamp + " IST",
        "generated_utc": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof": asof, "fundamentals_at": fund_at, "params": P,
        "universes": universes,
        "hourly": hourly,
        "changes": changes,
        "warnings": warnings,
        "signal_model": SIGNAL_MODEL,
        "constituents": {k: x["symbols"] for k, x in uni.items()},
        "list_changes": list_changes,
        "scorecard": scorecard,
        "market_mode": market_mode_info,
        "action_params": ACT,
        "radar": radar_info, "radar_params": RADAR,
        "strip": strip,
        "market": build_market(data, asof),
    }
    try:
        out["market"]["events"] = build_events(out["market"].get("options"), fund, universes, now_ist().date())
    except Exception as e:
        out["market"]["events"] = []
        warnings.append(f"Event calendar not updated: {e}")
    with open("data.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open("data.js", "w") as f:           # lets index.html work when opened from disk
        f.write("window.DASH_DATA=" + json.dumps(out, separators=(",", ":")) + ";")
    if new_store is not None:
        with open(SIGNALS_FILE, "w") as f:
            json.dump(new_store, f, separators=(",", ":"))
        if not changes["first_run"]:
            append_signal_history(changes["latest"], stamp)
            send_alerts(changes["latest"], stamp)
    print(f"as of {asof}")
    for e in warnings + out["market"]["errors"]:
        print("  note:", e)
    try:
        if build_guide():
            print("guide.html updated from README.md")
        else:
            print("  note: README.md not found next to build_data.py, so guide.html was not updated")
    except Exception as e:
        print("  note: guide.html not updated:", e)


if __name__ == "__main__":
    main()
