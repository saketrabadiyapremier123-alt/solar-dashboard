"""
T2 Volume-Breakout — cloud runner
Downloads S&P 500 OHLCV via yfinance, builds in-memory caches,
then runs the full T2 backtest.

Note: uses current S&P 500 constituents (not point-in-time).
Survivorship bias will slightly inflate win rate vs the desktop run.
5-year sub-period (2021-2026) is the forward estimate; use that.
"""

import warnings
warnings.filterwarnings("ignore")

import time
import pickle
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import requests

# ── CONFIG ────────────────────────────────────────────────────────────────
START        = "2005-01-01"
END          = "2026-03-31"
STOP_PCT     = 0.10
TARGET_PCT   = 0.20
VOL_MULT     = 2.0
VOL_WINDOW   = 50
MA_WINDOWS   = [21, 50, 200]
GAP_MIN      = 0.03
MOVE_MIN     = 0.05
MOVE_MAX     = 0.50
COOLDOWN     = 15
WK52         = 252
FULL_PERIOD  = ("2005-01-01", "2026-03-31")
SUB_PERIOD   = ("2021-01-01", "2026-03-31")
CACHE_DIR    = Path("yf_cache"); CACHE_DIR.mkdir(exist_ok=True)
OUT_CSV      = "t2_trades.csv"
BATCH        = 50        # tickers per yfinance download batch


# ── 1. FETCH S&P 500 TICKERS ──────────────────────────────────────────────

def get_sp500_tickers():
    print("Fetching S&P 500 tickers from Wikipedia …")
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        print(f"  {len(tickers)} tickers fetched.")
        return tickers
    except Exception as e:
        print(f"  Wikipedia fetch failed ({e}); using hardcoded fallback list")
        return FALLBACK_TICKERS


FALLBACK_TICKERS = [
    "AAPL","MSFT","AMZN","NVDA","GOOGL","META","TSLA","BRK-B","JPM","UNH",
    "XOM","V","LLY","JNJ","MA","PG","HD","MRK","AVGO","CVX","ABBV","PEP","KO",
    "COST","WMT","ADBE","MCD","CRM","BAC","NFLX","ACN","TMO","LIN","PFE","CSCO",
    "ABT","TXN","DHR","NKE","NEE","PM","UNP","RTX","HON","AMGN","UPS","LOW",
    "IBM","SPGI","INTU","GS","ISRG","CAT","BLK","ELV","AXP","BKNG","MDT",
    "DE","GILD","ADI","VRTX","SYK","T","MO","ADP","CI","PLD","CB","REGN",
    "MMC","SCHW","SO","DUK","ZTS","EOG","SLB","ITW","CME","ICE","APD","BSX",
    "TJX","HUM","WM","FDX","CL","GE","ETN","PGR","AON","MU","KLAC","LRCX",
    "SNPS","CDNS","MCHP","ANET","PAYX","EW","MCO","MSI","CTAS","NSC","GD",
    "ECL","ORLY","PCAR","WELL","PSA","AMT","CCI","O","SPG","EQIX","DLR",
    "HAL","DVN","MPC","VLO","PSX","OXY","HES","FANG","PXD","APA",
    "JPM","BAC","WFC","C","GS","MS","USB","PNC","TFC","COF","AXP","DFS",
    "MA","V","PYPL","FIS","FISV","GPN","ADP","PAYX","BR","WEX",
]


# ── 2. DOWNLOAD OHLCV ────────────────────────────────────────────────────

def download_all(tickers):
    cache_file = CACHE_DIR / "ohlcv.pkl"
    if cache_file.exists():
        print(f"Loading cached OHLCV from {cache_file} …")
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    print(f"Downloading OHLCV for {len(tickers)} tickers ({START}→{END}) …")
    print("  This takes ~3–8 minutes; cached after first run.\n")

    all_data = {}
    batches = [tickers[i:i+BATCH] for i in range(0, len(tickers), BATCH)]

    for bi, batch in enumerate(batches):
        print(f"  Batch {bi+1}/{len(batches)}: {batch[0]} … {batch[-1]}")
        try:
            raw = yf.download(
                batch, start=START, end=END,
                auto_adjust=True, progress=False, threads=True
            )
            if raw.empty:
                continue
            # multi-ticker returns MultiIndex columns: (field, ticker)
            for tkr in batch:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        d = raw.xs(tkr, axis=1, level=1).dropna(how="all")
                    else:
                        d = raw.copy()
                    if len(d) > 100:
                        all_data[tkr] = d
                except Exception:
                    pass
        except Exception as e:
            print(f"    batch failed: {e}")
        time.sleep(0.3)

    print(f"\n  Downloaded {len(all_data)} tickers with sufficient history.")

    with open(cache_file, "wb") as f:
        pickle.dump(all_data, f)
    print(f"  Cached to {cache_file}")
    return all_data


def build_panel(all_data, field):
    """Stack per-ticker dicts into a wide DataFrame."""
    frames = {}
    for tkr, df in all_data.items():
        if field in df.columns:
            frames[tkr] = df[field]
    panel = pd.DataFrame(frames)
    panel.index = pd.to_datetime(panel.index)
    return panel


# ── 3. SPY ────────────────────────────────────────────────────────────────

def get_spy():
    spy_file = CACHE_DIR / "spy.pkl"
    if spy_file.exists():
        with open(spy_file, "rb") as f:
            return pickle.load(f)
    print("Downloading SPY …")
    spy = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
    close = spy["Close"].squeeze()
    close.index = pd.to_datetime(close.index)
    with open(spy_file, "wb") as f:
        pickle.dump(close, f)
    return close


# ── 4. INDICATORS ─────────────────────────────────────────────────────────

def build_indicators(close, open_, volume, spy_close):
    prev_close = close.shift(1)
    ma = {w: close.rolling(w, min_periods=w).mean() for w in MA_WINDOWS}
    vol_avg     = volume.shift(1).rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean()
    ret         = close / prev_close - 1
    gap         = open_ / prev_close - 1
    rolling_high = close.shift(1).rolling(WK52, min_periods=WK52).max()
    spy_ma200   = spy_close.rolling(200, min_periods=200).mean()
    return prev_close, ma, vol_avg, ret, gap, rolling_high, spy_ma200


# ── 5. SIGNAL GENERATION ─────────────────────────────────────────────────

def generate_signals(close, open_, high, low, volume, spy_close):
    prev_close, ma, vol_avg, ret, gap, rolling_high, spy_ma200 = \
        build_indicators(close, open_, volume, spy_close)

    print("\nScanning for T2 signals …")

    # Vectorised masks (date × ticker)
    spy_regime = (spy_close > spy_ma200)                    # Series (dates)

    vol_ok   = volume > VOL_MULT * vol_avg
    move_ok  = (ret >= MOVE_MIN) & (ret <= MOVE_MAX)
    trend_ok = (close > ma[21]) & (close > ma[50]) & (close > ma[200])
    gap_ok   = gap >= GAP_MIN
    hi52_ok  = close >= rolling_high                         # new 52-wk high

    # Combine (broadcast regime over all columns)
    mask = (vol_ok & move_ok & trend_ok & gap_ok & hi52_ok)
    mask = mask.loc[mask.index.isin(spy_regime[spy_regime].index)]

    # Stack to list of (date, ticker) pairs
    signal_pairs = mask.stack()
    signal_pairs = signal_pairs[signal_pairs].reset_index()
    signal_pairs.columns = ["signal_date", "ticker", "_"]
    signal_pairs = signal_pairs.drop(columns="_")

    # Attach price info
    dates_arr  = close.index
    date_to_i  = {d: i for i, d in enumerate(dates_arr)}

    rows = []
    for _, row in signal_pairs.iterrows():
        sdate = row["signal_date"]
        tkr   = row["ticker"]
        si    = date_to_i.get(sdate)
        if si is None or si + 1 >= len(dates_arr):
            continue
        next_date = dates_arr[si + 1]

        try:
            nxt_o = open_.at[next_date, tkr]
        except KeyError:
            continue
        if pd.isna(nxt_o) or nxt_o <= 0:
            continue

        rows.append({
            "signal_date" : sdate,
            "entry_date"  : next_date,
            "ticker"      : tkr,
            "signal_close": close.at[sdate, tkr],
            "entry_open"  : nxt_o,
            "vol_ratio"   : volume.at[sdate, tkr] / vol_avg.at[sdate, tkr],
            "ret_pct"     : ret.at[sdate, tkr] * 100,
            "gap_pct"     : gap.at[sdate, tkr] * 100,
        })

    df = pd.DataFrame(rows)
    print(f"  Raw signals (before cooldown): {len(df)}")
    return df


# ── 6. COOLDOWN ───────────────────────────────────────────────────────────

def apply_cooldown(signals):
    if signals.empty:
        return signals
    signals = signals.sort_values("signal_date").reset_index(drop=True)
    last_entry = {}
    keep = []
    for _, row in signals.iterrows():
        tkr = row["ticker"]
        sd  = row["signal_date"]
        if tkr in last_entry and (sd - last_entry[tkr]).days < COOLDOWN:
            continue
        keep.append(row)
        last_entry[tkr] = sd
    df = pd.DataFrame(keep).reset_index(drop=True)
    print(f"  After 15-day cooldown        : {len(df)}")
    return df


# ── 7. TRADE SIMULATION ───────────────────────────────────────────────────

def simulate_trades(signals, high, low, close):
    if signals.empty:
        return pd.DataFrame()
    print("Simulating trades …")
    results = []
    dates   = high.index
    d2i     = {d: i for i, d in enumerate(dates)}

    for _, row in signals.iterrows():
        tkr      = row["ticker"]
        entry_dt = row["entry_date"]
        entry_px = row["entry_open"]
        if pd.isna(entry_px) or entry_px <= 0:
            continue

        stop_px   = entry_px * (1 - STOP_PCT)
        target_px = entry_px * (1 + TARGET_PCT)
        si        = d2i.get(entry_dt)
        if si is None:
            continue

        outcome = exit_date = exit_px = None
        bars_held = 0

        for j in range(si, len(dates)):
            bd = dates[j]
            try:
                bh = high.at[bd, tkr]
                bl = low.at[bd, tkr]
                bc = close.at[bd, tkr]
            except KeyError:
                break
            if pd.isna(bh) or pd.isna(bl):
                break

            bars_held += 1
            hit_s = bl <= stop_px
            hit_t = bh >= target_px

            if hit_s or hit_t:
                outcome   = "STOP" if (hit_s and (not hit_t or hit_s)) else "TARGET"
                if hit_s and hit_t:
                    outcome = "STOP"
                exit_px   = stop_px if outcome == "STOP" else target_px
                exit_date = bd
                break
        else:
            last = dates[min(si + bars_held - 1, len(dates) - 1)]
            try:
                exit_px = close.at[last, tkr]
            except KeyError:
                exit_px = entry_px
            outcome   = "OPEN"
            exit_date = last

        if outcome is None:
            continue

        results.append({
            **row.to_dict(),
            "stop_px"   : stop_px,
            "target_px" : target_px,
            "exit_date" : exit_date,
            "exit_px"   : exit_px,
            "outcome"   : outcome,
            "pnl_pct"   : (exit_px / entry_px - 1) * 100,
            "bars_held" : bars_held,
        })

    df = pd.DataFrame(results)
    print(f"  Simulated {len(df)} trades")
    return df


# ── 8. STATS ──────────────────────────────────────────────────────────────

def stats(trades, label, period):
    s, e = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    t = trades[(trades["signal_date"] >= s) & (trades["signal_date"] <= e)]
    closed = t[t["outcome"] != "OPEN"]
    if closed.empty:
        print(f"\n{label}: no closed trades"); return

    n_years = (min(e, trades["signal_date"].max()) - s).days / 365.25
    wins    = closed[closed["pnl_pct"] > 0]
    losses  = closed[closed["pnl_pct"] <= 0]

    wr  = len(wins) / len(closed) * 100
    exp = closed["pnl_pct"].mean()
    gp  = wins["pnl_pct"].sum() if len(wins) else 0.0
    gl  = abs(losses["pnl_pct"].sum()) if len(losses) else 1e-9
    pf  = gp / gl

    print(f"\n{'='*56}")
    print(f"  T2  |  {label}")
    print(f"{'='*56}")
    print(f"  Period           : {period[0]} → {period[1]}")
    print(f"  Closed trades    : {len(closed)}  ({len(t)-len(closed)} still open)")
    print(f"  Trades / year    : {len(closed)/n_years:.1f}")
    print(f"  Win rate         : {wr:.1f}%")
    print(f"  Avg win          : +{wins['pnl_pct'].mean():.2f}%" if len(wins) else "  Avg win         : n/a")
    print(f"  Avg loss         : {losses['pnl_pct'].mean():.2f}%" if len(losses) else "  Avg loss         : n/a")
    print(f"  Expectancy       : {exp:+.2f}%")
    print(f"  Profit factor    : {pf:.2f}")
    print(f"{'='*56}")


def yearly_breakdown(trades):
    closed = trades[trades["outcome"] != "OPEN"].copy()
    if closed.empty: return
    closed["year"] = closed["signal_date"].dt.year
    print("\n  Year-by-year breakdown (closed trades):")
    print(f"  {'Year':>4}  {'#':>4}  {'WR%':>6}  {'Exp%':>6}  {'PF':>5}")
    for yr, g in closed.groupby("year"):
        w  = g[g["pnl_pct"] > 0]
        wr = len(w) / len(g) * 100 if len(g) else 0
        ex = g["pnl_pct"].mean()
        gp = w["pnl_pct"].sum()
        gl = abs(g[g["pnl_pct"] <= 0]["pnl_pct"].sum()) or 1e-9
        pf = gp / gl
        print(f"  {yr:>4}  {len(g):>4}  {wr:>6.1f}  {ex:>+6.2f}  {pf:>5.2f}")


def top_trades(trades, n=20):
    closed = trades[trades["outcome"] != "OPEN"].copy()
    if closed.empty: return
    print(f"\n  Top {n} trades by P&L:")
    print(f"  {'Date':>10}  {'Ticker':>6}  {'Entry':>7}  {'Exit':>7}  {'P&L%':>6}  {'Outcome':>8}")
    for _, r in closed.nlargest(n, "pnl_pct").iterrows():
        print(f"  {str(r['signal_date'])[:10]:>10}  {r['ticker']:>6}  "
              f"{r['entry_open']:>7.2f}  {r['exit_px']:>7.2f}  "
              f"{r['pnl_pct']:>+6.1f}%  {r['outcome']:>8}")


# ── MAIN ──────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()

    tickers  = get_sp500_tickers()
    all_data = download_all(tickers)
    spy_close = get_spy()

    print("\nBuilding price panels …")
    close  = build_panel(all_data, "Close")
    open_  = build_panel(all_data, "Open")
    high   = build_panel(all_data, "High")
    low    = build_panel(all_data, "Low")
    volume = build_panel(all_data, "Volume")

    print(f"  Panel shape: {close.shape}  ({close.shape[1]} tickers × {close.shape[0]} dates)")

    # Generate & filter signals
    raw   = generate_signals(close, open_, high, low, volume, spy_close)
    sigs  = apply_cooldown(raw)
    trades = simulate_trades(sigs, high, low, close)

    if trades.empty:
        print("No trades generated — check download."); return

    trades.to_csv(OUT_CSV, index=False)
    print(f"\nFull trade log → {OUT_CSV}  ({len(trades)} rows)")

    # Results
    stats(trades, "Full history",   FULL_PERIOD)
    stats(trades, "5-year (2021+)", SUB_PERIOD)
    yearly_breakdown(trades)
    top_trades(trades, 20)

    print(f"\n  Run time: {(time.time()-t0)/60:.1f} min")
    print("\n  Benchmark (survivorship-bias-free desktop run):")
    print("  Full 20yr : ~63 tr/yr · 46.3% WR · +3.88% exp · PF 1.72")
    print("  5yr       : ~80 tr/yr · 42.4% WR · +2.73% exp · PF 1.47")
    print("  (cloud run uses current members → slight upward bias expected)")


if __name__ == "__main__":
    main()
