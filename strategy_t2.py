"""
Volume-Breakout Swing Strategy — T2
====================================
T2 = core + SPY > MA200 + new 52-week high

Core filters:
  1. Point-in-time S&P 500 member on signal day
  2. Volume > 2× 50-day avg (avg window excludes signal day)
  3. Close-to-close move in [5%, 50%]
  4. Close > MA21, MA50, MA200  (uptrend)
  5. Gap ≥ 3%  (signal-day open vs prior close)
  6. 15-day cooldown per ticker; no overlapping positions

T2 extras:
  7. SPY close > SPY MA200  (bull regime)
  8. Close ≥ 52-week high  (new 52wk high on signal day)

Execution:
  Enter: next-day open
  Stop : -10%  (first hit intraday wins; tie → stop)
  Target: +20%
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1.  CONFIG
# ---------------------------------------------------------------------------
DATA_DIR = Path(".")          # override with --data /path/to/cache if needed

STOP_PCT   = 0.10
TARGET_PCT = 0.20
VOL_MULT   = 2.0              # T2: 2×  (T3 would be 4×)
VOL_WINDOW = 50
MA_WINDOWS = [21, 50, 200]
GAP_MIN    = 0.03
MOVE_MIN   = 0.05
MOVE_MAX   = 0.50
COOLDOWN   = 15               # calendar days
WK52       = 252              # trading-day window for 52-wk high

FULL_PERIOD = ("2005-01-01", "2026-03-31")
SUB_PERIOD  = ("2021-01-01", "2026-03-31")   # 5-yr forward estimate


# ---------------------------------------------------------------------------
# 2.  DATA LOADING
# ---------------------------------------------------------------------------

def load_parquet(stem: str) -> pd.DataFrame:
    for suffix in [".parquet", ".pq", ".feather"]:
        p = DATA_DIR / (stem + suffix)
        if p.exists():
            return pd.read_parquet(p) if suffix != ".feather" else pd.read_feather(p)
    raise FileNotFoundError(f"Cannot find {stem}{{.parquet,.pq,.feather}} in {DATA_DIR}")


def load_data():
    print("Loading data …")
    close  = load_parquet("cache_prices")
    open_  = load_parquet("cache_ohlc")
    high   = load_parquet("cache_high")
    low    = load_parquet("cache_low")
    volume = load_parquet("cache_volume")
    spy    = load_parquet("cache_spy")

    with open(DATA_DIR / "cache_members.pkl", "rb") as f:
        members = pickle.load(f)   # dict[date → set[ticker]] or DataFrame

    # Normalise index to DatetimeIndex
    for df in [close, open_, high, low, volume, spy]:
        df.index = pd.to_datetime(df.index)

    # SPY series (single column or already a Series)
    spy_close = spy.squeeze() if isinstance(spy, pd.DataFrame) else spy
    spy_close.index = pd.to_datetime(spy_close.index)

    print(f"  Tickers : {close.shape[1]}")
    print(f"  Dates   : {close.index[0].date()} → {close.index[-1].date()}")
    return close, open_, high, low, volume, spy_close, members


# ---------------------------------------------------------------------------
# 3.  PRE-COMPUTE INDICATORS  (vectorised)
# ---------------------------------------------------------------------------

def build_indicators(close, open_, volume, spy_close):
    print("Computing indicators …")

    prev_close = close.shift(1)

    # Moving averages
    ma = {w: close.rolling(w, min_periods=w).mean() for w in MA_WINDOWS}

    # Volume: 50-day average excluding signal day  → shift(1) then rolling
    vol_avg = volume.shift(1).rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean()

    # Close-to-close return on signal day
    ret = close / prev_close - 1

    # Gap: signal-day open vs prior close
    gap = open_ / prev_close - 1

    # 52-week high: close ≥ max over prior WK52 trading days
    rolling_high = close.shift(1).rolling(WK52, min_periods=WK52).max()

    # SPY MA200
    spy_ma200 = spy_close.rolling(200, min_periods=200).mean()

    return prev_close, ma, vol_avg, ret, gap, rolling_high, spy_ma200


# ---------------------------------------------------------------------------
# 4.  SIGNAL GENERATION
# ---------------------------------------------------------------------------

def is_member(date, ticker, members):
    """Return True if ticker was in S&P 500 on `date` (point-in-time)."""
    if isinstance(members, pd.DataFrame):
        # Assume boolean DataFrame: rows=dates, cols=tickers
        if date in members.index and ticker in members.columns:
            return bool(members.loc[date, ticker])
        return False
    # dict[date → set] or dict[date → list]
    key = date
    if key not in members:
        # try nearest prior date
        prior = [d for d in members if d <= date]
        if not prior:
            return False
        key = max(prior)
    return ticker in members[key]


def generate_signals(close, open_, high, low, volume, spy_close, members):
    prev_close, ma, vol_avg, ret, gap, rolling_high, spy_ma200 = \
        build_indicators(close, open_, volume, spy_close)

    print("Scanning for T2 signals …")
    signals = []   # (signal_date, ticker, signal_close, next_open)

    dates = close.index
    tickers = close.columns.tolist()

    for i, date in enumerate(dates):
        if i < 1:
            continue
        if i + 1 >= len(dates):
            break   # need next-day open

        next_date = dates[i + 1]

        # --- regime filter (SPY > MA200) ---
        spy_val  = spy_close.loc[date]
        spy_ma   = spy_ma200.loc[date]
        if pd.isna(spy_val) or pd.isna(spy_ma) or spy_val <= spy_ma:
            continue

        for tkr in tickers:
            try:
                c   = close.at[date, tkr]
                o   = open_.at[date, tkr]
                v   = volume.at[date, tkr]
                r   = ret.at[date, tkr]
                g   = gap.at[date, tkr]
                va  = vol_avg.at[date, tkr]
                rh  = rolling_high.at[date, tkr]
                pc  = prev_close.at[date, tkr]

                ma21  = ma[21].at[date, tkr]
                ma50  = ma[50].at[date, tkr]
                ma200 = ma[200].at[date, tkr]

                nxt_o = open_.at[next_date, tkr]
            except KeyError:
                continue

            if any(pd.isna(x) for x in [c, o, v, r, g, va, rh, pc,
                                          ma21, ma50, ma200, nxt_o]):
                continue

            # Core filters
            if not is_member(date, tkr, members):       continue
            if v <= VOL_MULT * va:                       continue
            if not (MOVE_MIN <= r <= MOVE_MAX):          continue
            if c <= ma21 or c <= ma50 or c <= ma200:     continue
            if g < GAP_MIN:                              continue

            # T2 extras
            if c < rh:                                   continue   # not new 52wk high

            signals.append({
                "signal_date": date,
                "entry_date" : next_date,
                "ticker"     : tkr,
                "signal_close": c,
                "entry_open" : nxt_o,
                "vol_ratio"  : v / va,
                "ret_pct"    : r * 100,
                "gap_pct"    : g * 100,
            })

    df = pd.DataFrame(signals)
    print(f"  Raw signals (before cooldown): {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 5.  COOLDOWN FILTER
# ---------------------------------------------------------------------------

def apply_cooldown(signals: pd.DataFrame) -> pd.DataFrame:
    """15-day per-ticker cooldown; chronological, no overlapping positions."""
    if signals.empty:
        return signals

    signals = signals.sort_values("signal_date").reset_index(drop=True)
    last_entry: dict[str, pd.Timestamp] = {}
    keep = []

    for _, row in signals.iterrows():
        tkr  = row["ticker"]
        sdate = row["signal_date"]
        if tkr in last_entry:
            if (sdate - last_entry[tkr]).days < COOLDOWN:
                continue
        keep.append(row)
        last_entry[tkr] = sdate

    df = pd.DataFrame(keep).reset_index(drop=True)
    print(f"  After cooldown           : {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 6.  TRADE SIMULATION
# ---------------------------------------------------------------------------

def simulate_trades(signals: pd.DataFrame, high: pd.DataFrame,
                    low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """
    For each signal: enter at entry_open, check each subsequent bar's H/L
    until stop (-10%) or target (+20%) is hit.  Tie same bar → stop.
    """
    if signals.empty:
        return pd.DataFrame()

    print("Simulating trades …")
    results = []
    dates = high.index

    for _, row in signals.iterrows():
        tkr       = row["ticker"]
        entry_dt  = row["entry_date"]
        entry_px  = row["entry_open"]

        if pd.isna(entry_px) or entry_px <= 0:
            continue

        stop_px   = entry_px * (1 - STOP_PCT)
        target_px = entry_px * (1 + TARGET_PCT)

        # Find bars from entry date onward
        try:
            start_idx = dates.get_loc(entry_dt)
        except KeyError:
            continue

        outcome = None
        exit_date = None
        exit_px   = None
        bars_held = 0

        for j in range(start_idx, len(dates)):
            bar_date = dates[j]
            try:
                bar_h = high.at[bar_date, tkr]
                bar_l = low.at[bar_date, tkr]
                bar_c = close.at[bar_date, tkr]
            except KeyError:
                break
            if pd.isna(bar_h) or pd.isna(bar_l):
                break

            bars_held += 1
            hit_stop   = bar_l <= stop_px
            hit_target = bar_h >= target_px

            if hit_stop and hit_target:
                outcome  = "STOP"      # conservative: stop wins on tie
                exit_px  = stop_px
                exit_date = bar_date
                break
            elif hit_stop:
                outcome  = "STOP"
                exit_px  = stop_px
                exit_date = bar_date
                break
            elif hit_target:
                outcome  = "TARGET"
                exit_px  = target_px
                exit_date = bar_date
                break
        else:
            # Position still open at end of data
            last_valid = dates[min(start_idx + bars_held, len(dates) - 1)]
            try:
                exit_px = close.at[last_valid, tkr]
            except KeyError:
                exit_px = entry_px
            outcome   = "OPEN"
            exit_date = last_valid

        if outcome is None:
            continue

        pnl_pct = (exit_px / entry_px - 1) * 100

        results.append({
            **row.to_dict(),
            "stop_px"   : stop_px,
            "target_px" : target_px,
            "exit_date" : exit_date,
            "exit_px"   : exit_px,
            "outcome"   : outcome,
            "pnl_pct"   : pnl_pct,
            "bars_held" : bars_held,
        })

    df = pd.DataFrame(results)
    print(f"  Simulated trades: {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 7.  STATS
# ---------------------------------------------------------------------------

def stats(trades: pd.DataFrame, label: str, period: tuple[str, str]) -> dict:
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    t = trades[
        (trades["signal_date"] >= start) &
        (trades["signal_date"] <= end)
    ].copy()

    closed = t[t["outcome"] != "OPEN"]
    if closed.empty:
        print(f"\n{label}: no closed trades in {period[0]}–{period[1]}")
        return {}

    n_years = (min(end, trades["signal_date"].max()) - start).days / 365.25
    wins    = closed[closed["pnl_pct"] > 0]
    losses  = closed[closed["pnl_pct"] <= 0]

    win_rate = len(wins) / len(closed) * 100
    avg_win  = wins["pnl_pct"].mean()   if len(wins)   else 0.0
    avg_loss = losses["pnl_pct"].mean() if len(losses) else 0.0
    expectancy = closed["pnl_pct"].mean()

    gross_profit = wins["pnl_pct"].sum()   if len(wins)   else 0.0
    gross_loss   = abs(losses["pnl_pct"].sum()) if len(losses) else 1e-9
    profit_factor = gross_profit / gross_loss if gross_loss else float("inf")

    trades_per_yr = len(closed) / n_years if n_years else 0

    open_ct = len(t[t["outcome"] == "OPEN"])

    result = {
        "period"        : f"{period[0]} → {period[1]}",
        "trades_closed" : len(closed),
        "open_pos"      : open_ct,
        "trades_per_yr" : trades_per_yr,
        "win_rate_pct"  : win_rate,
        "avg_win_pct"   : avg_win,
        "avg_loss_pct"  : avg_loss,
        "expectancy_pct": expectancy,
        "profit_factor" : profit_factor,
    }

    # --- pretty print ---
    print(f"\n{'='*55}")
    print(f"  T2  |  {label}")
    print(f"{'='*55}")
    print(f"  Period          : {period[0]} → {period[1]}")
    print(f"  Closed trades   : {len(closed)}  ({open_ct} still open)")
    print(f"  Trades / year   : {trades_per_yr:.1f}")
    print(f"  Win rate        : {win_rate:.1f}%")
    print(f"  Avg win         : +{avg_win:.2f}%")
    print(f"  Avg loss        : {avg_loss:.2f}%")
    print(f"  Expectancy      : {expectancy:+.2f}%")
    print(f"  Profit factor   : {profit_factor:.2f}")
    print(f"{'='*55}")

    return result


def yearly_breakdown(trades: pd.DataFrame):
    closed = trades[trades["outcome"] != "OPEN"].copy()
    if closed.empty:
        return
    closed["year"] = closed["signal_date"].dt.year
    print("\n  Year-by-year (closed trades only):")
    print(f"  {'Year':>4}  {'#':>4}  {'WR%':>6}  {'Exp%':>6}  {'PF':>5}")
    for yr, g in closed.groupby("year"):
        w  = g[g["pnl_pct"] > 0]
        wr = len(w) / len(g) * 100
        ex = g["pnl_pct"].mean()
        gp = w["pnl_pct"].sum()
        gl = abs(g[g["pnl_pct"] <= 0]["pnl_pct"].sum()) or 1e-9
        pf = gp / gl
        print(f"  {yr:>4}  {len(g):>4}  {wr:>6.1f}  {ex:>+6.2f}  {pf:>5.2f}")


# ---------------------------------------------------------------------------
# 8.  MAIN
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="T2 Volume-Breakout Backtest")
    parser.add_argument("--data", default=".", help="Directory containing parquet caches")
    parser.add_argument("--out",  default="t2_trades.csv", help="Output CSV path")
    args = parser.parse_args()

    global DATA_DIR
    DATA_DIR = Path(args.data)

    close, open_, high, low, volume, spy_close, members = load_data()

    raw_signals = generate_signals(close, open_, high, low, volume, spy_close, members)
    if raw_signals.empty:
        print("No signals found — check data paths.")
        sys.exit(1)

    signals = apply_cooldown(raw_signals)
    trades  = simulate_trades(signals, high, low, close)

    if trades.empty:
        print("No trades simulated.")
        sys.exit(1)

    # Save full trade log
    trades.to_csv(args.out, index=False)
    print(f"\nTrade log saved → {args.out}")

    # Stats
    stats(trades, "Full 20-year",  FULL_PERIOD)
    stats(trades, "5-year (2021+)", SUB_PERIOD)
    yearly_breakdown(trades)

    # Benchmark vs expected from context doc
    print("\n  Expected (from research doc):")
    print("  Full 20yr: ~63 tr/yr · 46.3% WR · +3.88% exp · PF 1.72")
    print("  5yr      : ~80 tr/yr · 42.4% WR · +2.73% exp · PF 1.47")


if __name__ == "__main__":
    main()
