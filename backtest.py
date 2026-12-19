import os
import math
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION (Martin Luk NSE Rules)
# ==========================================
CONFIG = {
    "INITIAL_CAPITAL": 100000.0,       # ₹1,00,000 starting capital
    "RISK_PER_TRADE": 0.005,           # 0.5% portfolio risk per trade
    "MAX_POSITION_PCT": 0.25,          # Max 25% capital per stock (gap-down safety)
    "MAX_OPEN_POSITIONS": 5,           # Max concurrent trades
    "SLIPPAGE_AND_COSTS": 0.0015,      # 0.15% per side (STT + brokerage + slippage)

    # Stock & Setup Filters
    "MIN_ADR_PCT": 4.0,                # Average Daily Range >= 4%
    "MIN_TURNOVER_INR": 15_00_00_000,  # Min ₹15 Cr daily avg turnover
    "MIN_3M_RETURN_PCT": 20.0,         # Leader filter: 3M return >= 20%
    "MAX_SL_WIDTH_PCT": 4.0,           # Skip trade if SL > 4% away
    "MIN_SL_WIDTH_PCT": 1.0,           # Avoid noise stops < 1%

    # Exit Rules
    "PARTIAL_BOOK_R": 3.0,             # 3R profit par partial booking
    "PARTIAL_BOOK_QTY": 0.25,          # 25% quantity book into strength
    "BIG_WINNER_R": 5.0,               # 5R+ par 9 EMA se 21 EMA trail par shift

    # Backtest Window
    "YEARS": 3,                        # Last 3 years EOD data
    "NIFTY500_CSV": "nifty500.csv",    # Local CSV (optional)
}

# Fallback liquid NSE stocks agar nifty500.csv na ho aur NSE URL block ho jaye
FALLBACK_TICKERS = [
    "TRENT.NS", "BEL.NS", "HAL.NS", "MAZDOCK.NS", "COCHINSHIP.NS",
    "RVNL.NS", "IRFC.NS", "PFC.NS", "RECLTD.NS", "TATAPOWER.NS",
    "DIXON.NS", "KPITTECH.NS", "PERSISTENT.NS", "COFORGE.NS", "LTIM.NS",
    "ZOMATO.NS", "POLICYBZR.NS", "ANGELONE.NS", "BSE.NS", "CDSL.NS",
    "MCX.NS", "SUZLON.NS", "INOXWIND.NS", "KALYANKJIL.NS", "TIINDIA.NS",
    "CUMMINSIND.NS", "ABB.NS", "SIEMENS.NS", "CGPOWER.NS", "BHEL.NS",
    "SOLARINDS.NS", "ASTRAL.NS", "POLYCAB.NS", "KEI.NS", "APARINDS.NS",
    "CUPID.NS", "DATAPATTNS.NS", "MTARTECH.NS", "JIOFIN.NS", "OBEROIRLTY.NS"
]


# ==========================================
# 2. DATA LOADER
# ==========================================
def get_nifty500_tickers():
    if os.path.exists(CONFIG["NIFTY500_CSV"]):
        df = pd.read_csv(CONFIG["NIFTY500_CSV"])
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        return [f"{str(s).strip()}.NS" for s in df[col].dropna().unique()]

    try:
        url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
        df = pd.read_csv(url)
        return [f"{str(s).strip()}.NS" for s in df["Symbol"].dropna().unique()]
    except Exception:
        print("⚠️ Nifty 500 CSV fetch nahi hua (NSE block). Fallback 40 stocks par run ho raha hai.")
        return FALLBACK_TICKERS


def download_data(tickers, start_date, end_date):
    print(f"📥 Downloading EOD data for {len(tickers)} stocks + Nifty 50...")
    nifty = yf.download("^NSEI", start=start_date, end=end_date, progress=False, auto_adjust=True)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty["EMA21"] = nifty["Close"].ewm(span=21, adjust=False).mean()
    nifty["MARKET_OK"] = nifty["Close"] > nifty["EMA21"]

    raw = yf.download(tickers, start=start_date, end=end_date, group_by="ticker", progress=False, auto_adjust=True, threads=True)
    stock_data = {}

    for t in tickers:
        try:
            df = raw[t].copy() if len(tickers) > 1 else raw.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if len(df) < 100:
                continue

            # Indicators
            df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
            df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
            df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

            # 20-day ADR (%)
            df["DailyRangePct"] = ((df["High"] - df["Low"]) / df["Close"]) * 100.0
            df["ADR20"] = df["DailyRangePct"].rolling(20).mean()

            # Liquidity & Volume
            df["Turnover"] = df["Close"] * df["Volume"]
            df["AvgTurnover20"] = df["Turnover"].rolling(20).mean()
            df["AvgVol20"] = df["Volume"].rolling(20).mean()

            # 3-Month Momentum (Leader Filter)
            df["Ret63"] = (df["Close"] / df["Close"].shift(63) - 1.0) * 100.0

            # Tightness / Inside Day check (Previous day)
            df["PrevHigh"] = df["High"].shift(1)
            df["PrevLow"] = df["Low"].shift(1)
            df["PrevClose"] = df["Close"].shift(1)
            df["Prev2High"] = df["High"].shift(2)
            df["Prev2Low"] = df["Low"].shift(2)

            df["IsInsidePrev"] = (df["PrevHigh"] <= df["Prev2High"]) & (df["PrevLow"] >= df["Prev2Low"])
            df["IsTightPrev"] = (((df["PrevHigh"] - df["PrevLow"]) / df["PrevClose"]) * 100.0) <= (0.75 * df["ADR20"].shift(1))

            stock_data[t] = df
        except Exception:
            continue

    print(f"✅ Loaded {len(stock_data)} valid stocks.")
    return nifty, stock_data


# ==========================================
# 3. BACKTEST ENGINE
# ==========================================
def run_backtest(nifty, stock_data):
    all_dates = sorted(nifty.index)
    cash = CONFIG["INITIAL_CAPITAL"]
    positions = {}  # ticker -> dict
    trades = []
    equity_curve = []

    for date in all_dates:
        market_ok = bool(nifty.loc[date, "MARKET_OK"]) if date in nifty.index else False

        # --- A. MANAGE OPEN POSITIONS (EXITS FIRST) ---
        closed_tickers = []
        for t, pos in positions.items():
            df = stock_data[t]
            if date not in df.index:
                continue

            row = df.loc[date]
            o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
            ema9, ema21 = row["EMA9"], row["EMA21"]

            # 1. Hard Stop-Loss Check (WITH OVERNIGHT GAP-DOWN SLIPPAGE)
            if o <= pos["sl"]:
                exit_price = o * (1 - CONFIG["SLIPPAGE_AND_COSTS"])
                proceeds = pos["qty"] * exit_price
                cash += proceeds
                pnl = (exit_price - pos["entry"]) * pos["qty"]
                r_mult = (exit_price - pos["entry"]) / pos["risk_per_share"]
                trades.append({
                    "Ticker": t, "EntryDate": pos["entry_date"], "ExitDate": date,
                    "Entry": round(pos["entry"], 2), "Exit": round(exit_price, 2),
                    "Qty": pos["qty"], "PnL": round(pnl, 2), "R": round(r_mult, 2),
                    "Reason": "GapDown_SL"
                })
                closed_tickers.append(t)
                continue

            elif l <= pos["sl"]:
                exit_price = pos["sl"] * (1 - CONFIG["SLIPPAGE_AND_COSTS"])
                proceeds = pos["qty"] * exit_price
                cash += proceeds
                pnl = (exit_price - pos["entry"]) * pos["qty"]
                r_mult = (exit_price - pos["entry"]) / pos["risk_per_share"]
                trades.append({
                    "Ticker": t, "EntryDate": pos["entry_date"], "ExitDate": date,
                    "Entry": round(pos["entry"], 2), "Exit": round(exit_price, 2),
                    "Qty": pos["qty"], "PnL": round(pnl, 2), "R": round(r_mult, 2),
                    "Reason": "Hard_SL"
                })
                closed_tickers.append(t)
                continue

            # 2. Partial Profit Booking at 3R (Selling into Strength)
            target_3r = pos["entry"] + (CONFIG["PARTIAL_BOOK_R"] * pos["risk_per_share"])
            if (not pos["partial_done"]) and (h >= target_3r) and (pos["qty"] >= 4):
                book_qty = max(1, int(pos["qty"] * CONFIG["PARTIAL_BOOK_QTY"]))
                book_price = max(o, target_3r) * (1 - CONFIG["SLIPPAGE_AND_COSTS"])
                cash += book_qty * book_price
                pnl = (book_price - pos["entry"]) * book_qty
                trades.append({
                    "Ticker": t, "EntryDate": pos["entry_date"], "ExitDate": date,
                    "Entry": round(pos["entry"], 2), "Exit": round(book_price, 2),
                    "Qty": book_qty, "PnL": round(pnl, 2), "R": CONFIG["PARTIAL_BOOK_R"],
                    "Reason": "Partial_3R"
                })
                pos["qty"] -= book_qty
                pos["partial_done"] = True
                pos["sl"] = max(pos["sl"], pos["entry"])  # Move SL to Breakeven

            # 3. Trailing Exit: Close below 9 EMA (or 21 EMA if 5R+ winner)
            current_r = (c - pos["entry"]) / pos["risk_per_share"]
            trail_ema = ema21 if current_r >= CONFIG["BIG_WINNER_R"] else ema9
            trail_label = "EMA21_Trail" if current_r >= CONFIG["BIG_WINNER_R"] else "EMA9_Trail"

            if c < trail_ema:
                exit_price = c * (1 - CONFIG["SLIPPAGE_AND_COSTS"])
                cash += pos["qty"] * exit_price
                pnl = (exit_price - pos["entry"]) * pos["qty"]
                r_mult = (exit_price - pos["entry"]) / pos["risk_per_share"]
                trades.append({
                    "Ticker": t, "EntryDate": pos["entry_date"], "ExitDate": date,
                    "Entry": round(pos["entry"], 2), "Exit": round(exit_price, 2),
                    "Qty": pos["qty"], "PnL": round(pnl, 2), "R": round(r_mult, 2),
                    "Reason": trail_label
                })
                closed_tickers.append(t)

        for t in closed_tickers:
            del positions[t]

        # --- B. CALCULATE CURRENT EQUITY ---
        open_val = 0.0
        for t, pos in positions.items():
            df = stock_data[t]
            price = df.loc[date, "Close"] if date in df.index else pos["last_price"]
            pos["last_price"] = price
            open_val += pos["qty"] * price
        equity = cash + open_val
        equity_curve.append({"Date": date, "Equity": equity})

        # --- C. SCAN FOR NEW ENTRIES ---
        if not market_ok or len(positions) >= CONFIG["MAX_OPEN_POSITIONS"]:
            continue

        candidates = []
        for t, df in stock_data.items():
            if t in positions or date not in df.index:
                continue

            row = df.loc[date]
            if pd.isna(row["Ret63"]) or pd.isna(row["ADR20"]) or pd.isna(row["EMA50"]):
                continue

            # 1. Liquidity, Volatility & Trend Alignment
            if row["ADR20"] < CONFIG["MIN_ADR_PCT"]:
                continue
            if row["AvgTurnover20"] < CONFIG["MIN_TURNOVER_INR"]:
                continue
            if row["Ret63"] < CONFIG["MIN_3M_RETURN_PCT"]:
                continue
            if not (row["PrevClose"] > row["EMA9"] > row["EMA21"] > row["EMA50"]):
                continue

            # 2. Tight Base / Inside Day Yesterday + Breakout Today
            if not (row["IsInsidePrev"] or row["IsTightPrev"]):
                continue
            if row["High"] <= row["PrevHigh"]:
                continue
            if row["Volume"] < 1.2 * row["AvgVol20"]:
                continue

            # 3. Entry Price & Tight Stop-Loss Width Check
            entry_price = max(row["Open"], row["PrevHigh"]) * (1 + CONFIG["SLIPPAGE_AND_COSTS"])
            sl_price = row["Low"]
            if sl_price >= entry_price:
                continue

            sl_pct = ((entry_price - sl_price) / entry_price) * 100.0
            if not (CONFIG["MIN_SL_WIDTH_PCT"] <= sl_pct <= CONFIG["MAX_SL_WIDTH_PCT"]):
                continue

            candidates.append((row["Ret63"], t, entry_price, sl_price))

        # Rank by strongest 3M momentum (Leader priority)
        candidates.sort(reverse=True, key=lambda x: x[0])

        for _, t, entry_price, sl_price in candidates:
            if len(positions) >= CONFIG["MAX_OPEN_POSITIONS"]:
                break

            risk_per_share = entry_price - sl_price
            risk_amount = equity * CONFIG["RISK_PER_TRADE"]
            qty_by_risk = int(risk_amount // risk_per_share)

            max_alloc = min(cash, equity * CONFIG["MAX_POSITION_PCT"])
            qty_by_cap = int(max_alloc // entry_price)

            qty = min(qty_by_risk, qty_by_cap)
            if qty <= 0:
                continue

            cost = qty * entry_price
            cash -= cost
            positions[t] = {
                "entry_date": date,
                "entry": entry_price,
                "sl": sl_price,
                "risk_per_share": risk_per_share,
                "qty": qty,
                "partial_done": False,
                "last_price": entry_price
            }

    return pd.DataFrame(trades), pd.DataFrame(equity_curve)


# ==========================================
# 4. METRICS & REPORT GENERATOR
# ==========================================
def generate_report(trades_df, eq_df):
    os.makedirs("reports", exist_ok=True)
    eq_df["Peak"] = eq_df["Equity"].cummax()
    eq_df["DrawdownPct"] = ((eq_df["Equity"] - eq_df["Peak"]) / eq_df["Peak"]) * 100.0

    start_eq = CONFIG["INITIAL_CAPITAL"]
    end_eq = eq_df["Equity"].iloc[-1]
    total_ret = ((end_eq / start_eq) - 1.0) * 100.0
    days = (eq_df["Date"].iloc[-1] - eq_df["Date"].iloc[0]).days
    cagr = (((end_eq / start_eq) ** (365.0 / max(days, 1))) - 1.0) * 100.0
    max_dd = eq_df["DrawdownPct"].min()

    total_trades = len(trades_df)
    if total_trades > 0:
        wins = trades_df[trades_df["PnL"] > 0]
        losses = trades_df[trades_df["PnL"] <= 0]
        win_rate = (len(wins) / total_trades) * 100.0
        avg_r = trades_df["R"].mean()
        gross_profit = wins["PnL"].sum()
        gross_loss = abs(losses["PnL"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        gap_sl_count = (trades_df["Reason"] == "GapDown_SL").sum()
    else:
        win_rate = avg_r = profit_factor = gap_sl_count = 0

    report = f"""# Martin Luk Daily EOD Backtest Report (NSE)
**Run Date:** {datetime.now().strftime("%Y-%m-%d %H:%M IST")}

## Performance Summary
| Metric | Value |
| :--- | :--- |
| **Initial Capital** | ₹{start_eq:,.0f} |
| **Final Equity** | ₹{end_eq:,.0f} |
| **Total Return** | {total_ret:.2f}% |
| **CAGR** | {cagr:.2f}% |
| **Max Drawdown** | {max_dd:.2f}% |
| **Total Trades (incl. partials)** | {total_trades} |
| **Win Rate** | {win_rate:.2f}% |
| **Average R-Multiple** | {avg_r:.2f}R |
| **Profit Factor** | {profit_factor:.2f} |
| **Overnight Gap-Down SL Hits** | {gap_sl_count} |
"""

    with open("reports/martin_luk_backtest_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    trades_df.to_csv("reports/martin_luk_trades.csv", index=False)

    print(report)
    print("💾 Saved: reports/martin_luk_backtest_report.md & reports/martin_luk_trades.csv")


if __name__ == "__main__":
    end = datetime.now()
    start = end - timedelta(days=365 * CONFIG["YEARS"] + 120)
    tickers = get_nifty500_tickers()
    nifty, stock_data = download_data(tickers, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    trades_df, eq_df = run_backtest(nifty, stock_data)
    generate_report(trades_df, eq_df)


































































































































































































































































