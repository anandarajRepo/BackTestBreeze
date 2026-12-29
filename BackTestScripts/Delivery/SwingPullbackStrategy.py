"""
Delivery (CNC) swing backtest over resources/stocks.json.
See strategy/swing_pullback_strategy.py for the rules.

Run from the repository root:
    python -m BackTestScripts.Delivery.SwingPullbackStrategy                  # Breeze data
    python -m BackTestScripts.Delivery.SwingPullbackStrategy --source yahoo   # no credentials
"""

import argparse
import csv
import json
import os
import urllib.parse
import urllib.request
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from resources.resource_loader import load_all_stocks, load_stocks
from services.candle_cache import CandleCache
from strategy.swing_pullback_strategy import SwingPullbackStrategy

# ── Configuration ─────────────────────────────────────────────────────────────

STOCK_GROUP = None            # e.g. "banking"; None = all groups
START_DATE  = "01-Jan-2022"
END_DATE    = "24-Dec-2026"
WARMUP_DAYS = 400             # calendar days, enough for the 200-bar SMA

PARAMS = dict(
    fast_ema=20,
    slow_ema=50,
    trend_sma=200,
    atr_length=14,
    pullback_lookback=3,
    momentum_length=63,
    stop_atr=2.0,
    trail_atr=3.0,
    max_bars=15,
    initial_capital=1_000_000,
    max_positions=10,
    risk_pct=1.0,
    cost_pct=0.12,            # approx. delivery charges per side
)

SUMMARY_CSV = "swing_pullback_summary.csv"
TRADES_CSV  = "swing_pullback_trades.csv"
EQUITY_CSV  = "swing_pullback_equity.csv"

# Breeze code -> NSE ticker, where they differ (used by --source yahoo).
NSE_TICKERS = {
    "INDPAI": "INDIGO", "MAHMAH": "M&M", "BAAUTO": "BAJAJ-AUTO", "EICMOT": "EICHERMOT",
    "TVSMOT": "TVSMOTOR", "HDFBAN": "HDFCBANK", "ICIBAN": "ICICIBANK", "AXIBAN": "AXISBANK",
    "KOTMAH": "KOTAKBANK", "STABAN": "SBIN", "INDGAS": "IGL", "MAHGAS": "MGL",
    "GUJGA": "GUJGASLTD", "PETLNG": "PETRONET", "HINAER": "HAL", "BHAELE": "BEL",
    "MAZDOC": "MAZDOCK", "DATPAT": "DATAPATTNS", "STETEC": "STLTECH", "INFTEC": "INFY",
    "HCLTEC": "HCLTECH", "TECMAH": "TECHM", "TITIND": "TITAN", "KALJEW": "KALYANKJIL",
    "PCJEW": "PCJEWELLER", "PNGADG": "PNGJL", "THAJEW": "THANGAMAYL", "SENGOL": "SENCO",
    "SKYGOL": "SKYGOLD", "GOLINT": "GOLDIAM", "OILIND": "OIL", "INDOIL": "IOC",
    "BHAPET": "BPCL", "HINPET": "HINDPETRO", "ASIPAI": "ASIANPAINT", "BERPAI": "BERGEPAINT",
    "KANNER": "KANSAINER", "SUNPHA": "SUNPHARMA", "DIVLAB": "DIVISLAB", "ADAGRE": "ADANIGREEN",
    "TATPOW": "TATAPOWER", "EIDPAR": "EIDPARRY", "BALCHI": "BALRAMCHIN", "TRIENG": "TRIVENI",
    "CEAT": "CEATLTD", "MRFTYR": "MRF", "APOTYR": "APOLLOTYRE", "BALIND": "BALKRISIND",
}


def breeze_fetcher(cache):
    from breeze_connect import BreezeConnect
    from dotenv import load_dotenv

    load_dotenv()
    breeze = BreezeConnect(api_key=os.getenv("BREEZE_API_KEY"))
    breeze.generate_session(
        api_secret=os.getenv("BREEZE_API_SECRET"),
        session_token=os.getenv("BREEZE_SESSION_TOKEN"),
    )

    def fetch_symbol(symbol, start, end):
        exchange_code, rest = symbol.split(":", 1)
        stock_code = rest.removesuffix("-EQ")
        try:
            resp = breeze.get_names(exchange_code=exchange_code, stock_code=stock_code)
            stock_code = resp.get("isec_stock_code") or stock_code
        except Exception:
            pass

        def fetch():
            candles, chunk_start = [], start
            while chunk_start <= end:  # Breeze caps the candles returned per request
                chunk_end = min(chunk_start + timedelta(days=364), end)
                resp = breeze.get_historical_data_v2(
                    interval="1day", from_date=chunk_start, to_date=chunk_end,
                    stock_code=stock_code, exchange_code=exchange_code, product_type="cash",
                )
                if resp.get("Error"):
                    raise ValueError(resp["Error"])
                candles += resp.get("Success") or []
                chunk_start = chunk_end + timedelta(days=1)
            return sorted(candles, key=lambda c: c["datetime"])

        return cache.get_or_fetch(
            fetch, stock_code=stock_code, exchange_code=exchange_code,
            interval="1day", start=start, end=end,
        )

    return fetch_symbol


def yahoo_fetcher(cache):
    """Daily candles from Yahoo Finance, split-adjusted (dividends not added back)."""

    def fetch_symbol(symbol, start, end):
        code = symbol.split(":", 1)[1].removesuffix("-EQ")
        ticker = NSE_TICKERS.get(code, code) + ".NS"

        def fetch():
            query = urllib.parse.urlencode({
                "period1": int(start.replace(tzinfo=timezone.utc).timestamp()),
                "period2": int(end.replace(tzinfo=timezone.utc).timestamp()),
                "interval": "1d",
            })
            request = urllib.request.Request(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?{query}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.load(response)["chart"]["result"][0]
            quote = result["indicators"]["quote"][0]
            offset = result["meta"].get("gmtoffset", 19800)
            candles = []
            for i, stamp in enumerate(result.get("timestamp") or []):
                row = {k: quote[k][i] for k in ("open", "high", "low", "close", "volume")}
                if None in (row["open"], row["high"], row["low"], row["close"]):
                    continue
                day = datetime.fromtimestamp(stamp + offset, timezone.utc).date()
                candles.append({"datetime": day.isoformat(), **row})
            return candles

        return cache.get_or_fetch(
            fetch, stock_code=ticker, exchange_code="YAHOO",
            interval="1day", start=start, end=end,
        )

    return fetch_symbol


def large_gaps(candles, threshold=0.35) -> list[str]:
    """Dates that open far from the prior close: usually an unadjusted split/bonus."""
    return [
        str(cur["datetime"])[:10]
        for prev, cur in zip(candles, candles[1:])
        if abs(float(cur["open"]) / float(prev["close"]) - 1) > threshold
    ]


def performance(trades, curve, initial_capital) -> dict:
    final = curve[-1][1] if curve else initial_capital
    peak, max_dd = initial_capital, 0.0
    for _, equity in curve:
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
    years = (curve[-1][0] - curve[0][0]).days / 365.25 if len(curve) > 1 else 0
    gains = sum(t.pnl for t in trades if t.pnl > 0)
    losses = -sum(t.pnl for t in trades if t.pnl < 0)
    n = len(trades)
    return {
        "Final equity": f"{final:,.0f}",
        "Total return": f"{(final / initial_capital - 1) * 100:.2f}%",
        "CAGR": f"{((final / initial_capital) ** (1 / years) - 1) * 100:.2f}%" if years else "n/a",
        "Max drawdown": f"{max_dd * 100:.2f}%",
        "Trades": n,
        "Win rate": f"{sum(t.pnl > 0 for t in trades) / n * 100:.1f}%" if n else "n/a",
        "Profit factor": f"{gains / losses:.2f}" if losses else "n/a",
        "Avg R": f"{sum(t.r_multiple for t in trades) / n:.2f}" if n else "n/a",
        "Avg holding days": f"{sum(t.holding_days for t in trades) / n:.1f}" if n else "n/a",
    }


def write_csv(path, rows) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved → {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Swing pullback delivery backtest")
    parser.add_argument("--source", choices=["breeze", "yahoo"], default="breeze")
    args = parser.parse_args()

    symbols = load_stocks(STOCK_GROUP) if STOCK_GROUP else load_all_stocks()
    trade_from = datetime.strptime(START_DATE, "%d-%b-%Y")
    fetch_from = trade_from - timedelta(days=WARMUP_DAYS)
    end = datetime.strptime(END_DATE, "%d-%b-%Y").replace(hour=23, minute=59, second=59)

    cache = CandleCache()
    fetch_symbol = {"breeze": breeze_fetcher, "yahoo": yahoo_fetcher}[args.source](cache)

    data, failed = {}, {}
    for symbol in symbols:
        try:
            candles = fetch_symbol(symbol, fetch_from, end)
            if not candles:
                raise ValueError("No historical data returned")
        except Exception as exc:
            print(f"  [ERROR] {symbol}: {exc}")
            failed[symbol] = str(exc)
            continue
        data[symbol] = candles
        if gaps := large_gaps(candles):
            print(f"  [CHECK] {symbol}: price gap over 35% on {', '.join(gaps)} (unadjusted split/bonus?)")
    if not data:
        raise SystemExit("No data for any symbol; nothing to backtest.")

    strategy = SwingPullbackStrategy(**PARAMS)
    trades, curve = strategy.run_backtest(data, trade_from=trade_from.date())
    if not curve:
        raise SystemExit("No candles on or after START_DATE.")

    summaries = []
    for symbol in symbols:
        mine = [t for t in trades if t.symbol == symbol]
        n = len(mine)
        summaries.append({
            "symbol": symbol,
            "trades": n,
            "win_rate": round(sum(t.pnl > 0 for t in mine) / n * 100, 1) if n else 0.0,
            "total_pnl": round(sum(t.pnl for t in mine), 2),
            "avg_return_pct": round(sum(t.return_pct for t in mine) / n, 2) if n else 0.0,
            "error": failed.get(symbol, ""),
        })
    summaries.sort(key=lambda s: s["total_pnl"], reverse=True)

    print(f"\n  SWING PULLBACK — DELIVERY BACKTEST  {curve[0][0]} → {curve[-1][0]}  ({args.source})\n")
    print(f"{'Symbol':<22}{'Trades':>7}{'Win%':>7}{'Net PnL':>13}{'Avg Ret%':>10}")
    for s in summaries:
        if not s["error"]:
            print(f"{s['symbol']:<22}{s['trades']:>7}{s['win_rate']:>7.1f}"
                  f"{s['total_pnl']:>13.2f}{s['avg_return_pct']:>10.2f}")
    print()
    for key, value in performance(trades, curve, strategy.initial_capital).items():
        print(f"  {key:<18}{value}")
    print(f"  {'Symbols tested':<18}{len(data)}/{len(symbols)}\n")

    write_csv(SUMMARY_CSV, summaries)
    write_csv(TRADES_CSV, [asdict(t) for t in trades])
    write_csv(EQUITY_CSV, [{"date": d, "equity": round(e, 2)} for d, e in curve])


if __name__ == "__main__":
    main()
