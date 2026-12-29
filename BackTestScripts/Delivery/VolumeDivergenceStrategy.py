"""
Delivery (CNC) backtest of the volume divergence strategy over
resources/stocks.json. See strategy/volume_divergence_strategy.py for the rules.

Run from the repository root:
    python -m BackTestScripts.Delivery.VolumeDivergenceStrategy
"""

import csv
import os
from dataclasses import asdict
from datetime import datetime, timedelta

from breeze_connect import BreezeConnect
from dotenv import load_dotenv

from resources.resource_loader import load_all_stocks, load_stocks
from services.candle_cache import CandleCache
from strategy.volume_divergence_strategy import VolumeDivergenceStrategy

# ── Configuration ─────────────────────────────────────────────────────────────

STOCK_GROUP = None            # e.g. "banking"; None = all groups
START_DATE  = "01-Jan-2024"
END_DATE    = "30-Nov-2026"
WARMUP_DAYS = 180             # extra history so indicators/pivots exist at START_DATE

PARAMS = dict(
    fast_length=5,
    slow_length=8,
    pivot_left=5,
    pivot_right=5,
    max_pivot_gap=60,
    stop_loss_pct=8.0,
    capital=100_000,          # ₹ per trade
    cost_pct=0.12,            # approx. delivery charges per side
    volume_trend_filter=False,
)

REPORT_CSV = "volume_divergence_summary.csv"
TRADES_CSV = "volume_divergence_trades.csv"


def fetch_daily(breeze, cache, stock_code, exchange_code, start, end) -> list[dict]:
    def fetch():
        candles, chunk_start = [], start
        while chunk_start <= end:  # Breeze caps the candles returned per request
            chunk_end = min(chunk_start + timedelta(days=364), end)
            resp = breeze.get_historical_data_v2(
                interval="1day", from_date=chunk_start, to_date=chunk_end,
                stock_code=stock_code, exchange_code=exchange_code,
                product_type="cash",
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


def resolve_breeze_code(breeze, stock_code, exchange_code) -> str:
    try:
        resp = breeze.get_names(exchange_code=exchange_code, stock_code=stock_code)
        return resp.get("isec_stock_code") or stock_code
    except Exception:
        return stock_code


def summarise(symbol, trades) -> dict:
    wins = sum(t.pnl > 0 for t in trades)
    n = len(trades)
    return {
        "symbol": symbol,
        "trades": n,
        "wins": wins,
        "win_rate": round(wins / n * 100, 1) if n else 0.0,
        "total_pnl": round(sum(t.pnl for t in trades), 2),
        "avg_return_pct": round(sum(t.return_pct for t in trades) / n, 2) if n else 0.0,
        "avg_holding_days": round(sum(t.holding_days for t in trades) / n, 1) if n else 0.0,
        "error": "",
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
    load_dotenv()
    breeze = BreezeConnect(api_key=os.getenv("BREEZE_API_KEY"))
    breeze.generate_session(
        api_secret=os.getenv("BREEZE_API_SECRET"),
        session_token=os.getenv("BREEZE_SESSION_TOKEN"),
    )

    symbols = load_stocks(STOCK_GROUP) if STOCK_GROUP else load_all_stocks()
    trade_from = datetime.strptime(START_DATE, "%d-%b-%Y")
    fetch_from = trade_from - timedelta(days=WARMUP_DAYS)
    end = datetime.strptime(END_DATE, "%d-%b-%Y").replace(hour=23, minute=59, second=59)

    cache = CandleCache()
    strategy = VolumeDivergenceStrategy(**PARAMS)
    summaries, trade_rows = [], []

    for symbol in symbols:
        exchange_code, rest = symbol.split(":", 1)
        stock_code = rest.removesuffix("-EQ")
        try:
            stock_code = resolve_breeze_code(breeze, stock_code, exchange_code)
            candles = fetch_daily(breeze, cache, stock_code, exchange_code, fetch_from, end)
            if not candles:
                raise ValueError("No historical data returned")
            trades = strategy.run_backtest(candles, trade_from=trade_from.date())
        except Exception as exc:
            print(f"  [ERROR] {symbol}: {exc}")
            summaries.append({**summarise(symbol, []), "error": str(exc)})
            continue
        summaries.append(summarise(symbol, trades))
        trade_rows += [{"symbol": symbol, **asdict(t)} for t in trades]

    summaries.sort(key=lambda s: s["total_pnl"], reverse=True)

    print(f"\n  VOLUME DIVERGENCE — DELIVERY BACKTEST  {START_DATE} → {END_DATE}\n")
    print(f"{'Symbol':<22}{'Trades':>7}{'Wins':>6}{'Win%':>7}{'Net PnL':>13}{'Avg Ret%':>10}{'Avg Days':>10}")
    for s in summaries:
        if not s["error"]:
            print(f"{s['symbol']:<22}{s['trades']:>7}{s['wins']:>6}{s['win_rate']:>7.1f}"
                  f"{s['total_pnl']:>13.2f}{s['avg_return_pct']:>10.2f}{s['avg_holding_days']:>10.1f}")
    n = len(trade_rows)
    wins = sum(t["pnl"] > 0 for t in trade_rows)
    print(f"\n  Trades: {n} | Win rate: {wins / n * 100 if n else 0:.1f}% | "
          f"Net PnL: {sum(t['pnl'] for t in trade_rows):.2f} | "
          f"Failed symbols: {sum(bool(s['error']) for s in summaries)}\n")

    write_csv(REPORT_CSV, summaries)
    write_csv(TRADES_CSV, trade_rows)


if __name__ == "__main__":
    main()
