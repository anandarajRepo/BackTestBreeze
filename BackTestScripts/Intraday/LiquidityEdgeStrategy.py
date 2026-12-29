"""
Liquidity Edge Portfolio Backtest — intraday liquidity sweep & reclaim on stocks

Idea: stop orders cluster just beyond the previous day's high (PDH) and low
(PDL). When price runs through one of those levels and then closes back inside,
the breakout has failed and the trade is taken in the opposite direction.

Flow — for EACH backtest day (filters use only data from earlier days):
  1. Liquidity filter: keep stocks whose average daily traded value over the
     previous LIQUIDITY_LOOKBACK_DAYS sessions is at least MIN_AVG_TURNOVER and
     whose previous close is at least MIN_PRICE. Keep the TOP_N_STOCKS most
     liquid ones.
  2. Levels: PDH and PDL from the previous daily candle.
  3. Signal, on SIGNAL_MINUTES candles built from 1-minute data:
       BUY  — price trades below PDL, then within MAX_RECLAIM_CANDLES a green
              candle closes back above PDL with relative volume >= MIN_RVOL.
       SELL — the mirror image at PDH.
     Entry is at the close of the reclaim candle.
  4. Risk: stop beyond the sweep extreme; target = RISK_REWARD_RATIO x risk;
     optional partial booking at PARTIAL_BOOK_AT_R, then stop to breakeven.
     Open positions are squared off at SQUARE_OFF_TIME.
  5. Take the first MAX_DAILY_TRADES signals of the day (one per stock).
  6. Print consolidated, per-stock and per-day reports; save to CSV.

Run from the repository root:
    PYTHONPATH=. python BackTestScripts/Intraday/LiquidityEdgeStrategy.py
"""

import csv
import os
import time as time_module
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional

from breeze_connect import BreezeConnect
from dotenv import load_dotenv

from models.orb_models import BreakoutDirection
from resources.resource_loader import load_all_stocks, load_stocks
from services.candle_cache import CandleCache

load_dotenv()

# ── Universe ──────────────────────────────────────────────────────────────────

STOCK_GROUP = None  # a group from resources/stocks.json (e.g. "banking"); None = all

# ── Backtest Window ───────────────────────────────────────────────────────────

START_DATE = "01-Jul-2026 9:15:00"
END_DATE   = "17-Jul-2026 15:29:59"

# ── Liquidity Filter ──────────────────────────────────────────────────────────

LIQUIDITY_LOOKBACK_DAYS = 20
MIN_AVG_TURNOVER        = 50_00_00_000  # Rs. 50 crore average daily traded value
MIN_PRICE               = 50.0
TOP_N_STOCKS            = 30            # most liquid N after filtering

# ── Sweep & Reclaim Signal ────────────────────────────────────────────────────

SIGNAL_MINUTES       = 5     # candle size used to detect sweeps and reclaims
MIN_SWEEP_PCT        = 0.05  # price must pierce the level by at least this %
MAX_RECLAIM_CANDLES  = 3     # candles after the first pierce; 0 = same candle only
MIN_RVOL             = 1.5   # reclaim volume vs average of the previous candles
RVOL_LOOKBACK        = 20    # number of previous signal candles in that average
REQUIRE_OPEN_IN_RANGE = True  # skip a side if the day opens already beyond its level
ENTRY_START_TIME     = time(9, 20)   # earliest entry (candle close time)
ENTRY_END_TIME       = time(14, 30)  # latest entry
SQUARE_OFF_TIME      = time(15, 15)

# ── Risk Management ───────────────────────────────────────────────────────────

CAPITAL_PER_STOCK     = 100_000  # Rs. per trade; qty = floor(capital / entry)
MAX_DAILY_TRADES      = 3
STOP_BUFFER_PCT       = 0.05     # stop placed this % beyond the sweep extreme
MIN_STOP_PCT          = 0.20     # skip trades with a stop tighter than this
MAX_STOP_PCT          = 1.50     # skip trades with a stop wider than this
RISK_REWARD_RATIO     = 2.0
ENABLE_PARTIAL_BOOKING = True
PARTIAL_BOOK_AT_R     = 1.0      # book once price moves this multiple of risk
PARTIAL_BOOK_FRACTION = 0.5
COST_PCT              = 0.05     # charges + slippage, % of entry value (round trip)

# ── Data ──────────────────────────────────────────────────────────────────────

API_CALL_DELAY = 0.65  # seconds between calls (Breeze allows 100 per minute)
REPORT_CSV     = "liquidity_edge_report.csv"


# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class Signal:
    stock_code:  str
    direction:   BreakoutDirection
    level:       float     # PDH or PDL that was swept
    sweep_price: float     # furthest price beyond the level
    entry_time:  datetime  # close time of the reclaim candle
    entry_price: float
    stop_loss:   float
    target:      float
    rvol:        float
    turnover:    float     # average daily traded value used for the liquidity rank


@dataclass
class Trade:
    trade_date:         date
    signal:             Signal
    quantity:           int
    exit_price:         float
    exit_time:          datetime
    exit_reason:        str  # "target" | "stop_loss" | "breakeven" | "square_off"
    partial_exit_price: Optional[float]
    partial_quantity:   int
    gross_pnl:          float
    costs:              float
    pnl:                float  # net of costs

    @property
    def capital_used(self) -> float:
        return round(self.quantity * self.signal.entry_price, 2)

    @property
    def return_pct(self) -> float:
        return round(self.pnl / self.capital_used * 100, 2)


# ── Helpers ───────────────────────────────────────────────────────────────────


def parse_symbol(symbol: str) -> tuple[str, str]:
    """'NSE:ONGC-EQ' → ('ONGC', 'NSE')"""
    exchange, rest = symbol.split(":", 1) if ":" in symbol else ("NSE", symbol)
    return rest.removesuffix("-EQ"), exchange


def candle_time(candle: dict) -> datetime:
    return datetime.fromisoformat(str(candle["datetime"]))


def resample(candles: list[dict], minutes: int) -> list[dict]:
    """Build *minutes* candles from 1-minute candles, anchored at 9:15."""
    buckets: dict[datetime, dict] = {}
    for c in sorted(candles, key=candle_time):
        ts = candle_time(c)
        market_open = ts.replace(hour=9, minute=15, second=0, microsecond=0)
        if ts < market_open:  # ignore the pre-open auction
            continue
        offset = int((ts - market_open).total_seconds() // 60) // minutes
        start = market_open + timedelta(minutes=offset * minutes)
        bar = buckets.get(start)
        if bar is None:
            buckets[start] = {
                "datetime": start,
                "open":   float(c["open"]),
                "high":   float(c["high"]),
                "low":    float(c["low"]),
                "close":  float(c["close"]),
                "volume": float(c.get("volume") or 0),
            }
        else:
            bar["high"]    = max(bar["high"], float(c["high"]))
            bar["low"]     = min(bar["low"], float(c["low"]))
            bar["close"]   = float(c["close"])
            bar["volume"] += float(c.get("volume") or 0)
    return list(buckets.values())


# ── Liquidity filter ──────────────────────────────────────────────────────────


def liquidity_profile(daily: list[dict], trade_date: date) -> Optional[dict]:
    """
    Previous-day levels and average traded value, using only sessions strictly
    before *trade_date*. Returns None if the stock fails the liquidity filter.
    """
    history = sorted(
        (c for c in daily if candle_time(c).date() < trade_date), key=candle_time
    )[-LIQUIDITY_LOOKBACK_DAYS:]
    if len(history) < LIQUIDITY_LOOKBACK_DAYS:
        return None

    turnover = sum(float(c["close"]) * float(c["volume"]) for c in history) / len(history)
    prev = history[-1]
    if turnover < MIN_AVG_TURNOVER or float(prev["close"]) < MIN_PRICE:
        return None
    return {"pdh": float(prev["high"]), "pdl": float(prev["low"]), "turnover": turnover}


# ── Signal detection ──────────────────────────────────────────────────────────


def _scan_side(
    stock_code: str,
    direction: BreakoutDirection,
    level: float,
    bars: list[dict],
    prior_bars: list[dict],
    turnover: float,
) -> Optional[Signal]:
    """Find the first valid sweep-and-reclaim of *level* in one direction."""
    is_buy = direction == BreakoutDirection.BUY
    sign = 1.0 if is_buy else -1.0

    if REQUIRE_OPEN_IN_RANGE and sign * (bars[0]["open"] - level) < 0:
        return None

    trigger = level * (1 - sign * MIN_SWEEP_PCT / 100)
    sweep_start: Optional[int] = None
    extreme = level
    expired = False  # price stayed beyond the level too long: a real breakout

    for i, bar in enumerate(bars):
        worst = bar["low"] if is_buy else bar["high"]
        inside = sign * (bar["close"] - level) > 0

        if expired:
            expired = not inside
            continue

        if sweep_start is None:
            if sign * (worst - trigger) > 0:
                continue
            sweep_start, extreme = i, worst
        else:
            extreme = min(extreme, worst) if is_buy else max(extreme, worst)

        if i - sweep_start > MAX_RECLAIM_CANDLES:
            sweep_start, expired = None, not inside
            continue
        if not inside:
            continue

        # Reclaimed: this sweep is used up whether or not it passes the filters
        sweep_start = None

        entry_time = bar["datetime"] + timedelta(minutes=SIGNAL_MINUTES)
        if not ENTRY_START_TIME <= entry_time.time() <= ENTRY_END_TIME:
            continue
        if sign * (bar["close"] - bar["open"]) <= 0:
            continue

        previous = (prior_bars + bars[:i])[-RVOL_LOOKBACK:]
        avg_volume = sum(b["volume"] for b in previous) / len(previous) if previous else 0.0
        rvol = bar["volume"] / avg_volume if avg_volume else 0.0
        if rvol < MIN_RVOL:
            continue

        entry = bar["close"]
        stop = round(extreme * (1 - sign * STOP_BUFFER_PCT / 100), 2)
        risk = sign * (entry - stop)
        if not MIN_STOP_PCT <= risk / entry * 100 <= MAX_STOP_PCT:
            continue

        return Signal(
            stock_code=stock_code,
            direction=direction,
            level=level,
            sweep_price=extreme,
            entry_time=entry_time,
            entry_price=entry,
            stop_loss=stop,
            target=round(entry + sign * risk * RISK_REWARD_RATIO, 2),
            rvol=round(rvol, 2),
            turnover=turnover,
        )
    return None


def find_signal(
    stock_code: str,
    day_candles: list[dict],
    prior_candles: list[dict],
    profile: dict,
) -> Optional[Signal]:
    """Earliest signal of the day for one stock (either side), or None."""
    bars = resample(day_candles, SIGNAL_MINUTES)
    if not bars:
        return None
    prior_bars = resample(prior_candles, SIGNAL_MINUTES)

    signals = [
        _scan_side(stock_code, direction, level, bars, prior_bars, profile["turnover"])
        for direction, level in (
            (BreakoutDirection.BUY, profile["pdl"]),
            (BreakoutDirection.SELL, profile["pdh"]),
        )
    ]
    return min((s for s in signals if s), key=lambda s: s.entry_time, default=None)


# ── Exit simulation ───────────────────────────────────────────────────────────


def simulate_trade(signal: Signal, day_candles: list[dict]) -> Optional[Trade]:
    """
    Walk the 1-minute candles after entry. Within one candle the stop is checked
    before the profit levels (conservative). A candle that opens beyond the stop
    fills at its open.
    """
    quantity = int(CAPITAL_PER_STOCK // signal.entry_price)
    candles = [
        c for c in sorted(day_candles, key=candle_time)
        if candle_time(c) >= signal.entry_time
    ]
    if quantity < 1 or not candles:
        return None

    is_buy = signal.direction == BreakoutDirection.BUY
    sign = 1.0 if is_buy else -1.0
    entry = signal.entry_price
    risk = sign * (entry - signal.stop_loss)
    partial_level = round(entry + sign * risk * PARTIAL_BOOK_AT_R, 2)
    partial_qty = int(quantity * PARTIAL_BOOK_FRACTION) if ENABLE_PARTIAL_BOOKING else 0

    stop = signal.stop_loss
    open_qty = quantity
    partial_fill: Optional[float] = None
    gross = 0.0
    exit_price, exit_time, reason = 0.0, signal.entry_time, ""

    for candle in candles:
        ts = candle_time(candle)
        o, high, low = float(candle["open"]), float(candle["high"]), float(candle["low"])
        exit_time = ts

        if ts.time() >= SQUARE_OFF_TIME:
            exit_price, reason = o, "square_off"
            break

        if sign * ((low if is_buy else high) - stop) <= 0:
            exit_price = min(o, stop) if is_buy else max(o, stop)
            reason = "breakeven" if partial_fill is not None else "stop_loss"
            break

        best = high if is_buy else low
        if partial_qty and partial_fill is None and sign * (best - partial_level) >= 0:
            partial_fill = partial_level
            gross += sign * (partial_level - entry) * partial_qty
            open_qty -= partial_qty
            stop = entry

        if sign * (best - signal.target) >= 0:
            exit_price, reason = signal.target, "target"
            break

    if not reason:  # data ended before the square-off time
        exit_price, reason = float(candles[-1]["close"]), "square_off"

    gross = round(gross + sign * (exit_price - entry) * open_qty, 2)
    costs = round(quantity * entry * COST_PCT / 100, 2)
    return Trade(
        trade_date=signal.entry_time.date(),
        signal=signal,
        quantity=quantity,
        exit_price=exit_price,
        exit_time=exit_time,
        exit_reason=reason,
        partial_exit_price=partial_fill,
        partial_quantity=partial_qty if partial_fill is not None else 0,
        gross_pnl=gross,
        costs=costs,
        pnl=round(gross - costs, 2),
    )


# ── Portfolio backtest ────────────────────────────────────────────────────────


def run_backtest(
    daily: dict[str, list[dict]],
    intraday: dict[str, dict[date, list[dict]]],
    start: date,
    end: date,
) -> list[Trade]:
    """
    daily    : {stock_code: [daily candles]}
    intraday : {stock_code: {date: [1-minute candles]}}
    """
    trades: list[Trade] = []
    all_dates = sorted({d for days in intraday.values() for d in days if start <= d <= end})

    for trade_date in all_dates:
        profiles = {}
        for stock_code in intraday:
            profile = liquidity_profile(daily.get(stock_code, []), trade_date)
            if profile:
                profiles[stock_code] = profile
        universe = sorted(profiles, key=lambda s: profiles[s]["turnover"], reverse=True)

        signals: list[Signal] = []
        for stock_code in universe[:TOP_N_STOCKS]:
            days = intraday[stock_code]
            earlier = [d for d in days if d < trade_date]
            signal = find_signal(
                stock_code,
                days.get(trade_date, []),
                days[max(earlier)] if earlier else [],
                profiles[stock_code],
            )
            if signal:
                signals.append(signal)

        # First come, first served; the more liquid stock wins a tie
        signals.sort(key=lambda s: (s.entry_time, -s.turnover))

        day_trades: list[Trade] = []
        for signal in signals:
            if len(day_trades) == MAX_DAILY_TRADES:
                break
            trade = simulate_trade(signal, intraday[signal.stock_code][trade_date])
            if trade:
                day_trades.append(trade)

        print(f"  {trade_date}  — {len(universe[:TOP_N_STOCKS])} liquid stocks, "
              f"{len(signals)} signal(s), {len(day_trades)} trade(s)")
        for t in day_trades:
            s = t.signal
            partial = (f"  Partial {t.partial_quantity}@{t.partial_exit_price:.2f}"
                       if t.partial_exit_price is not None else "")
            print(
                f"    {s.stock_code:<12} {s.direction.value.upper():<4} "
                f"@{s.entry_time:%H:%M}  Swept {s.level:.2f}→{s.sweep_price:.2f}  "
                f"RVOL {s.rvol:.1f}  Entry {s.entry_price:.2f} x{t.quantity}  "
                f"SL {s.stop_loss:.2f}  Tgt {s.target:.2f}{partial}  "
                f"Exit {t.exit_price:.2f} [{t.exit_reason}]  "
                f"PnL {t.pnl:+.2f} ({t.return_pct:+.2f}%)"
            )
        trades.extend(day_trades)

    return trades


# ── Data loading ──────────────────────────────────────────────────────────────


def _request(breeze: BreezeConnect, stock_code: str, exchange_code: str,
             interval: str, from_dt: datetime, to_dt: datetime) -> list[dict]:
    time_module.sleep(API_CALL_DELAY)
    resp = breeze.get_historical_data_v2(
        interval=interval,
        from_date=from_dt,
        to_date=to_dt,
        stock_code=stock_code,
        exchange_code=exchange_code,
        product_type="cash",
    )
    # Raise on API errors so a partial download is never cached
    if resp.get("Status") != 200:
        raise RuntimeError(resp.get("Error") or f"Breeze status {resp.get('Status')}")
    return resp.get("Success") or []


def load_data(breeze: BreezeConnect, symbols: list[str], start_dt: datetime,
              end_dt: datetime) -> tuple[dict, dict]:
    """Fetch (or load from cache) daily and 1-minute candles for every symbol."""
    # Calendar-day buffers: enough history for the turnover average, and at
    # least one earlier session to seed relative volume on the first day.
    daily_from = start_dt - timedelta(days=LIQUIDITY_LOOKBACK_DAYS * 2 + 20)
    intraday_from = start_dt - timedelta(days=7)
    # A window that reaches today is still growing, so do not cache it
    cache = CandleCache(enabled=end_dt.date() < date.today())

    daily: dict[str, list[dict]] = {}
    intraday: dict[str, dict[date, list[dict]]] = {}

    for symbol in symbols:
        stock_code, exchange_code = parse_symbol(symbol)
        key = {"stock_code": stock_code, "exchange_code": exchange_code,
               "strategy": "liquidity_edge", "to_date": end_dt}
        try:
            daily_candles = cache.get_or_fetch(
                lambda: _request(breeze, stock_code, exchange_code, "1day",
                                 daily_from, end_dt),
                interval="1day", from_date=daily_from, **key,
            )
            if not any(liquidity_profile(daily_candles, d) for d in _weekdays(start_dt, end_dt)):
                print(f"  {stock_code:<12} — fails the liquidity filter")
                continue

            def fetch_intraday() -> list[dict]:
                # One day per call: Breeze returns at most 1000 records
                candles: list[dict] = []
                for day in _weekdays(intraday_from, end_dt):
                    candles += _request(
                        breeze, stock_code, exchange_code, "1minute",
                        datetime.combine(day, time(9, 15)),
                        datetime.combine(day, time(15, 29, 59)),
                    )
                return candles

            minute_candles = cache.get_or_fetch(
                fetch_intraday, interval="1minute", from_date=intraday_from, **key,
            )
        except Exception as exc:
            print(f"  {stock_code:<12} — ERROR: {exc}")
            continue

        by_date: dict[date, list[dict]] = defaultdict(list)
        for candle in minute_candles:
            by_date[candle_time(candle).date()].append(candle)
        daily[stock_code] = daily_candles
        intraday[stock_code] = dict(by_date)
        print(f"  {stock_code:<12} — {len(minute_candles)} candles across {len(by_date)} days")

    return daily, intraday


def _weekdays(from_dt: datetime, to_dt: datetime) -> list[date]:
    days = (to_dt.date() - from_dt.date()).days + 1
    return [
        d for d in (from_dt.date() + timedelta(days=i) for i in range(days))
        if d.weekday() < 5
    ]


# ── Reports ───────────────────────────────────────────────────────────────────


def _print_breakdown(title: str, groups: dict) -> None:
    print(f"\n  {title:<14} {'Trades':>6} {'Wins':>5} {'Win%':>6} {'Net PnL':>11} {'Avg PnL':>9}")
    print(f"  {'-'*56}")
    for name, pnls in groups.items():
        wins = sum(p > 0 for p in pnls)
        print(f"  {str(name):<14} {len(pnls):>6} {wins:>5} {wins / len(pnls) * 100:>6.1f} "
              f"{sum(pnls):>+11.2f} {sum(pnls) / len(pnls):>+9.2f}")


def print_final_report(trades: list[Trade]) -> None:
    print(f"\n{'='*72}")
    print("  LIQUIDITY EDGE BACKTEST — FINAL REPORT")
    print(f"  Period : {START_DATE}  →  {END_DATE}")
    print(f"  Signal : {SIGNAL_MINUTES}-min PDH/PDL sweep & reclaim  |  RVOL >= {MIN_RVOL}")
    print(f"  Risk   : RR 1:{RISK_REWARD_RATIO}  |  Max {MAX_DAILY_TRADES} trades/day  |  "
          f"Rs.{CAPITAL_PER_STOCK:,}/trade  |  Cost {COST_PCT}%")
    print(f"{'='*72}")
    if not trades:
        print("  No trades executed.")
        return

    by_stock: dict = defaultdict(list)
    by_side: dict = defaultdict(list)
    by_exit: dict = defaultdict(list)
    by_day: dict = defaultdict(list)
    for t in trades:
        by_stock[t.signal.stock_code].append(t.pnl)
        by_side[t.signal.direction.value.upper()].append(t.pnl)
        by_exit[t.exit_reason].append(t.pnl)
        by_day[t.trade_date].append(t.pnl)

    _print_breakdown("Stock", dict(sorted(by_stock.items(), key=lambda kv: -sum(kv[1]))))
    _print_breakdown("Direction", by_side)
    _print_breakdown("Exit reason", by_exit)
    _print_breakdown("Date", dict(sorted(by_day.items())))

    pnls = [t.pnl for t in trades]
    gross_win = sum(p for p in pnls if p > 0)
    gross_loss = -sum(p for p in pnls if p < 0)
    profit_factor = f"{gross_win / gross_loss:.2f}" if gross_loss else "n/a"

    equity = peak = drawdown = 0.0
    for t in sorted(trades, key=lambda t: t.exit_time):
        equity += t.pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)

    print(f"\n  Trades        : {len(pnls)}")
    print(f"  Win rate      : {sum(p > 0 for p in pnls) / len(pnls) * 100:.1f}%")
    print(f"  Gross PnL     : {sum(t.gross_pnl for t in trades):+,.2f}")
    print(f"  Costs         : {sum(t.costs for t in trades):,.2f}")
    print(f"  Net PnL       : {sum(pnls):+,.2f}")
    print(f"  Profit factor : {profit_factor}")
    print(f"  Max drawdown  : {drawdown:,.2f}")
    print(f"  Max win/loss  : {max(pnls):+,.2f} / {min(pnls):+,.2f}")
    print(f"{'='*72}\n")


def save_csv(trades: list[Trade], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Date", "Stock", "Direction", "Level", "Sweep Price", "RVOL",
            "Entry Time", "Entry", "Quantity", "Capital Used", "Stop Loss", "Target",
            "Partial Exit Price", "Partial Qty", "Exit Time", "Exit Price",
            "Exit Reason", "Gross PnL", "Costs", "Net PnL", "Return %",
        ])
        for t in trades:
            s = t.signal
            writer.writerow([
                t.trade_date, s.stock_code, s.direction.value, s.level, s.sweep_price, s.rvol,
                s.entry_time, s.entry_price, t.quantity, t.capital_used, s.stop_loss, s.target,
                t.partial_exit_price, t.partial_quantity, t.exit_time, t.exit_price,
                t.exit_reason, t.gross_pnl, t.costs, t.pnl, t.return_pct,
            ])
    print(f"  CSV saved → {path}\n")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    breeze = BreezeConnect(api_key=os.getenv("BREEZE_API_KEY"))
    breeze.generate_session(
        api_secret=os.getenv("BREEZE_API_SECRET"),
        session_token=os.getenv("BREEZE_SESSION_TOKEN"),
    )
    print("Session Generated Successfully\n")

    symbols = load_stocks(STOCK_GROUP) if STOCK_GROUP else load_all_stocks()
    start_dt = datetime.strptime(START_DATE, "%d-%b-%Y %H:%M:%S")
    end_dt = datetime.strptime(END_DATE, "%d-%b-%Y %H:%M:%S")

    print(f"  Loading data for {len(symbols)} symbols…")
    daily, intraday = load_data(breeze, symbols, start_dt, end_dt)

    trades = run_backtest(daily, intraday, start_dt.date(), end_dt.date())
    print_final_report(trades)
    save_csv(trades, REPORT_CSV)


if __name__ == "__main__":
    main()
