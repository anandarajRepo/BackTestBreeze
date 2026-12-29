"""
Long-only swing strategy on daily candles: buy the resumption of an uptrend
after a pullback, run as one portfolio with a limited number of positions.

Setup, evaluated on the close of day D:
  trend    : close > SMA200 and EMA20 > EMA50
  pullback : a low at or below EMA20 within the last `pullback_lookback` bars
             (D included)
  trigger  : close > high of D-1, and close > EMA20

Entry is at the open of D+1. Candidates competing for free slots are ranked by
`momentum_length`-bar return, strongest first.

Exits:
  stop_loss     : intraday, entry - stop_atr * ATR(D)
  trailing_stop : intraday, highest close since entry - trail_atr * ATR,
                  once that is above the initial stop
  trend_break   : close < EMA50, filled at the next open
  time_stop     : after `max_bars` bars still not above the entry price,
                  filled at the next open

Sizing: `risk_pct` of equity between entry and stop, capped at
equity / max_positions per position and at the available cash.
"""

from datetime import date, datetime

from models.swing_pullback_models import SwingTrade


def sma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    total = 0.0
    for i, v in enumerate(values):
        total += v
        if i >= length:
            total -= values[i - length]
        if i >= length - 1:
            out[i] = total / length
    return out


def smoothed(values: list[float], length: int, alpha: float) -> list[float | None]:
    """Exponential smoothing seeded with a simple average."""
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    prev = sum(values[:length]) / length
    out[length - 1] = prev
    for i in range(length, len(values)):
        prev += alpha * (values[i] - prev)
        out[i] = prev
    return out


def ema(values: list[float], length: int) -> list[float | None]:
    return smoothed(values, length, 2 / (length + 1))


class SwingPullbackStrategy:
    def __init__(
        self,
        fast_ema: int = 20,
        slow_ema: int = 50,
        trend_sma: int = 200,
        atr_length: int = 14,
        pullback_lookback: int = 3,
        momentum_length: int = 63,
        stop_atr: float = 2.0,
        trail_atr: float = 3.0,
        max_bars: int = 15,
        initial_capital: float = 1_000_000,
        max_positions: int = 10,
        risk_pct: float = 1.0,
        cost_pct: float = 0.12,
    ):
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.trend_sma = trend_sma
        self.atr_length = atr_length
        self.pullback_lookback = pullback_lookback
        self.momentum_length = momentum_length
        self.stop_atr = stop_atr
        self.trail_atr = trail_atr
        self.max_bars = max_bars
        self.initial_capital = initial_capital
        self.max_positions = max_positions
        self.risk_pct = risk_pct
        self.cost_pct = cost_pct  # charges per side, % of value

    def prepare(self, candles: list[dict]) -> dict[date, dict]:
        """Per-date bar with indicators; everything is known at that bar's close."""
        o, h, l, c = ([float(x[k]) for x in candles] for k in ("open", "high", "low", "close"))
        fast, slow, trend = ema(c, self.fast_ema), ema(c, self.slow_ema), sma(c, self.trend_sma)
        tr = [h[0] - l[0]] if c else []
        tr += [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
        atr = smoothed(tr, self.atr_length, 1 / self.atr_length)

        bars: dict[date, dict] = {}
        for i, candle in enumerate(candles):
            setup = False
            if i >= self.momentum_length and None not in (trend[i], slow[i], atr[i]):
                pulled_back = any(
                    l[j] <= fast[j]
                    for j in range(max(0, i - self.pullback_lookback + 1), i + 1)
                    if fast[j] is not None
                )
                setup = (
                    c[i] > trend[i] and fast[i] > slow[i] and pulled_back
                    and c[i] > h[i - 1] and c[i] > fast[i]
                )
            day = datetime.fromisoformat(str(candle["datetime"])).date()
            bars[day] = {
                "open": o[i], "high": h[i], "low": l[i], "close": c[i],
                "slow": slow[i], "atr": atr[i], "setup": setup,
                "momentum": c[i] / c[i - self.momentum_length] - 1 if i >= self.momentum_length else 0.0,
            }
        return bars

    def run_backtest(
        self, data: dict[str, list[dict]], trade_from: date | None = None
    ) -> tuple[list[SwingTrade], list[tuple[date, float]]]:
        """
        data maps symbol -> daily candles sorted by date. Candles before
        `trade_from` are warm-up only. Returns (trades, daily equity curve).
        """
        bars = {s: self.prepare(c) for s, c in data.items()}
        calendar = sorted({d for b in bars.values() for d in b if trade_from is None or d >= trade_from})
        cost = self.cost_pct / 100
        cash = equity = float(self.initial_capital)
        positions: dict[str, dict] = {}
        previous: dict[str, dict] = {}  # symbol -> its last bar before today
        trades: list[SwingTrade] = []
        curve: list[tuple[date, float]] = []

        # Seed with the last warm-up bar so a signal can be taken on day one.
        for symbol, b in bars.items():
            earlier = [d for d in b if calendar and d < calendar[0]]
            if earlier:
                previous[symbol] = b[max(earlier)]

        def close_position(symbol: str, day: date, price: float, reason: str) -> None:
            nonlocal cash
            p = positions.pop(symbol)
            qty, entry = p["qty"], p["entry"]
            cash += qty * price * (1 - cost)
            pnl = (price - entry) * qty - (price + entry) * qty * cost
            trades.append(SwingTrade(
                symbol=symbol, entry_date=p["entry_date"], exit_date=day, quantity=qty,
                entry_price=round(entry, 2), exit_price=round(price, 2), exit_reason=reason,
                holding_days=(day - p["entry_date"]).days, pnl=round(pnl, 2),
                return_pct=round(pnl / (entry * qty) * 100, 2),
                r_multiple=round(pnl / p["risk"], 2),
            ))

        for day in calendar:
            today = {s: b[day] for s, b in bars.items() if day in b}

            # 1. Exits decided on the previous close, filled at today's open.
            for symbol in [s for s in positions if s in today]:
                if positions[symbol]["pending_exit"]:
                    close_position(symbol, day, today[symbol]["open"], positions[symbol]["pending_exit"])

            # 2. Entries from the previous close's setups, strongest momentum first.
            candidates = sorted(
                (s for s in today if s not in positions and s in previous and previous[s]["setup"]),
                key=lambda s: (-previous[s]["momentum"], s),
            )
            for symbol in candidates:
                if len(positions) >= self.max_positions:
                    break
                price = today[symbol]["open"]
                risk_per_share = self.stop_atr * previous[symbol]["atr"]
                if risk_per_share <= 0 or risk_per_share >= price:
                    continue
                qty = int(min(
                    equity * self.risk_pct / 100 / risk_per_share,
                    equity / self.max_positions / price,
                    cash / (price * (1 + cost)),
                ))
                if qty < 1:
                    continue
                cash -= qty * price * (1 + cost)
                positions[symbol] = {
                    "qty": qty, "entry": price, "entry_date": day,
                    "stop": price - risk_per_share, "risk": risk_per_share * qty,
                    "trailing": False, "bars": 0, "pending_exit": "", "last": price,
                }

            # 3. Stops against today's range, then close-based decisions.
            for symbol in [s for s in positions if s in today]:
                p, bar = positions[symbol], today[symbol]
                if bar["low"] <= p["stop"]:
                    # A gap below the stop fills at the open.
                    close_position(symbol, day, min(bar["open"], p["stop"]),
                                   "trailing_stop" if p["trailing"] else "stop_loss")
                    continue
                p["bars"] += 1
                p["last"] = bar["close"]
                # The raised stop applies from the next bar.
                trail = bar["close"] - self.trail_atr * bar["atr"]
                if trail > p["stop"]:
                    p["stop"], p["trailing"] = trail, True
                if bar["close"] < bar["slow"]:
                    p["pending_exit"] = "trend_break"
                elif p["bars"] >= self.max_bars and bar["close"] <= p["entry"]:
                    p["pending_exit"] = "time_stop"

            previous.update(today)
            equity = cash + sum(p["qty"] * p["last"] for p in positions.values())
            curve.append((day, equity))

        for symbol in list(positions):
            close_position(symbol, calendar[-1], positions[symbol]["last"], "end_of_data")
        if curve:
            curve[-1] = (curve[-1][0], cash)  # include the closing charges
        return trades, curve
