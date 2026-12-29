"""
Long-only delivery strategy on volume divergence, using daily candles.

Modelled on the published description of the TradingView indicator
"Volume Divergence by MM" (baymucuk): smoothed moving averages of volume with
Fibonacci lengths (5 and 8) and pivot-based divergences. It is NOT a port of
the Pine source; the divergence rules below are this project's own.

  Bullish divergence : price makes a lower pivot low while smoothed volume is
                       lower than at the previous pivot low (selling dries up).
  Bearish divergence : price makes a higher pivot high while smoothed volume is
                       lower than at the previous pivot high (buying dries up).

A pivot is only known `pivot_right` bars after it forms, and the order is
filled at the open of the bar after that, so there is no look-ahead.
"""

from datetime import date, datetime

from models.volume_divergence_models import DeliveryTrade


def smma(values: list[float], length: int) -> list[float | None]:
    """Smoothed moving average (Pine's rma), seeded with a simple average."""
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    prev = sum(values[:length]) / length
    out[length - 1] = prev
    for i in range(length, len(values)):
        prev = (prev * (length - 1) + values[i]) / length
        out[i] = prev
    return out


def is_pivot(values: list[float], i: int, left: int, right: int, low: bool) -> bool:
    """True if values[i] is the extreme of [i-left, i+right]; on ties the
    earliest bar wins."""
    if i - left < 0 or i + right >= len(values):
        return False
    v = values[i]
    before = values[i - left:i]
    after = values[i + 1:i + right + 1]
    if low:
        return all(v < x for x in before) and all(v <= x for x in after)
    return all(v > x for x in before) and all(v >= x for x in after)


class VolumeDivergenceStrategy:
    def __init__(
        self,
        fast_length: int = 5,
        slow_length: int = 8,
        pivot_left: int = 5,
        pivot_right: int = 5,
        max_pivot_gap: int = 60,
        stop_loss_pct: float = 8.0,
        capital: float = 100_000,
        cost_pct: float = 0.12,
        volume_trend_filter: bool = False,
    ):
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right
        self.max_pivot_gap = max_pivot_gap
        self.stop_loss_pct = stop_loss_pct  # 0 disables
        self.capital = capital
        self.cost_pct = cost_pct            # charges per side, % of value
        self.volume_trend_filter = volume_trend_filter  # require fast > slow to buy

    def signals(self, candles: list[dict]) -> tuple[list[bool], list[bool]]:
        """Per-bar (buy, sell) flags, known at that bar's close."""
        volumes = [float(c["volume"]) for c in candles]
        fast = smma(volumes, self.fast_length)
        slow = smma(volumes, self.slow_length)
        lows = [float(c["low"]) for c in candles]
        highs = [float(c["high"]) for c in candles]

        buy = [False] * len(candles)
        sell = [False] * len(candles)
        for flags, prices, is_low in ((buy, lows, True), (sell, highs, False)):
            prev = None
            for i in range(len(candles)):
                p = i - self.pivot_right
                if p < 0 or not is_pivot(prices, p, self.pivot_left, self.pivot_right, is_low):
                    continue
                if (
                    prev is not None
                    and p - prev <= self.max_pivot_gap
                    and fast[prev] is not None
                    and (prices[p] < prices[prev] if is_low else prices[p] > prices[prev])
                    and fast[p] < fast[prev]
                ):
                    flags[i] = not (is_low and self.volume_trend_filter) or (
                        slow[i] is not None and fast[i] > slow[i]
                    )
                prev = p
        return buy, sell

    def run_backtest(self, candles: list[dict], trade_from: date | None = None) -> list[DeliveryTrade]:
        """One position at a time. Candles before `trade_from` are warm-up only."""
        buy, sell = self.signals(candles)
        dates = [datetime.fromisoformat(str(c["datetime"])).date() for c in candles]
        trades: list[DeliveryTrade] = []
        position = None  # (entry_index, entry_price, quantity)

        def close(i: int, price: float, reason: str) -> None:
            entry_i, entry, qty = position
            charges = (entry + price) * qty * self.cost_pct / 100
            pnl = (price - entry) * qty - charges
            trades.append(DeliveryTrade(
                entry_date=dates[entry_i], exit_date=dates[i], quantity=qty,
                entry_price=entry, exit_price=round(price, 2), exit_reason=reason,
                holding_days=(dates[i] - dates[entry_i]).days,
                pnl=round(pnl, 2), return_pct=round(pnl / (entry * qty) * 100, 2),
            ))

        for i in range(1, len(candles)):
            open_ = float(candles[i]["open"])

            if position and sell[i - 1]:
                close(i, open_, "bearish_divergence")
                position = None
            elif not position and buy[i - 1] and (trade_from is None or dates[i] >= trade_from):
                qty = int(self.capital // open_)
                if qty >= 1:
                    position = (i, open_, qty)

            if position and self.stop_loss_pct > 0:
                stop = position[1] * (1 - self.stop_loss_pct / 100)
                if float(candles[i]["low"]) <= stop:
                    close(i, min(open_, stop), "stop_loss")  # gap below the stop fills at the open
                    position = None

        if position:
            close(len(candles) - 1, float(candles[-1]["close"]), "end_of_data")
        return trades
