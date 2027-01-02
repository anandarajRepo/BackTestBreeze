"""
ROC (Rate of Change) momentum strategy for Nifty weekly options (1-second data).

The Rate of Change indicator measures the percentage change in price over a
fixed lookback window:

    ROC% = (close[i] - close[i - period]) / close[i - period] * 100

The strategy is run on each option contract's OWN price series (CE and PE
independently). A rising ROC means the option's premium is gaining upward
momentum, so both legs are treated symmetrically — we buy the option whose
own price is accelerating upward.

Entry rules (each needs the entry bar's volume to be "good"):
  reversal_entry=False (momentum):
    BUY  when ROC crosses ABOVE +`roc_buy_threshold`
    SELL when ROC crosses BELOW -`roc_sell_threshold`
  reversal_entry=True (reversal):
    BUY  when ROC crosses BELOW -`roc_buy_threshold`
    SELL when ROC crosses ABOVE +`roc_sell_threshold`

  `entry_side` ("BUY", "SELL" or "BOTH") limits which of these are taken. A
  SELL shorts the option; every exit rule below is mirrored for it.

  "Good volume" means the entry bar's volume is at least `volume_factor` times
  the rolling-average volume over `roc_period` bars.

Exit rules (described for a BUY):
  - ROC reversal: ROC crosses back BELOW `roc_exit_threshold` (momentum fades)
  - Trailing stop-loss (optional, percentage-based)
  - Break-even stop: once price moves `breakeven_trigger_pct` percent above
    entry, the stop-loss is moved up to the entry price (optional)
  - Partial profit booking (optional): replaces the trailing and break-even
    rules above with:
      1. Initial stop `stop_loss_pct` percent below entry on the full position.
      2. At +`partial_book_trigger_pct` percent, book `partial_book_fraction`
         of the position and move the stop on the remainder to entry.
      3. Trail the remainder `trailing_stop_pct` percent off the peak, never
         below entry.
    Stops and the partial trigger are checked against the candle low / high
    (stop first) and fill at the level. ROC reversal and square-off still apply.
  - Square-off at 15:20 IST
  - Max 5 trades per day per symbol
  - No new entries before 9:30 or after 14:45
"""

from collections import defaultdict
from datetime import date, datetime, time
from math import floor

import numpy as np
import pandas as pd

from models.roc_seconds_models import ROCTradeResult, SymbolMetrics, WeeklyExpiryResult
from services.nifty_option_service import NiftyOptionService


def resample_candles(candles: list[dict], seconds: int) -> list[dict]:
    """
    Resample a list of 1-second OHLC dicts into N-second candles.

    Each input dict must have keys: datetime, open, high, low, close, volume (optional).
    Output dicts have the same schema; datetime is the candle open-time (floor of the
    N-second bucket).

    seconds=1 returns the original data unchanged.
    """
    if seconds <= 1 or not candles:
        return candles

    df = pd.DataFrame(candles)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    # Build a bucket key: floor each timestamp to the nearest N-second boundary
    # relative to midnight so that bucket boundaries are consistent across days.
    df["_bucket"] = df["datetime"].apply(lambda ts: ts.floor(f"{seconds}s"))

    agg: dict = {
        "open":  "first",
        "high":  "max",
        "low":   "min",
        "close": "last",
    }
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
        agg["volume"] = "sum"

    resampled = (
        df.groupby("_bucket")
        .agg(agg)
        .reset_index()
        .rename(columns={"_bucket": "datetime"})
    )
    resampled["datetime"] = pd.to_datetime(resampled["datetime"])
    return resampled.to_dict("records")


_ENTRY_START  = time(9, 30)
_ENTRY_CUTOFF = time(14, 45)
_SQUARE_OFF   = time(15, 20)
_MAX_TRADES_PER_DAY = 5


def _capital_allocation_pct(price: float) -> float:
    """
    Return the fraction of capital to allocate based on option price.
    Mirrors the sizing bands used by the sibling seconds strategies.
    """
    if price <= 20:
        return 0.30
    elif price <= 60:
        return 1.00
    elif price <= 100:
        return 1.00
    else:
        return 1.00


def compute_roc(candles: list[dict], period: int = 14) -> pd.DataFrame:
    """
    Compute the Rate of Change (ROC %) from a list of OHLC dicts.

    Returns a DataFrame with columns: datetime, roc, high, low, close, volume and vol_avg
    (rolling average volume over `period` bars). The first `period` bars have a
    NaN ROC (warm-up) since no prior reference close is available.
    """
    df = pd.DataFrame(candles)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    else:
        df["volume"] = 0.0

    ref_close = df["close"].shift(period)
    roc = (100 * (df["close"] - ref_close) / ref_close).where(ref_close != 0, np.nan)

    # Rolling average volume used as the "good volume" reference. We use the
    # average of the prior `period` bars (shifted by one so the current bar's
    # own volume does not inflate its own benchmark).
    vol_avg = df["volume"].rolling(window=period, min_periods=1).mean().shift(1)

    result = df[["datetime"]].copy()
    result["roc"]     = roc.round(4)
    result["high"]    = df["high"]
    result["low"]     = df["low"]
    result["close"]   = df["close"]
    result["volume"]  = df["volume"]
    result["vol_avg"] = vol_avg
    return result


def _trade_pnl(
    entry: float,
    exit_price: float,
    quantity: int,
    partial_price: float | None,
    partial_qty: int,
    sign: int = 1,
) -> float:
    """
    PnL of a trade, including the booked partial if there was one.
    `sign` is +1 for a BUY (long) and -1 for a SELL (short).
    """
    if partial_price is None:
        return round(sign * quantity * (exit_price - entry), 2)
    return round(
        sign * partial_qty * (partial_price - entry)
        + sign * (quantity - partial_qty) * (exit_price - entry),
        2,
    )


def _partial_label(trade: ROCTradeResult) -> str:
    if not trade.partial_quantity:
        return ""
    return f"{trade.partial_quantity}@{trade.partial_exit_price:.2f}"


def _compute_metrics(symbol: str, trades: list[ROCTradeResult]) -> SymbolMetrics:
    if not trades:
        return SymbolMetrics(
            symbol=symbol, total_trades=0, wins=0, losses=0,
            win_rate=0.0, total_pnl=0.0, avg_pnl=0.0,
            profit_factor=0.0, best_trade=0.0, worst_trade=0.0,
            avg_duration_minutes=0.0, max_consecutive_losses=0,
        )

    pnls = [t.pnl for t in trades]
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    gross_profit = sum(wins)
    gross_loss   = abs(sum(losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss else float("inf")

    max_consec = cur_consec = 0
    for p in pnls:
        if p <= 0:
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
        else:
            cur_consec = 0

    return SymbolMetrics(
        symbol=symbol,
        total_trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=round(len(wins) / len(trades) * 100, 1),
        total_pnl=round(sum(pnls), 2),
        avg_pnl=round(sum(pnls) / len(trades), 2),
        profit_factor=profit_factor,
        best_trade=round(max(pnls), 2),
        worst_trade=round(min(pnls), 2),
        avg_duration_minutes=round(
            sum(t.duration_minutes for t in trades) / len(trades), 1
        ),
        max_consecutive_losses=max_consec,
    )


class ROCOptionStrategy:
    def __init__(
        self,
        nifty_service: NiftyOptionService,
        capital: float = 100_000.0,
        roc_period: int = 14,
        roc_buy_threshold: float = 1.0,
        roc_exit_threshold: float = 0.0,
        volume_factor: float = 1.0,
        start_date: str = "",
        end_date: str = "",
        interval: str = "1minute",
        resample_seconds: int = 1,
        print_resampled: bool = False,
        cache_only: bool = False,
        market_holidays: set[date] | None = None,
        per_day_atm: bool = False,
        trailing_stop_enabled: bool = False,
        trailing_stop_pct: float = 0.0,
        breakeven_enabled: bool = False,
        breakeven_trigger_pct: float = 5.0,
        option_side: str = "BOTH",
        partial_booking_enabled: bool = False,
        partial_book_trigger_pct: float = 1.0,
        partial_book_fraction: float = 0.5,
        stop_loss_pct: float = 5.0,
        roc_exit_enabled: bool = True,
        roc_sell_threshold: float | None = None,
        reversal_entry: bool = False,
        entry_side: str = "BUY",
    ):
        self.nifty_service    = nifty_service
        self.capital          = capital
        # Lookback window (in bars) over which ROC % is measured.
        self.roc_period       = roc_period
        # Entry trigger: ROC must cross ABOVE this percentage for momentum to be
        # considered ignited. e.g. 1.0 = the option's price is 1% above where it
        # was `roc_period` bars ago.
        self.roc_buy_threshold  = roc_buy_threshold
        # SELL-side trigger; defaults to the BUY threshold.
        self.roc_sell_threshold = (
            roc_buy_threshold if roc_sell_threshold is None else roc_sell_threshold
        )
        # Entry direction: True fades the move (reversal), False follows it.
        self.reversal_entry     = reversal_entry
        if entry_side not in ("BUY", "SELL", "BOTH"):
            raise ValueError(
                f"entry_side must be one of 'BUY', 'SELL', 'BOTH' (got {entry_side!r})"
            )
        self.entry_side         = entry_side
        # Exit trigger: while in position, exit when ROC crosses back BELOW this
        # percentage (momentum has faded). e.g. 0.0 exits when ROC turns flat.
        self.roc_exit_threshold = roc_exit_threshold
        # Switch for the ROC reversal exit. When False, the threshold is ignored.
        self.roc_exit_enabled   = roc_exit_enabled
        # Minimum ratio of the current bar's volume to the rolling average
        # volume required to confirm an entry. 1.0 means the bar must have at
        # least average volume; >1.0 demands an above-average ("good") volume
        # surge. Set to 0 to disable the volume filter entirely.
        self.volume_factor    = volume_factor
        self.start_date       = datetime.strptime(start_date, "%d-%b-%Y").date()
        self.end_date         = datetime.strptime(end_date,   "%d-%b-%Y").date()
        self.interval         = interval
        self.resample_seconds = resample_seconds
        self.print_resampled  = print_resampled
        # When True, candles are served only from the local cache; expiries with
        # no cached data are skipped instead of fetching from the Breeze API.
        self.cache_only       = cache_only
        # Market holidays (NSE). When a Tuesday weekly expiry lands on one of
        # these dates, the expiry is rolled back to the previous trading day.
        self.market_holidays  = set(market_holidays) if market_holidays else set()
        # When True, a fresh ATM strike is chosen for each trading day based on
        # that day's Nifty open (weekends/holidays are skipped), rather than
        # anchoring a single ATM strike for the whole expiry week to the Monday
        # open.
        self.per_day_atm      = per_day_atm
        # Trailing stop-loss. When enabled, the strategy tracks the highest
        # option price (peak) reached since entry and exits the position if the
        # price falls back by `trailing_stop_pct` percent from that peak. The
        # stop only ratchets up as the peak rises; it never loosens.
        self.trailing_stop_enabled  = trailing_stop_enabled
        self.trailing_stop_pct      = trailing_stop_pct
        # Break-even stop. Once the option price moves `breakeven_trigger_pct`
        # percent above entry, the stop-loss is moved up to the entry price so
        # the trade can no longer turn into a loss (locks in break-even).
        self.breakeven_enabled      = breakeven_enabled
        self.breakeven_trigger_pct  = breakeven_trigger_pct
        # Partial profit booking. When enabled, `stop_loss_pct` protects the full
        # position until `partial_book_trigger_pct` is reached; then
        # `partial_book_fraction` is booked, the stop moves to entry and the
        # remainder trails by `trailing_stop_pct` (if the trailing stop is on).
        self.partial_booking_enabled  = partial_booking_enabled
        self.partial_book_trigger_pct = partial_book_trigger_pct
        self.partial_book_fraction    = partial_book_fraction
        self.stop_loss_pct            = stop_loss_pct
        # Which option leg(s) to trade: "CE" tests only calls, "PE" only puts,
        # and "BOTH" (default) trades both legs. Used to restrict the backtest
        # to a single side.
        side = (option_side or "BOTH").upper()
        if side not in ("BOTH", "CE", "PE"):
            raise ValueError(
                f"option_side must be one of 'BOTH', 'CE', 'PE' (got {option_side!r})"
            )
        self.option_side  = side
        self.option_types = ("CE", "PE") if side == "BOTH" else (side,)

    def _entry_signal(self, prev_roc: float, roc: float) -> str | None:
        """Return "BUY" / "SELL" for a threshold crossover on an enabled side."""
        buy_thr, sell_thr = self.roc_buy_threshold, self.roc_sell_threshold
        if self.reversal_entry:
            is_buy  = prev_roc >= -buy_thr > roc
            is_sell = prev_roc <= sell_thr < roc
        else:
            is_buy  = prev_roc <= buy_thr < roc
            is_sell = prev_roc >= -sell_thr > roc

        if is_buy and self.entry_side in ("BUY", "BOTH"):
            return "BUY"
        if is_sell and self.entry_side in ("SELL", "BOTH"):
            return "SELL"
        return None

    # ── Core per-symbol backtest ──────────────────────────────────────────────

    def _run_symbol(
        self,
        candles: list[dict],
        option_type: str,
        strike: int,
        expiry_date: date,
    ) -> list[ROCTradeResult]:
        """
        Run the ROC momentum strategy on a single option contract's candle data.
        Returns a list of completed trades.
        """
        if not candles:
            return []

        indicators = compute_roc(candles, self.roc_period)
        symbol_label = f"NIFTY{strike}{option_type}"
        trades: list[ROCTradeResult] = []

        # Group indicator rows by date for per-day trade counting
        daily_trade_count: dict[date, int] = defaultdict(int)

        in_position   = False
        entry_row     = None
        entry_price   = 0.0
        shares        = 0
        direction     = "BUY"
        sign          = 1     # +1 long (BUY), -1 short (SELL)
        peak_price    = 0.0   # best price since entry: high for BUY, low for SELL
        breakeven_stop = 0.0
        moved_to_breakeven = False
        # Partial booking state
        stop_price    = 0.0
        partial_price = 0.0    # trigger level
        partial_qty   = 0      # quantity to book at the trigger
        partial_fill: float | None = None   # set once the partial is booked

        prev_roc = None

        for _, row in indicators.iterrows():
            dt: datetime  = row["datetime"]
            t: time       = dt.time()
            today: date   = dt.date()

            roc     = row["roc"]
            price   = row["close"]
            volume  = row["volume"]
            vol_avg = row["vol_avg"]

            if pd.isna(roc):
                prev_roc = roc
                continue

            # ── Exit logic (checked every bar while in position) ──────────
            if in_position:
                exit_reason = None
                exit_price  = price

                # ROC reversal: momentum has faded — ROC crosses back below the
                # exit threshold (for a SELL, back above its negative).
                roc_reversal = (
                    self.roc_exit_enabled
                    and prev_roc is not None
                    and sign * prev_roc >= self.roc_exit_threshold
                    and sign * roc < self.roc_exit_threshold
                )
                # The candle extremes against and in favour of the position.
                adverse   = row["low"]  if sign > 0 else row["high"]
                favour    = row["high"] if sign > 0 else row["low"]
                best_of   = max if sign > 0 else min

                if self.partial_booking_enabled:
                    # Square-off at 15:20
                    if t >= _SQUARE_OFF:
                        exit_reason = "SQUARE_OFF"

                    # Stop is checked before the profit trigger (conservative
                    # intra-candle ordering).
                    elif sign * (adverse - stop_price) <= 0:
                        exit_price = stop_price
                        if partial_fill is None:
                            exit_reason = "STOP_LOSS"
                        elif sign * (stop_price - entry_price) <= 0:
                            exit_reason = "BREAKEVEN"
                        else:
                            exit_reason = "TRAILING_STOP"

                    else:
                        # Book the partial and move the stop to entry.
                        if (
                            partial_fill is None
                            and partial_qty > 0
                            and sign * (favour - partial_price) >= 0
                        ):
                            partial_fill = partial_price
                            stop_price   = entry_price
                            peak_price   = partial_price

                        # Trail the remainder; the stop only ratchets up.
                        if (
                            partial_fill is not None
                            and self.trailing_stop_enabled
                            and self.trailing_stop_pct > 0
                        ):
                            peak_price = best_of(peak_price, favour)
                            trail      = peak_price * (1 - sign * self.trailing_stop_pct / 100.0)
                            stop_price = best_of(stop_price, round(trail, 2))

                        if roc_reversal:
                            exit_reason = "ROC_REVERSAL"

                else:
                    # Update the running peak price (used by the trailing stop).
                    peak_price = best_of(peak_price, price)

                    # Break-even: once price moves the trigger above entry,
                    # ratchet the stop-loss up to the entry price.
                    if (
                        self.breakeven_enabled
                        and not moved_to_breakeven
                        and sign * (
                            price
                            - entry_price * (1 + sign * self.breakeven_trigger_pct / 100.0)
                        ) >= 0
                    ):
                        breakeven_stop = entry_price
                        moved_to_breakeven = True

                    # Square-off at 15:20
                    if t >= _SQUARE_OFF:
                        exit_reason = "SQUARE_OFF"

                    # Break-even stop: once armed, exit if price falls back to
                    # the entry price.
                    elif moved_to_breakeven and sign * (price - breakeven_stop) <= 0:
                        exit_reason = "BREAKEVEN"

                    # Trailing stop-loss: exit if price falls `trailing_stop_pct`
                    # percent below the highest price reached since entry (for a
                    # SELL, rises that far above the lowest).
                    elif (
                        self.trailing_stop_enabled
                        and self.trailing_stop_pct > 0
                        and peak_price > 0
                        and sign * (
                            price
                            - peak_price * (1 - sign * self.trailing_stop_pct / 100.0)
                        ) <= 0
                    ):
                        exit_reason = "TRAILING_STOP"

                    elif roc_reversal:
                        exit_reason = "ROC_REVERSAL"

                if exit_reason:
                    duration   = int((dt - entry_row["datetime"]).total_seconds() / 60)
                    pnl        = _trade_pnl(
                        entry_price, exit_price, shares, partial_fill, partial_qty, sign
                    )

                    trades.append(ROCTradeResult(
                        symbol=symbol_label,
                        option_type=option_type,
                        strike=strike,
                        expiry_date=expiry_date,
                        entry_time=entry_row["datetime"],
                        exit_time=dt,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        shares=shares,
                        pnl=pnl,
                        exit_reason=exit_reason,
                        roc_at_entry=entry_row["roc"],
                        roc_at_exit=roc,
                        duration_minutes=duration,
                        partial_exit_price=partial_fill,
                        partial_quantity=partial_qty if partial_fill is not None else 0,
                        direction=direction,
                    ))

                    in_position = False
                    entry_row   = None

            # ── Entry logic ───────────────────────────────────────────────
            # ROC crosses an entry threshold on this bar (see _entry_signal).
            # The entry is confirmed only with good volume.
            if (
                not in_position
                and prev_roc is not None
                and _ENTRY_START <= t <= _ENTRY_CUTOFF
                and daily_trade_count[today] < _MAX_TRADES_PER_DAY
            ):
                # Filter: confirm the move with good volume. The current bar's
                # volume must be at least `volume_factor` times the rolling
                # average volume. If the filter is disabled (factor <= 0) or no
                # volume benchmark is available yet, this gate fails closed.
                if self.volume_factor <= 0 or pd.isna(vol_avg) or vol_avg <= 0:
                    volume_ok = False
                else:
                    volume_ok = volume >= self.volume_factor * vol_avg

                # Trigger: ROC crossover on an enabled side.
                signal = self._entry_signal(prev_roc, roc)

                if signal and volume_ok and price > 0:
                    direction             = signal
                    sign                  = 1 if signal == "BUY" else -1
                    entry_price           = price
                    alloc_pct             = _capital_allocation_pct(entry_price)
                    allocated_capital     = self.capital * alloc_pct
                    shares                = max(floor(allocated_capital / entry_price), 1)
                    in_position           = True
                    entry_row             = row
                    peak_price            = entry_price
                    breakeven_stop        = 0.0
                    moved_to_breakeven    = False
                    stop_price    = round(
                        entry_price * (1 - sign * self.stop_loss_pct / 100.0), 2
                    )
                    partial_price = round(
                        entry_price * (1 + sign * self.partial_book_trigger_pct / 100.0), 2
                    )
                    partial_qty   = (
                        int(shares * self.partial_book_fraction)
                        if self.partial_booking_enabled and shares >= 2 else 0
                    )
                    partial_fill  = None
                    daily_trade_count[today] += 1

            prev_roc = roc

        # Force-close any open position at end of data
        if in_position and entry_row is not None:
            last  = indicators.iloc[-1]
            price = last["close"]
            dt    = last["datetime"]
            duration = int((dt - entry_row["datetime"]).total_seconds() / 60)
            pnl      = _trade_pnl(
                entry_price, price, shares, partial_fill, partial_qty, sign
            )

            trades.append(ROCTradeResult(
                symbol=symbol_label,
                option_type=option_type,
                strike=strike,
                expiry_date=expiry_date,
                entry_time=entry_row["datetime"],
                exit_time=dt,
                entry_price=entry_price,
                exit_price=price,
                shares=shares,
                pnl=pnl,
                exit_reason="SQUARE_OFF",
                roc_at_entry=entry_row["roc"],
                roc_at_exit=last["roc"],
                duration_minutes=duration,
                partial_exit_price=partial_fill,
                partial_quantity=partial_qty if partial_fill is not None else 0,
                direction=direction,
            ))

        return trades

    # ── Debug / inspection helpers ────────────────────────────────────────────

    def _print_resampled_with_trades(
        self,
        candles: list[dict],
        trades: list[ROCTradeResult],
        strike: int,
        option_type: str,
        expiry_date: date,
    ) -> None:
        """
        Print the final resampled candle DataFrame (with the ROC indicator
        merged in) followed by the trades generated for the same contract.
        """
        symbol_label = f"NIFTY{strike}{option_type}"
        print(f"\n{'='*90}")
        print(f"  RESAMPLED DATA + TRADES — {symbol_label}  (expiry {expiry_date})")
        print(f"{'='*90}")

        if not candles:
            print("  (no candle data)")
            return

        df = pd.DataFrame(candles)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)

        indicators = compute_roc(candles, self.roc_period)
        merged = df.merge(
            indicators[["datetime", "roc"]],
            on="datetime",
            how="left",
        )

        with pd.option_context(
            "display.max_rows", None,
            "display.max_columns", None,
            "display.width", None,
        ):
            print(merged.to_string(index=False))

        print(f"\n  Trades for {symbol_label}: {len(trades)}")
        for t in sorted(trades, key=lambda x: x.entry_time):
            pnl_sign = "+" if t.pnl >= 0 else ""
            print(
                f"    {t.direction:<4} {t.entry_time.strftime('%d-%b %H:%M:%S')} → "
                f"{t.exit_time.strftime('%d-%b %H:%M:%S')}"
                f"  entry {t.entry_price:.2f}  exit {t.exit_price:.2f}"
                f"  qty {t.shares}  pnl {pnl_sign}{t.pnl:.2f}"
                f"  ({t.exit_reason})"
                f"{'  partial ' + _partial_label(t) if t.partial_quantity else ''}"
            )

    # ── Weekly expiry orchestration ───────────────────────────────────────────

    def run_weekly_backtest(self) -> list[WeeklyExpiryResult]:
        expiry_results: list[WeeklyExpiryResult] = []

        wednesdays = NiftyOptionService.weekly_wednesdays(self.start_date, self.end_date)
        effective_tf = (
            f"{self.resample_seconds}s" if self.resample_seconds > 1 else self.interval
        )
        print(f"\n{'='*70}")
        print(f"  NIFTY ROC STRATEGY — WEEKLY EXPIRY BACKTEST")
        print(f"  Period    : {self.start_date}  →  {self.end_date}")
        print(f"  Fetch TF  : {self.interval}  |  Effective TF: {effective_tf}")
        exit_label = self.roc_exit_threshold if self.roc_exit_enabled else "OFF"
        print(f"  Capital   : ₹{self.capital:,.0f}  |  ROC period: {self.roc_period}"
              f"  |  Buy thr: {self.roc_buy_threshold}  |  Exit thr: {exit_label}")
        mode = "reversal" if self.reversal_entry else "momentum"
        print(f"  Entry mode: {mode}  |  Entry side: {self.entry_side}"
              f"  |  Sell thr: {self.roc_sell_threshold}")
        side_label = "BOTH (CE + PE)" if self.option_side == "BOTH" else self.option_side
        print(f"  Option leg: {side_label}")
        print(f"  Expiries found: {len(wednesdays)}")
        print(f"{'='*70}\n")

        for tuesday in wednesdays:
            # The week's Monday and trading window are anchored to the original
            # Tuesday. If that Tuesday is a market holiday, the actual contract
            # expiry rolls back to the previous trading day (never a weekend).
            monday     = NiftyOptionService.monday_of_week(tuesday)
            win_start, _ = NiftyOptionService.week_window(tuesday)

            expiry = NiftyOptionService.adjust_expiry_for_holidays(
                tuesday, self.market_holidays
            )
            if expiry != tuesday:
                print(f"  [holiday] Expiry {tuesday} is a holiday — rolled back to {expiry}")
            win_end = expiry

            if self.per_day_atm:
                week_result = self._run_expiry_per_day(expiry, win_start, win_end)
            else:
                week_result = self._run_expiry_weekly(expiry, monday, win_start, win_end)

            if week_result is not None:
                expiry_results.append(week_result)

        return expiry_results

    def _run_expiry_weekly(
        self, expiry: date, monday: date, win_start: date, win_end: date
    ) -> WeeklyExpiryResult | None:
        """
        Original mode: a single ATM strike for the whole expiry week, anchored to
        the week's Monday open, traded across the full window.
        """
        try:
            nifty_open = self.nifty_service.get_nifty_open(monday)
        except Exception as exc:
            print(f"  [{expiry}] Could not get Nifty open for {monday}: {exc}")
            return None

        strike = NiftyOptionService.atm_strike(nifty_open)

        print(f"  Expiry {expiry}  |  Monday open {nifty_open:.2f}  |  ATM {strike}")

        week_result = WeeklyExpiryResult(
            expiry_date=expiry,
            atm_strike=strike,
            nifty_open=nifty_open,
        )

        from_dt = datetime(win_start.year, win_start.month, win_start.day, 9, 15, 0)
        to_dt   = datetime(win_end.year,   win_end.month,   win_end.day,   15, 30, 0)

        # In cache-only mode, first verify both legs are available in the
        # cache; if any is missing, skip this expiry entirely.
        if self.cache_only:
            missing = False
            for opt_type in self.option_types:
                cached = self.nifty_service.get_option_candles(
                    strike=strike,
                    expiry_date=expiry,
                    option_type=opt_type,
                    start=from_dt,
                    end=to_dt,
                    interval=self.interval,
                    cache_only=True,
                )
                if not cached:
                    missing = True
                    break
            if missing:
                print(f"    [cache-only] No cached data — skipping expiry {expiry}")
                return None

        for opt_type in self.option_types:
            try:
                candles = self.nifty_service.get_option_candles(
                    strike=strike,
                    expiry_date=expiry,
                    option_type=opt_type,
                    start=from_dt,
                    end=to_dt,
                    interval=self.interval,
                    cache_only=self.cache_only,
                )
                if self.resample_seconds > 1:
                    candles = resample_candles(candles, self.resample_seconds)
                trades = self._run_symbol(candles, opt_type, strike, expiry)

                if opt_type == "CE":
                    week_result.ce_trades = trades
                else:
                    week_result.pe_trades = trades

                if self.print_resampled:
                    self._print_resampled_with_trades(
                        candles, trades, strike, opt_type, expiry
                    )

                print(f"    {opt_type}: {len(trades)} trades")
            except Exception as exc:
                print(f"    [{opt_type}] Error: {exc}")

        return week_result

    def _run_expiry_per_day(
        self, expiry: date, win_start: date, win_end: date
    ) -> WeeklyExpiryResult | None:
        """
        Per-day ATM mode: for each trading day in the expiry window, choose a
        fresh ATM strike from that day's Nifty open and trade only that day.
        Weekends and market holidays are skipped. Trades from every day are
        accumulated into a single WeeklyExpiryResult for the expiry.
        """
        print(f"  Expiry {expiry}  |  per-day ATM")

        # Use the expiry-day open as the representative figure for the result
        # header; individual trades carry their own (per-day) strike.
        week_result = WeeklyExpiryResult(
            expiry_date=expiry,
            atm_strike=0,
            nifty_open=0.0,
        )

        days = self.nifty_service.trading_days(
            win_start, win_end, self.market_holidays
        )

        for day in days:
            try:
                nifty_open = self.nifty_service.get_nifty_open(day)
            except Exception as exc:
                print(f"    [{day}] Could not get Nifty open: {exc}")
                continue

            strike = NiftyOptionService.atm_strike(nifty_open)
            if day == expiry:
                week_result.atm_strike = strike
                week_result.nifty_open = nifty_open

            from_dt = datetime(day.year, day.month, day.day, 9, 15, 0)
            to_dt   = datetime(day.year, day.month, day.day, 15, 30, 0)

            print(f"    {day}  |  open {nifty_open:.2f}  |  ATM {strike}")

            # In cache-only mode, verify both legs are cached for this day;
            # if any is missing, skip just this day.
            if self.cache_only:
                missing = False
                for opt_type in self.option_types:
                    cached = self.nifty_service.get_option_candles(
                        strike=strike,
                        expiry_date=expiry,
                        option_type=opt_type,
                        start=from_dt,
                        end=to_dt,
                        interval=self.interval,
                        cache_only=True,
                    )
                    if not cached:
                        missing = True
                        break
                if missing:
                    print(f"      [cache-only] No cached data — skipping {day}")
                    continue

            for opt_type in self.option_types:
                try:
                    candles = self.nifty_service.get_option_candles(
                        strike=strike,
                        expiry_date=expiry,
                        option_type=opt_type,
                        start=from_dt,
                        end=to_dt,
                        interval=self.interval,
                        cache_only=self.cache_only,
                    )
                    if self.resample_seconds > 1:
                        candles = resample_candles(candles, self.resample_seconds)
                    trades = self._run_symbol(candles, opt_type, strike, expiry)

                    if opt_type == "CE":
                        week_result.ce_trades.extend(trades)
                    else:
                        week_result.pe_trades.extend(trades)

                    if self.print_resampled:
                        self._print_resampled_with_trades(
                            candles, trades, strike, opt_type, expiry
                        )

                    print(f"      {opt_type}: {len(trades)} trades")
                except Exception as exc:
                    print(f"      [{opt_type}] Error: {exc}")

        return week_result

    # ── Reporting ─────────────────────────────────────────────────────────────

    @staticmethod
    def print_report(expiry_results: list[WeeklyExpiryResult]) -> None:
        all_trades: list[ROCTradeResult] = []
        for er in expiry_results:
            all_trades.extend(er.all_trades)

        # Group by symbol
        by_symbol: dict[str, list[ROCTradeResult]] = defaultdict(list)
        for t in all_trades:
            by_symbol[t.symbol].append(t)

        sep = "─" * 82
        print(f"\n{'='*82}")
        print("  RESULTS BY EXPIRY")
        print(f"{'='*82}")

        for er in expiry_results:
            if not er.all_trades:
                continue
            total_pnl = sum(t.pnl for t in er.all_trades)
            pnl_sign  = "+" if total_pnl >= 0 else ""
            print(f"\n  Expiry {er.expiry_date}  |  ATM {er.atm_strike}"
                  f"  |  Nifty open {er.nifty_open:.2f}"
                  f"  |  Trades {len(er.all_trades)}"
                  f"  |  PnL {pnl_sign}{total_pnl:.2f}")
            print(f"  {sep}")

            header = (
                f"  {'Symbol':<22} {'Side':<4} {'Entry':>19} {'Exit':>19}"
                f" {'Entry₹':>8} {'Exit₹':>8} {'Qty':>5}"
                f" {'PnL':>10} {'Reason':<14}"
                f" {'ROC@in':>8} {'ROC@out':>8} {'Partial':>12}"
            )
            print(header)
            print(f"  {sep}")

            for t in sorted(er.all_trades, key=lambda x: x.entry_time):
                pnl_sign = "+" if t.pnl >= 0 else ""
                print(
                    f"  {t.symbol:<22}"
                    f" {t.direction:<4}"
                    f" {t.entry_time.strftime('%d-%b %H:%M'):>19}"
                    f" {t.exit_time.strftime('%d-%b %H:%M'):>19}"
                    f" {t.entry_price:>8.2f}"
                    f" {t.exit_price:>8.2f}"
                    f" {t.shares:>5}"
                    f" {pnl_sign+f'{t.pnl:.2f}':>10}"
                    f" {t.exit_reason:<14}"
                    f" {t.roc_at_entry:>8.2f}"
                    f" {t.roc_at_exit:>8.2f}"
                    f" {_partial_label(t):>12}"
                )

        # Per-symbol metrics
        print(f"\n{'='*90}")
        print("  SYMBOL-WISE METRICS")
        print(f"{'='*90}")

        col_w = {"sym": 22, "trades": 7, "wins": 5, "loss": 6,
                 "wr": 6, "pnl": 10, "avg": 9, "pf": 7,
                 "best": 9, "worst": 9, "dur": 7, "cons": 5}

        hdr = (
            f"  {'Symbol':<{col_w['sym']}} {'Trades':>{col_w['trades']}}"
            f" {'Wins':>{col_w['wins']}} {'Loss':>{col_w['loss']}}"
            f" {'Win%':>{col_w['wr']}} {'Total PnL':>{col_w['pnl']}}"
            f" {'Avg PnL':>{col_w['avg']}} {'PF':>{col_w['pf']}}"
            f" {'Best':>{col_w['best']}} {'Worst':>{col_w['worst']}}"
            f" {'AvgMin':>{col_w['dur']}} {'MaxCL':>{col_w['cons']}}"
        )
        print(hdr)
        print(f"  {'─'*88}")

        overall_pnl = 0.0
        overall_trades = overall_wins = overall_losses = 0

        for sym, trades in sorted(by_symbol.items()):
            m = _compute_metrics(sym, trades)
            overall_pnl    += m.total_pnl
            overall_trades += m.total_trades
            overall_wins   += m.wins
            overall_losses += m.losses

            pnl_s = f"{'+' if m.total_pnl >= 0 else ''}{m.total_pnl:.2f}"
            avg_s = f"{'+' if m.avg_pnl >= 0 else ''}{m.avg_pnl:.2f}"
            pf_s  = f"{m.profit_factor:.2f}" if m.profit_factor != float("inf") else "∞"

            print(
                f"  {m.symbol:<{col_w['sym']}} {m.total_trades:>{col_w['trades']}}"
                f" {m.wins:>{col_w['wins']}} {m.losses:>{col_w['loss']}}"
                f" {m.win_rate:>{col_w['wr']}.1f} {pnl_s:>{col_w['pnl']}}"
                f" {avg_s:>{col_w['avg']}} {pf_s:>{col_w['pf']}}"
                f" {m.best_trade:>{col_w['best']}.2f} {m.worst_trade:>{col_w['worst']}.2f}"
                f" {m.avg_duration_minutes:>{col_w['dur']}.1f} {m.max_consecutive_losses:>{col_w['cons']}}"
            )

        wr_overall = round(overall_wins / overall_trades * 100, 1) if overall_trades else 0.0
        pnl_s      = f"{'+' if overall_pnl >= 0 else ''}{overall_pnl:.2f}"
        print(f"  {'─'*88}")
        print(
            f"  {'OVERALL':<{col_w['sym']}} {overall_trades:>{col_w['trades']}}"
            f" {overall_wins:>{col_w['wins']}} {overall_losses:>{col_w['loss']}}"
            f" {wr_overall:>{col_w['wr']}.1f} {pnl_s:>{col_w['pnl']}}"
        )
        print(f"{'='*90}\n")

        # Separate consolidated trade summaries for CE and PE legs.
        ce_trades = [t for t in all_trades if t.option_type == "CE"]
        pe_trades = [t for t in all_trades if t.option_type == "PE"]
        ROCOptionStrategy._print_option_summary("CE (CALL) TRADE SUMMARY", ce_trades)
        ROCOptionStrategy._print_option_summary("PE (PUT) TRADE SUMMARY", pe_trades)

    @staticmethod
    def _print_option_summary(title: str, trades: list[ROCTradeResult]) -> None:
        """
        Print a consolidated metrics summary for a single option leg (all CE
        trades or all PE trades aggregated together).
        """
        print(f"{'='*90}")
        print(f"  {title}")
        print(f"{'='*90}")

        if not trades:
            print("  (no trades)\n")
            return

        m = _compute_metrics(title, trades)

        pnl_s = f"{'+' if m.total_pnl >= 0 else ''}{m.total_pnl:.2f}"
        avg_s = f"{'+' if m.avg_pnl >= 0 else ''}{m.avg_pnl:.2f}"
        pf_s  = f"{m.profit_factor:.2f}" if m.profit_factor != float("inf") else "∞"
        best_s  = f"{'+' if m.best_trade >= 0 else ''}{m.best_trade:.2f}"
        worst_s = f"{'+' if m.worst_trade >= 0 else ''}{m.worst_trade:.2f}"

        label_w = 22
        print(f"  {'Total trades':<{label_w}} {m.total_trades}")
        print(f"  {'Wins':<{label_w}} {m.wins}")
        print(f"  {'Losses':<{label_w}} {m.losses}")
        print(f"  {'Win rate':<{label_w}} {m.win_rate:.1f}%")
        print(f"  {'Total PnL':<{label_w}} {pnl_s}")
        print(f"  {'Avg PnL / trade':<{label_w}} {avg_s}")
        print(f"  {'Profit factor':<{label_w}} {pf_s}")
        print(f"  {'Best trade':<{label_w}} {best_s}")
        print(f"  {'Worst trade':<{label_w}} {worst_s}")
        print(f"  {'Avg duration (min)':<{label_w}} {m.avg_duration_minutes:.1f}")
        print(f"  {'Max consec. losses':<{label_w}} {m.max_consecutive_losses}")
        print(f"{'='*90}\n")
