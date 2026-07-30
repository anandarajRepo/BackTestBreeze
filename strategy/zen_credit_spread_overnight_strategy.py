"""
"Zen Credit Spread Overnight" (by Stratzy) — Nifty weekly-options backtest.
============================================================================

This module backtests an *overnight* Nifty credit-spread system modelled on the
publicly described "Zen Credit Spread Overnight" algo listed by Stratzy (and
deployable via DhanHQ). The published description of the strategy is:

  • Instrument : NIFTY 50 index weekly options.
  • Signal     : two "alpha" factors combining short-horizon momentum, volume
                 and volatility. A trade fires only when BOTH alphas agree —
                 both high  → bullish, both low → bearish.
  • Structure  : sell the ATM option and buy a protective wing 400 points away.
                     bullish → Bull Put Spread  (sell ATM PE, buy PE 400 below)
                     bearish → Bear Call Spread (sell ATM CE, buy CE 400 above)
  • Timing     : signals are only acted on inside a calm mid-session window
                 (~10:15–14:15 IST), avoiding the open/close volatility spikes.
  • Holding    : the position is HELD OVERNIGHT — carried across sessions to ride
                 theta decay — until a target/stop is hit or the weekly expiry
                 forces a square-off. (This is the "Overnight" in the name and
                 the key difference from the intraday CreditSpread strategy.)
  • Risk       : a stop-loss sized off the collected credit / spread width.

IMPORTANT — faithfulness note
-----------------------------
Zen's *exact* alpha formulas are proprietary; only a paraphrased description is
public, and the NSE cash-index feed carries no reliable per-minute volume. This
backtest therefore implements the **verifiable structure faithfully** (ATM short
leg, 400-pt wing, side selection, entry window, overnight hold, credit-based
exits) with a **transparent, configurable dual-alpha momentum-rank signal** that
approximates the published description:

  alpha1 = ts_rank over ``alpha1_lookback_min`` bars of the ``alpha_change_min``-
           minute spot return, normalised by that day's open.  (momentum rank)
  alpha2 = ts_rank over ``alpha2_lookback_min`` bars of that same return divided
           by rolling realised volatility.                     (vol-scaled rank)

``ts_rank`` is the percentile rank (0..1) of the most recent value within its
rolling window. A LONG (bullish) signal needs both alphas ≥ ``long_threshold``;
a SHORT (bearish) signal needs both ≤ ``short_threshold``. Every knob is exposed
on the constructor so the signal can be tuned toward the live algo's behaviour.

Combined P&L (per unit) for a credit spread:
    net_credit   = sell_entry − buy_entry           (collected at entry)
    exit_value   = sell_now   − buy_now             (cost to close now)
    per_unit_pnl = net_credit − exit_value
    total_pnl    = per_unit_pnl × lot_size × lots
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta

import pandas as pd

from models.zen_credit_spread_models import (
    ZenMetrics,
    ZenTradeResult,
    ZenWeekResult,
)
from services.nifty_option_service import NiftyOptionService
from strategy.adx_option_strategy import resample_candles


def _compute_metrics(label: str, trades: list[ZenTradeResult]) -> ZenMetrics:
    if not trades:
        return ZenMetrics(
            label=label, total_trades=0, wins=0, losses=0,
            win_rate=0.0, total_pnl=0.0, avg_pnl=0.0,
            profit_factor=0.0, best_trade=0.0, worst_trade=0.0,
            avg_hold_days=0.0, avg_duration_minutes=0.0,
            max_consecutive_losses=0,
        )

    pnls   = [t.pnl for t in trades]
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

    return ZenMetrics(
        label=label,
        total_trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=round(len(wins) / len(trades) * 100, 1),
        total_pnl=round(sum(pnls), 2),
        avg_pnl=round(sum(pnls) / len(trades), 2),
        profit_factor=profit_factor,
        best_trade=round(max(pnls), 2),
        worst_trade=round(min(pnls), 2),
        avg_hold_days=round(sum(t.hold_days for t in trades) / len(trades), 1),
        avg_duration_minutes=round(
            sum(t.duration_minutes for t in trades) / len(trades), 1
        ),
        max_consecutive_losses=max_consec,
    )


def _price_series(candles: list[dict] | None) -> pd.Series:
    """Build a datetime-indexed close-price Series from a list of OHLC dicts."""
    if not candles:
        return pd.Series(dtype=float)
    df = pd.DataFrame(candles)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["close"] = df["close"].astype(float)
    df = df.sort_values("datetime").drop_duplicates("datetime", keep="last")
    return df.set_index("datetime")["close"]


class ZenCreditSpreadOvernightStrategy:
    def __init__(
        self,
        nifty_service: NiftyOptionService,
        entry_start: time = time(10, 15),
        entry_end: time = time(14, 15),
        wing_distance: int = 400,
        alpha_change_min: int = 5,
        alpha1_lookback_min: int = 800,
        alpha2_lookback_min: int = 300,
        long_threshold: float = 0.8,
        short_threshold: float = 0.2,
        require_both_alphas: bool = True,
        trend_gate_enabled: bool = False,
        trend_lookback_days: int = 20,
        trend_ema_days: int = 20,
        trend_buffer_pct: float = 0.0,
        profit_target_pct: float = 50.0,
        stop_loss_mult: float = 2.0,
        trailing_stop_enabled: bool = False,
        trailing_stop_activation_pct: float = 40.0,
        trailing_stop_pct: float = 20.0,
        lot_size: int = 75,
        lots: int = 1,
        start_date: str = "",
        end_date: str = "",
        interval: str = "1second",
        spot_interval: str = "1minute",
        resample_seconds: int = 5,
        expiry_square_off: time = time(15, 25),
        cache_only: bool = False,
        market_holidays: set[date] | None = None,
    ):
        self.nifty_service = nifty_service
        # Mid-session window in which a signal is allowed to open a position.
        self.entry_start = entry_start
        self.entry_end   = entry_end
        # Distance (index points) from the ATM short strike to the protective
        # (long) wing. This is also the spread width / max-risk reference.
        self.wing_distance = wing_distance
        # Momentum horizon (minutes) whose return feeds both alpha factors.
        self.alpha_change_min = alpha_change_min
        # Rolling look-back windows (in spot bars) for each alpha's ts_rank.
        self.alpha1_lookback_min = alpha1_lookback_min
        self.alpha2_lookback_min = alpha2_lookback_min
        # Rank thresholds: both alphas ≥ long_threshold → bullish (bull put);
        # both alphas ≤ short_threshold → bearish (bear call).
        self.long_threshold  = long_threshold
        self.short_threshold = short_threshold
        # When False, only alpha1 is required (single-factor variant).
        self.require_both_alphas = require_both_alphas
        # Higher-timeframe trend gate. The dual-alpha signal is a short-horizon
        # momentum rank and whipsaws at trend inflections, opening credit spreads
        # AGAINST the medium-term trend (e.g. selling puts into a downtrend) that
        # then get run over. When enabled, a BULL_PUT is only allowed while spot
        # is above a daily-EMA trend reference and a BEAR_CALL only while below
        # it, so the entry aligns with the medium-term trend. The reference is an
        # EMA of daily closes over ``trend_ema_days``, seeded with
        # ``trend_lookback_days`` of extra history fetched before the week and
        # shifted one day (each day uses the EMA through the PRIOR completed daily
        # bar, so there is no intraday look-ahead). ``trend_buffer_pct`` requires
        # spot to clear the reference by a margin (% of the reference) before the
        # trade is allowed, keeping the gate from firing on marginal chop.
        self.trend_gate_enabled  = trend_gate_enabled
        self.trend_lookback_days = trend_lookback_days
        self.trend_ema_days      = trend_ema_days
        self.trend_buffer_pct    = trend_buffer_pct
        # Profit target as a % of the collected credit; stop-loss as a multiple
        # of the collected credit (a transparent proxy for the margin-based SL).
        self.profit_target_pct = profit_target_pct
        self.stop_loss_mult    = stop_loss_mult
        # Trailing stop-loss on the combined credit-spread P&L. Because a credit
        # spread profits as its value DECAYS, the trail is applied to the running
        # profit (not to a raw option price like the long-only strategies): the
        # strategy tracks the PEAK combined P&L reached since entry and, once that
        # peak has climbed to ``trailing_stop_activation_pct`` % of the collected
        # credit, arms a trailing stop that closes the position if the P&L gives
        # back ``trailing_stop_pct`` % of the credit from that peak. Both are
        # expressed as a % of the net credit (like ``profit_target_pct``) so the
        # trail scales with each week's collected premium. The activation gate
        # keeps the trail from firing on early noise; once armed it only ratchets
        # up (the exit level follows the peak and never loosens). Set
        # ``trailing_stop_enabled=False`` to disable.
        self.trailing_stop_enabled        = trailing_stop_enabled
        self.trailing_stop_activation_pct = trailing_stop_activation_pct
        self.trailing_stop_pct            = trailing_stop_pct
        self.lot_size = lot_size
        self.lots     = lots
        self.start_date = datetime.strptime(start_date, "%d-%b-%Y").date()
        self.end_date   = datetime.strptime(end_date,   "%d-%b-%Y").date()
        # ``interval`` is the option-leg fetch granularity (1-second for fine P&L
        # monitoring); ``spot_interval`` drives the alpha signal (1-minute cash).
        self.interval      = interval
        self.spot_interval = spot_interval
        self.resample_seconds = resample_seconds
        # Time on the EXPIRY day at which any still-open position is squared off.
        self.expiry_square_off = expiry_square_off
        self.cache_only = cache_only
        self.market_holidays = set(market_holidays) if market_holidays else set()

    @property
    def quantity(self) -> int:
        return self.lot_size * self.lots

    # ── Trend reference ────────────────────────────────────────────────────────

    def _build_trend_reference(
        self, win_start: date, expiry: date,
    ) -> dict[date, float]:
        """
        Build a per-trading-day daily-EMA trend reference for the trend gate.

        Fetches daily Nifty spot closes from ``trend_lookback_days`` calendar days
        before the week's start through the expiry, computes an EMA over
        ``trend_ema_days`` daily bars, and shifts it forward one bar so that each
        day's reference is the EMA of closes through the PRIOR completed session
        (no intraday look-ahead). Returns a ``{trading_date: ema_value}`` map;
        days without enough history are simply absent (the gate no-ops for them).

        Any fetch/parse failure degrades gracefully to an empty map, which leaves
        the signal ungated for the week rather than breaking the backtest.
        """
        # Extra calendar padding so the EMA has ``trend_ema_days`` seed bars even
        # across weekends/holidays before ``win_start``.
        pad_days = self.trend_lookback_days + self.trend_ema_days * 2 + 10
        start = win_start - timedelta(days=pad_days)
        from_dt = datetime(start.year, start.month, start.day, 9, 15, 0)
        to_dt   = datetime(expiry.year, expiry.month, expiry.day, 15, 30, 0)

        try:
            daily = self.nifty_service.get_nifty_spot_candles(
                start=from_dt, end=to_dt, interval="1day",
            )
        except Exception as exc:
            print(f"    [warn] trend reference fetch failed, gate off this week: {exc}")
            return {}

        if not daily:
            return {}

        df = pd.DataFrame(daily)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["close"] = df["close"].astype(float)
        df = df.sort_values("datetime").drop_duplicates("datetime", keep="last")
        df["day"] = df["datetime"].dt.date

        # One row per trading day (last close of the day), then EMA over days.
        daily_close = df.groupby("day")["close"].last()
        ema = daily_close.ewm(span=self.trend_ema_days, adjust=False).mean()
        # Shift forward one day: day D's reference uses closes through D-1.
        ema_prior = ema.shift(1)
        return {d: float(v) for d, v in ema_prior.items() if pd.notna(v)}

    # ── Signal construction ────────────────────────────────────────────────────

    def _build_signals(
        self,
        spot_candles: list[dict],
        trend_ref_by_day: dict[date, float] | None = None,
    ) -> pd.DataFrame:
        """
        Build the dual-alpha signal over a concatenated series of intraday spot
        bars spanning the whole expiry week.

        Returns a DataFrame indexed by datetime with columns:
            close, alpha1, alpha2, signal ("BULL_PUT" | "BEAR_CALL" | None)

        When the trend gate is enabled, ``trend_ref_by_day`` maps each trading
        date to its (prior-day) daily-EMA trend reference; a BULL_PUT is kept
        only if spot is above that reference and a BEAR_CALL only if below it.

        Returns are computed on the *sequential* intraday bar order, so the
        overnight gap between one session's close and the next session's open is
        a single bar step rather than a spurious jump; each day's return is
        normalised by that day's own open.
        """
        if not spot_candles:
            return pd.DataFrame()

        df = pd.DataFrame(spot_candles)
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        df = df.sort_values("datetime").drop_duplicates("datetime", keep="last")
        df = df.reset_index(drop=True)

        df["day"] = df["datetime"].dt.date
        day_open = df.groupby("day")["open"].transform("first")

        # Higher-timeframe trend reference (per bar, via its trading day). NaN
        # where the gate is off or no daily history is available for that day —
        # in which case the gate is a no-op and the signal is left unchanged.
        if trend_ref_by_day:
            df["trend_ref"] = df["day"].map(trend_ref_by_day).astype(float)
        else:
            df["trend_ref"] = pd.NA

        # ``alpha_change_min``-minute return over the sequential bar order.
        chg = df["close"] - df["close"].shift(self.alpha_change_min)
        chg_norm = chg / day_open

        # Rolling realised volatility of 1-bar returns (used to scale alpha2).
        one_bar_ret = df["close"].pct_change()
        vol = one_bar_ret.rolling(self.alpha_change_min, min_periods=2).std()
        vol = vol.replace(0.0, pd.NA)

        # ts_rank = percentile rank (0..1) of the most recent value in the window.
        df["alpha1"] = (
            chg_norm.rolling(self.alpha1_lookback_min, min_periods=self.alpha_change_min + 1)
            .rank(pct=True)
        )
        alpha2_raw = chg_norm / vol
        df["alpha2"] = (
            alpha2_raw.rolling(self.alpha2_lookback_min, min_periods=self.alpha_change_min + 1)
            .rank(pct=True)
        )

        def _signal(row) -> str | None:
            a1, a2 = row["alpha1"], row["alpha2"]
            if pd.isna(a1) or (self.require_both_alphas and pd.isna(a2)):
                return None
            if self.require_both_alphas:
                bull = a1 >= self.long_threshold and a2 >= self.long_threshold
                bear = a1 <= self.short_threshold and a2 <= self.short_threshold
            else:
                bull = a1 >= self.long_threshold
                bear = a1 <= self.short_threshold

            # Higher-timeframe trend gate: only take the credit spread when its
            # directional bias agrees with the daily trend. A bull put needs spot
            # above the trend reference (plus buffer); a bear call needs it below
            # (minus buffer). When no reference is available the gate is skipped.
            if self.trend_gate_enabled and pd.notna(row.get("trend_ref")):
                tref = float(row["trend_ref"])
                margin = self.trend_buffer_pct / 100.0 * tref
                bull = bull and row["close"] >= tref + margin
                bear = bear and row["close"] <= tref - margin

            if bull:
                return "BULL_PUT"
            if bear:
                return "BEAR_CALL"
            return None

        df["signal"] = df.apply(_signal, axis=1)
        return df.set_index("datetime")[["close", "alpha1", "alpha2", "signal"]]

    # ── Data orchestration ─────────────────────────────────────────────────────

    def _fetch_leg(
        self, strike: int, option_type: str, expiry: date,
        from_dt: datetime, to_dt: datetime,
    ) -> list[dict] | None:
        candles = self.nifty_service.get_option_candles(
            strike=strike, expiry_date=expiry, option_type=option_type,
            start=from_dt, end=to_dt, interval=self.interval, cache_only=self.cache_only,
        )
        if candles and self.resample_seconds > 1:
            candles = resample_candles(candles, self.resample_seconds)
        return candles

    def run_backtest(self) -> list[ZenWeekResult]:
        expiries = NiftyOptionService.weekly_wednesdays(self.start_date, self.end_date)
        effective_tf = (
            f"{self.resample_seconds}s" if self.resample_seconds > 1 else self.interval
        )
        both = "both alphas" if self.require_both_alphas else "alpha1 only"
        print(f"\n{'='*70}")
        print(f"  NIFTY ZEN CREDIT SPREAD — WEEKLY EXPIRY OVERNIGHT BACKTEST")
        print(f"  Period    : {self.start_date}  →  {self.end_date}")
        print(f"  Fetch TF  : {self.interval}  |  Effective TF: {effective_tf}"
              f"  |  Spot signal TF: {self.spot_interval}")
        print(f"  Signal    : {both}  |  chg {self.alpha_change_min}min"
              f"  |  lookbacks {self.alpha1_lookback_min}/{self.alpha2_lookback_min}"
              f"  |  thresholds {self.long_threshold}/{self.short_threshold}")
        gate = (
            f"daily-EMA {self.trend_ema_days}d"
            f" (lookback {self.trend_lookback_days}d, buffer {self.trend_buffer_pct:.2f}%)"
            if self.trend_gate_enabled else "off"
        )
        print(f"  TrendGate : {gate}")
        print(f"  Structure : sell ATM  |  wing {self.wing_distance} pts"
              f"  |  entry window {self.entry_start:%H:%M}–{self.entry_end:%H:%M}")
        trail = (
            f"arm {self.trailing_stop_activation_pct:.0f}% / give-back "
            f"{self.trailing_stop_pct:.0f}% credit"
            if self.trailing_stop_enabled else "off"
        )
        print(f"  Exits     : Target {self.profit_target_pct:.0f}% credit"
              f"  |  SL {self.stop_loss_mult:.1f}× credit"
              f"  |  Trail {trail}"
              f"  |  expiry square-off {self.expiry_square_off:%H:%M}")
        print(f"  Lot size  : {self.lot_size} × {self.lots} lot(s) = {self.quantity} units")
        print(f"  Expiries found: {len(expiries)}")
        print(f"{'='*70}\n")

        week_results: list[ZenWeekResult] = []
        for tuesday in expiries:
            result = self._run_week(tuesday)
            if result is not None:
                week_results.append(result)
        return week_results

    def _run_week(self, tuesday: date) -> ZenWeekResult | None:
        win_start, _ = NiftyOptionService.week_window(tuesday)
        expiry = NiftyOptionService.adjust_expiry_for_holidays(
            tuesday, self.market_holidays
        )
        if expiry != tuesday:
            print(f"  [holiday] Expiry {tuesday} is a holiday — rolled back to {expiry}")

        days = self.nifty_service.trading_days(win_start, expiry, self.market_holidays)
        if not days:
            return ZenWeekResult(expiry_date=expiry, reason="no trading days in week")

        print(f"  Week → expiry {expiry}  ({days[0]} … {days[-1]}, {len(days)} days)")

        from_dt = datetime(days[0].year, days[0].month, days[0].day, 9, 15, 0)
        to_dt   = datetime(expiry.year, expiry.month, expiry.day, 15, 30, 0)

        # ── Spot signal over the whole week ────────────────────────────────
        try:
            spot_candles = self.nifty_service.get_nifty_spot_candles(
                start=from_dt, end=to_dt, interval=self.spot_interval,
            )
            if self.spot_interval == "1second" and self.resample_seconds > 1:
                spot_candles = resample_candles(spot_candles, self.resample_seconds)
        except Exception as exc:
            print(f"    [error] spot fetch failed: {exc}")
            return ZenWeekResult(expiry_date=expiry, reason=f"spot fetch failed: {exc}")

        # ── Higher-timeframe trend reference (daily EMA, no look-ahead) ─────
        trend_ref_by_day: dict[date, float] = {}
        if self.trend_gate_enabled:
            trend_ref_by_day = self._build_trend_reference(win_start, expiry)

        signals = self._build_signals(spot_candles, trend_ref_by_day)
        if signals.empty:
            return ZenWeekResult(expiry_date=expiry, reason="no spot data for the week")

        # ── First in-window signal fires the (single) position for the week ─
        entry = self._find_entry(signals, days)
        if entry is None:
            return ZenWeekResult(expiry_date=expiry, reason="no in-window alpha signal")
        entry_dt, sig, entry_spot, a1, a2 = entry

        # ATM from the entry day's Nifty open (matches the framework convention).
        try:
            nifty_open = self.nifty_service.get_nifty_open(entry_dt.date())
        except Exception as exc:
            print(f"    [error] Nifty open on {entry_dt.date()}: {exc}")
            return ZenWeekResult(expiry_date=expiry, reason=f"no Nifty open: {exc}")
        atm = NiftyOptionService.atm_strike(nifty_open)

        if sig == "BULL_PUT":
            sell_strike, buy_strike, opt = atm, atm - self.wing_distance, "PE"
        else:  # BEAR_CALL
            sell_strike, buy_strike, opt = atm, atm + self.wing_distance, "CE"

        tref = trend_ref_by_day.get(entry_dt.date())
        tref_str = f"  trend {tref:.2f}" if tref is not None else ""
        print(f"    ENTRY {entry_dt:%d-%b %H:%M}  {sig}  spot {entry_spot:.2f}"
              f"  ATM {atm}  a1={a1:.2f} a2={a2:.2f}{tref_str}  → sell {sell_strike}{opt}"
              f" / buy {buy_strike}{opt}")

        # ── Fetch both legs from entry through expiry (spans overnight) ─────
        leg_from = datetime(entry_dt.year, entry_dt.month, entry_dt.day, 9, 15, 0)
        try:
            sell_candles = self._fetch_leg(sell_strike, opt, expiry, leg_from, to_dt)
            buy_candles  = self._fetch_leg(buy_strike,  opt, expiry, leg_from, to_dt)
        except Exception as exc:
            print(f"    [error] leg fetch failed: {exc}")
            return ZenWeekResult(expiry_date=expiry, reason=f"leg fetch failed: {exc}")

        sell_series = _price_series(sell_candles)
        buy_series  = _price_series(buy_candles)
        if sell_series.empty or buy_series.empty:
            missing = "short leg" if sell_series.empty else "protective leg"
            return ZenWeekResult(
                expiry_date=expiry,
                reason=f"signal fired but no option data for the {missing}",
            )

        trade = self._simulate(
            sig, opt, expiry, sell_strike, buy_strike,
            entry_dt, entry_spot, a1, a2, sell_series, buy_series, signals,
        )
        if trade is None:
            return ZenWeekResult(
                expiry_date=expiry,
                reason="net credit ≤ 0 at entry (spread not fillable)",
            )

        pnl_sign = "+" if trade.pnl >= 0 else ""
        print(f"    EXIT  {trade.exit_time:%d-%b %H:%M}  credit {trade.net_credit:.2f}"
              f"  pnl {pnl_sign}{trade.pnl:.2f}  ({trade.exit_reason},"
              f" held {trade.hold_days}d)")
        return ZenWeekResult(expiry_date=expiry, trade=trade)

    def _find_entry(
        self, signals: pd.DataFrame, days: list[date],
    ) -> tuple[datetime, str, float, float, float] | None:
        """First bar inside the entry window (any day) that carries a signal."""
        trading_days = set(days)
        for dt, row in signals.iterrows():
            pdt: datetime = dt.to_pydatetime()
            if pdt_date := pdt.date():
                if pdt_date not in trading_days:
                    continue
            t = pdt.time()
            if not (self.entry_start <= t <= self.entry_end):
                continue
            if row["signal"] is None:
                continue
            return pdt, row["signal"], float(row["close"]), \
                float(row["alpha1"]), float(row["alpha2"])
        return None

    def _simulate(
        self,
        sig: str,
        opt: str,
        expiry: date,
        sell_strike: int,
        buy_strike: int,
        entry_dt: datetime,
        entry_spot: float,
        a1: float,
        a2: float,
        sell_series: pd.Series,
        buy_series: pd.Series,
        signals: pd.DataFrame,
    ) -> ZenTradeResult | None:
        """Open the spread at ``entry_dt`` and monitor combined P&L to exit."""
        # Common monitoring timeline: every leg timestamp at/after entry, with
        # each leg forward-filled so both are always priced together (across
        # overnight gaps too).
        idx = sell_series.index.union(buy_series.index)
        idx = idx[idx >= pd.Timestamp(entry_dt)]
        if len(idx) == 0:
            return None
        sell = sell_series.reindex(idx, method="ffill")
        buy  = buy_series.reindex(idx, method="ffill")

        sell_entry = float(sell.iloc[0])
        buy_entry  = float(buy.iloc[0])
        if pd.isna(sell_entry) or pd.isna(buy_entry):
            return None
        net_credit = sell_entry - buy_entry
        if net_credit <= 0:
            return None

        breakeven = (
            sell_strike - net_credit if sig == "BULL_PUT"
            else sell_strike + net_credit
        )
        profit_target = self.profit_target_pct / 100.0 * net_credit * self.quantity
        stop_loss     = self.stop_loss_mult * net_credit * self.quantity
        # Trailing-stop thresholds in currency (both scale with the collected
        # credit). ``trail_arm_level`` is the peak profit that must be reached
        # before the trail arms; ``trail_giveback`` is how much of that peak may
        # be surrendered before the position is closed.
        trail_arm_level = (
            self.trailing_stop_activation_pct / 100.0 * net_credit * self.quantity
        )
        trail_giveback  = self.trailing_stop_pct / 100.0 * net_credit * self.quantity

        # Spot close series for exit-time spot reporting (ffill onto the leg idx).
        spot_close = signals["close"].reindex(idx, method="ffill")

        square_off_dt = datetime.combine(expiry, self.expiry_square_off)

        peak_pnl    = 0.0     # highest combined P&L seen since entry (starts flat)
        trail_armed = False   # set once peak_pnl reaches trail_arm_level

        exit_i = len(idx) - 1
        exit_reason = "EXPIRY_SQUARE_OFF"
        for i in range(len(idx)):
            ts: datetime = idx[i].to_pydatetime()
            sell_now = float(sell.iloc[i])
            buy_now  = float(buy.iloc[i])
            if pd.isna(sell_now) or pd.isna(buy_now):
                continue

            if ts >= square_off_dt:
                exit_i, exit_reason = i, "EXPIRY_SQUARE_OFF"
                break

            exit_value = sell_now - buy_now
            pnl = (net_credit - exit_value) * self.quantity

            # Track the running peak profit and arm the trail once it clears the
            # activation level (the peak only ratchets up, so the trail tightens
            # but never loosens).
            if pnl > peak_pnl:
                peak_pnl = pnl
            if (
                self.trailing_stop_enabled
                and not trail_armed
                and peak_pnl >= trail_arm_level
            ):
                trail_armed = True

            if pnl >= profit_target:
                exit_i, exit_reason = i, "PROFIT_TARGET"
                break
            # Trailing stop: once armed, close if the P&L gives back
            # ``trail_giveback`` from its peak (checked before the hard stop so a
            # profit-locking exit is reported as TRAILING_STOP rather than a loss).
            if (
                trail_armed
                and self.trailing_stop_pct > 0
                and pnl <= peak_pnl - trail_giveback
            ):
                exit_i, exit_reason = i, "TRAILING_STOP"
                break
            if pnl <= -stop_loss:
                exit_i, exit_reason = i, "STOP_LOSS"
                break

        exit_dt   = idx[exit_i].to_pydatetime()
        sell_exit = float(sell.iloc[exit_i])
        buy_exit  = float(buy.iloc[exit_i])
        exit_value = sell_exit - buy_exit
        pnl = (net_credit - exit_value) * self.quantity
        spot_exit = float(spot_close.iloc[exit_i]) if not pd.isna(
            spot_close.iloc[exit_i]
        ) else entry_spot

        return ZenTradeResult(
            direction=sig,
            spread_type="BULL_PUT_SPREAD" if sig == "BULL_PUT" else "BEAR_CALL_SPREAD",
            option_type=opt,
            expiry_date=expiry,
            sell_strike=sell_strike,
            buy_strike=buy_strike,
            entry_time=entry_dt,
            exit_time=exit_dt,
            sell_entry=round(sell_entry, 2),
            buy_entry=round(buy_entry, 2),
            sell_exit=round(sell_exit, 2),
            buy_exit=round(buy_exit, 2),
            net_credit=round(net_credit, 2),
            exit_value=round(exit_value, 2),
            spread_width=abs(sell_strike - buy_strike),
            quantity=self.quantity,
            pnl=round(pnl, 2),
            exit_reason=exit_reason,
            breakeven=round(breakeven, 2),
            spot_at_entry=round(entry_spot, 2),
            spot_at_exit=round(spot_exit, 2),
            entry_alpha1=round(a1, 3),
            entry_alpha2=round(a2, 3),
            hold_days=(exit_dt.date() - entry_dt.date()).days,
            duration_minutes=int((exit_dt - entry_dt).total_seconds() / 60),
        )

    # ── Reporting ──────────────────────────────────────────────────────────────

    @staticmethod
    def print_report(week_results: list[ZenWeekResult]) -> None:
        all_trades = [w.trade for w in week_results if w.trade is not None]

        sep = "─" * 128
        print(f"\n{'='*128}")
        print("  RESULTS BY WEEK")
        print(f"{'='*128}")

        header = (
            f"  {'Expiry':<12} {'Spread':<18} {'Strikes':>12}"
            f" {'Entry':>15} {'Exit':>15}"
            f" {'Credit':>8} {'ExitVal':>8} {'Hold':>5} {'Qty':>5}"
            f" {'PnL':>11} {'Reason':<18}"
        )
        print(header)
        print(f"  {sep}")

        for w in sorted(week_results, key=lambda x: x.expiry_date):
            if w.trade is None:
                print(f"  {str(w.expiry_date):<12} no trade — {w.reason}")
                continue
            t = w.trade
            pnl_sign = "+" if t.pnl >= 0 else ""
            print(
                f"  {str(w.expiry_date):<12}"
                f" {t.spread_type:<18}"
                f" {f'{t.sell_strike}/{t.buy_strike}':>12}"
                f" {t.entry_time.strftime('%d-%b %H:%M'):>15}"
                f" {t.exit_time.strftime('%d-%b %H:%M'):>15}"
                f" {t.net_credit:>8.2f}"
                f" {t.exit_value:>8.2f}"
                f" {t.hold_days:>4}d"
                f" {t.quantity:>5}"
                f" {pnl_sign+f'{t.pnl:.2f}':>11}"
                f" {t.exit_reason:<18}"
            )

        print(f"\n{'='*128}")
        print("  METRICS")
        print(f"{'='*128}")

        by_dir: dict[str, list[ZenTradeResult]] = defaultdict(list)
        for t in all_trades:
            by_dir[t.spread_type].append(t)

        col_w = {"lbl": 20, "trades": 7, "wins": 5, "loss": 6,
                 "wr": 6, "pnl": 12, "avg": 10, "pf": 7,
                 "best": 10, "worst": 10, "hold": 7, "dur": 8, "cons": 5}

        hdr = (
            f"  {'Spread':<{col_w['lbl']}} {'Trades':>{col_w['trades']}}"
            f" {'Wins':>{col_w['wins']}} {'Loss':>{col_w['loss']}}"
            f" {'Win%':>{col_w['wr']}} {'Total PnL':>{col_w['pnl']}}"
            f" {'Avg PnL':>{col_w['avg']}} {'PF':>{col_w['pf']}}"
            f" {'Best':>{col_w['best']}} {'Worst':>{col_w['worst']}}"
            f" {'AvgHold':>{col_w['hold']}} {'AvgMin':>{col_w['dur']}}"
            f" {'MaxCL':>{col_w['cons']}}"
        )
        print(hdr)
        print(f"  {'─'*118}")

        def _print_row(m: ZenMetrics) -> None:
            pnl_s = f"{'+' if m.total_pnl >= 0 else ''}{m.total_pnl:.2f}"
            avg_s = f"{'+' if m.avg_pnl >= 0 else ''}{m.avg_pnl:.2f}"
            pf_s  = f"{m.profit_factor:.2f}" if m.profit_factor != float("inf") else "∞"
            print(
                f"  {m.label:<{col_w['lbl']}} {m.total_trades:>{col_w['trades']}}"
                f" {m.wins:>{col_w['wins']}} {m.losses:>{col_w['loss']}}"
                f" {m.win_rate:>{col_w['wr']}.1f} {pnl_s:>{col_w['pnl']}}"
                f" {avg_s:>{col_w['avg']}} {pf_s:>{col_w['pf']}}"
                f" {m.best_trade:>{col_w['best']}.2f} {m.worst_trade:>{col_w['worst']}.2f}"
                f" {m.avg_hold_days:>{col_w['hold']}.1f} {m.avg_duration_minutes:>{col_w['dur']}.1f}"
                f" {m.max_consecutive_losses:>{col_w['cons']}}"
            )

        for label, trades in sorted(by_dir.items()):
            _print_row(_compute_metrics(label, trades))

        print(f"  {'─'*118}")
        _print_row(_compute_metrics("OVERALL", all_trades))
        print(f"{'='*128}\n")
