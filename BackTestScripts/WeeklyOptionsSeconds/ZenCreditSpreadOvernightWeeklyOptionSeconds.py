"""
Nifty 50 Weekly Options — "Zen Credit Spread Overnight" Backtest (1-second data)
================================================================================

Backtest of the overnight Nifty credit-spread system modelled on Stratzy's
publicly described "Zen Credit Spread Overnight" algo (deployable via DhanHQ).

What it does each expiry week (at most ONE position per week):
  • Signal   : a dual-alpha momentum-rank signal on the Nifty spot. When both
               alphas are high the bias is bullish; when both are low it is
               bearish. (Approximates Zen's published two-alpha description —
               see the strategy module docstring for the exact caveats.)
  • Entry    : the FIRST in-window signal (10:15–14:15 IST) opens the spread.
                   bullish → Bull Put Spread  (sell ATM PE, buy PE WING below)
                   bearish → Bear Call Spread (sell ATM CE, buy CE WING above)
  • Overnight: the position is HELD ACROSS SESSIONS (this is the "Overnight"
               part) until a target/stop hits or the weekly expiry squares it off.
  • Exits    : combined P&L ≥ PROFIT_TARGET_PCT % of credit  → PROFIT_TARGET
               combined P&L ≤ −STOP_LOSS_MULT × credit       → STOP_LOSS
               expiry day EXPIRY_SQUARE_OFF time             → EXPIRY_SQUARE_OFF

Key mechanics:
  • Max profit = net credit collected (both legs expire worthless).
  • Max risk   = wing width − net credit (spot beyond the long strike).
  • Breakeven  = ATM − net credit (bull put) / ATM + net credit (bear call).

Usage:
  1. Set START_DATE / END_DATE to the desired backtest window (DD-Mon-YYYY).
  2. Tune WING_DISTANCE (the protective width; 400 pts per the published algo)
     and the alpha knobs to steer the signal.
  3. Set RESAMPLE_SECONDS to the candle size for combined-P&L monitoring
     (1 → raw 1-second bars; any positive integer accepted). Option legs are
     always fetched as 1-second bars from Breeze and resampled locally.
"""

import os
from datetime import date, time

from breeze_connect import BreezeConnect
from dotenv import load_dotenv

from services.nifty_option_service import NiftyOptionService
from strategy.zen_credit_spread_overnight_strategy import (
    ZenCreditSpreadOvernightStrategy,
)

load_dotenv()

# ── Session ───────────────────────────────────────────────────────────────────

breeze = BreezeConnect(api_key=os.getenv("BREEZE_API_KEY"))
breeze.generate_session(
    api_secret=os.getenv("BREEZE_API_SECRET"),
    session_token=os.getenv("BREEZE_SESSION_TOKEN"),
)
print("Session Generated Successfully\n")

# ── Configuration ─────────────────────────────────────────────────────────────

START_DATE = "01-Jan-2026"   # format: DD-Mon-YYYY
END_DATE   = "28-Jul-2026"   # format: DD-Mon-YYYY

# Mid-session window (IST) in which a signal may open the position, matching the
# published algo's ~10:15–14:15 calm window (avoids open/close volatility).
ENTRY_START = time(10, 15)
ENTRY_END   = time(14, 15)

# Distance (index points) from the ATM short strike to the protective long wing.
# This is the spread width and the max-risk reference. The published algo uses
# 400-point wings.
WING_DISTANCE = 400

# ── Alpha signal knobs (approximation of the two published alphas) ──────────────
# Momentum horizon (minutes) whose spot return feeds both alpha factors.
ALPHA_CHANGE_MIN     = 5
# Rolling look-back windows (in spot bars) for each alpha's percentile (ts_rank).
ALPHA1_LOOKBACK_MIN  = 800
ALPHA2_LOOKBACK_MIN  = 300
# Rank thresholds: both alphas ≥ LONG → bullish (bull put); both ≤ SHORT →
# bearish (bear call).
LONG_THRESHOLD       = 0.8
SHORT_THRESHOLD      = 0.2
# When False, only alpha1 is required (single-factor variant for experimentation).
REQUIRE_BOTH_ALPHAS  = True

# ── Higher-timeframe trend gate ────────────────────────────────────────────────
# The dual-alpha signal is a SHORT-horizon momentum rank, so at trend inflections
# it whipsaws and opens credit spreads AGAINST the medium-term trend (e.g. selling
# puts into a decline) that then get run over to the hard stop. When enabled, this
# gate only allows a BULL_PUT while spot is above a daily-EMA trend reference and a
# BEAR_CALL only while below it, aligning each entry with the medium-term trend.
TREND_GATE_ENABLED   = True
# Extra history (calendar days before the week) fetched to seed the EMA.
TREND_LOOKBACK_DAYS  = 20
# EMA span (in daily bars) for the trend reference.
TREND_EMA_DAYS       = 20
# Require spot to clear the reference by this % of it before a trade is allowed
# (0.0 = gate on the raw EMA cross; raise it to demand a clearer trend).
TREND_BUFFER_PCT     = 0.0

# Profit target as a % of the collected net credit.
PROFIT_TARGET_PCT = 100.0
# Stop-loss as a multiple of the collected net credit (transparent proxy for the
# published margin-based stop).
STOP_LOSS_MULT    = 1.25

# ── Trailing stop-loss (on the combined credit-spread P&L) ─────────────────────
# A credit spread profits as its value decays, so the trail follows the running
# PROFIT: the strategy tracks the peak combined P&L since entry and, once that
# peak reaches TRAILING_STOP_ACTIVATION_PCT % of the collected credit, arms a
# trailing stop that closes the position if the P&L gives back
# TRAILING_STOP_PCT % of the credit from that peak. This locks in profit on a
# spread that has moved favourably but then starts to reverse, before it can
# reach the fixed stop-loss. Set TRAILING_STOP_ENABLED = False to disable.
TRAILING_STOP_ENABLED        = True
TRAILING_STOP_ACTIVATION_PCT = 40.0
TRAILING_STOP_PCT            = 20.0

# Nifty lot size and number of lots traded per leg.
LOT_SIZE = 75
LOTS     = 1

# Always fetch raw 1-second bars for the OPTION legs from Breeze; resampling is
# done locally to RESAMPLE_SECONDS below.
INTERVAL = "1second"

# Timeframe for the Nifty SPOT series that drives the alpha signal. Kept at
# 1-minute: Breeze's 1-second cash-index history is unreliable (often only a
# late/partial slice of the session), whereas the 1-minute cash feed reliably
# covers the full week that the overnight signal needs.
SPOT_INTERVAL = "1minute"

# Candle size (seconds) used for combined-P&L monitoring of the option legs.
# Set to 1 to use raw 1-second bars without any resampling.
RESAMPLE_SECONDS = 5

# Time on the EXPIRY day at which any still-open position is squared off.
EXPIRY_SQUARE_OFF = time(15, 15)

# When True, candle data is served ONLY from the local cache — no Breeze API
# calls. Any week whose data is not already cached is skipped.
CACHE_ONLY = True

# NSE market holidays for 2026. When a Tuesday weekly expiry falls on one of
# these dates, the expiry is rolled back to the previous trading day.
MARKET_HOLIDAYS = {
    date(2026, 1, 26),   # Republic Day            (Monday)
    date(2026, 3, 3),    # Holi                    (Tuesday)
    date(2026, 3, 26),   # Shri Ram Navami         (Thursday)
    date(2026, 3, 31),   # Shri Mahavir Jayanti    (Tuesday)
    date(2026, 4, 3),    # Good Friday             (Friday)
    date(2026, 4, 14),   # Dr. Ambedkar Jayanti    (Tuesday)
    date(2026, 5, 1),    # Maharashtra Day         (Friday)
    date(2026, 5, 28),   # Bakri Id (Eid-al-Adha)  (Thursday)
    date(2026, 6, 26),   # Moharram                (Friday)
    date(2026, 8, 15),   # Independence Day        (Saturday)
    date(2026, 9, 14),   # Ganesh Chaturthi        (Monday)
    date(2026, 10, 2),   # Mahatma Gandhi Jayanti  (Friday)
    date(2026, 11, 8),   # Diwali Laxmi Pujan      (Sunday)
    date(2026, 11, 10),  # Diwali Balipratipada    (Tuesday)
    date(2026, 11, 24),  # Guru Nanak Jayanti      (Tuesday)
    date(2026, 12, 25),  # Christmas               (Friday)
}

# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    nifty_service = NiftyOptionService(breeze)

    strategy = ZenCreditSpreadOvernightStrategy(
        nifty_service=nifty_service,
        entry_start=ENTRY_START,
        entry_end=ENTRY_END,
        wing_distance=WING_DISTANCE,
        alpha_change_min=ALPHA_CHANGE_MIN,
        alpha1_lookback_min=ALPHA1_LOOKBACK_MIN,
        alpha2_lookback_min=ALPHA2_LOOKBACK_MIN,
        long_threshold=LONG_THRESHOLD,
        short_threshold=SHORT_THRESHOLD,
        require_both_alphas=REQUIRE_BOTH_ALPHAS,
        trend_gate_enabled=TREND_GATE_ENABLED,
        trend_lookback_days=TREND_LOOKBACK_DAYS,
        trend_ema_days=TREND_EMA_DAYS,
        trend_buffer_pct=TREND_BUFFER_PCT,
        profit_target_pct=PROFIT_TARGET_PCT,
        stop_loss_mult=STOP_LOSS_MULT,
        trailing_stop_enabled=TRAILING_STOP_ENABLED,
        trailing_stop_activation_pct=TRAILING_STOP_ACTIVATION_PCT,
        trailing_stop_pct=TRAILING_STOP_PCT,
        lot_size=LOT_SIZE,
        lots=LOTS,
        start_date=START_DATE,
        end_date=END_DATE,
        interval=INTERVAL,
        spot_interval=SPOT_INTERVAL,
        resample_seconds=RESAMPLE_SECONDS,
        expiry_square_off=EXPIRY_SQUARE_OFF,
        cache_only=CACHE_ONLY,
        market_holidays=MARKET_HOLIDAYS,
    )

    week_results = strategy.run_backtest()
    ZenCreditSpreadOvernightStrategy.print_report(week_results)
