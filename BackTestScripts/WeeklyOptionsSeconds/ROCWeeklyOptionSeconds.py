"""
Nifty 50 Weekly Options — ROC (Rate of Change) Momentum Backtest  (1-second data)
=================================================================================

The ROC indicator measures the percentage change in an option's own price over
a fixed lookback window:

    ROC% = (close[i] - close[i - ROC_PERIOD]) / close[i - ROC_PERIOD] * 100

Both legs (CE and PE) are traded on their OWN price momentum — a rising ROC
means the option premium is accelerating upward.

Entry (volume must be good: entry bar volume >= VOLUME_FACTOR × rolling-avg
volume). Direction depends on ENABLE_REVERSAL_ENTRY:
  True  (reversal) : ROC crossing below -ROC_BUY_THRESHOLD → BUY,
                     ROC crossing above +ROC_SELL_THRESHOLD → SELL.
  False (momentum) : ROC crossing above +ROC_BUY_THRESHOLD → BUY,
                     ROC crossing below -ROC_SELL_THRESHOLD → SELL.
ENTRY_SIDE restricts which of these are taken: "BUY", "SELL" or "BOTH".
A SELL shorts the option and its exits are mirrored.

Exit (described for a BUY):
  - ROC reversal (optional; ROC crosses back below ROC_EXIT_THRESHOLD)
  - Trailing stop-loss (optional, percentage-based; see TRAILING_STOP_* config)
  - Break-even stop (optional; see BREAKEVEN_* config)
  - Partial profit booking, then breakeven + trailing stop on the remainder
    (optional; see PARTIAL_BOOK_* config)
  - Square-off at 15:20 IST
  - No new entries before 9:30 or after 14:45
  - Max 5 trades per day per symbol

Usage:
  1. Set START_DATE / END_DATE to the desired backtest window (DD-Mon-YYYY).
  2. Set RESAMPLE_SECONDS to the desired candle size for the strategy:
       1  → raw 1-second bars (no resampling)
       5  → 5-second bars
       10 → 10-second bars
       15 → 15-second bars
       30 → 30-second bars
       45 → 45-second bars
       60 → 60-second (1-minute) bars
     Any positive integer is accepted.
  Data is always fetched as 1-second bars from Breeze; resampling is done
  locally before the ROC indicator and strategy logic run.
"""

import os
from datetime import date

from breeze_connect import BreezeConnect
from dotenv import load_dotenv

from services.nifty_option_service import NiftyOptionService
from strategy.roc_option_seconds_strategy import ROCOptionStrategy

load_dotenv()

# ── Session ───────────────────────────────────────────────────────────────────

breeze = BreezeConnect(api_key=os.getenv("BREEZE_API_KEY"))
breeze.generate_session(
    api_secret=os.getenv("BREEZE_API_SECRET"),
    session_token=os.getenv("BREEZE_SESSION_TOKEN"),
)
print("Session Generated Successfully\n")

# ── Configuration ─────────────────────────────────────────────────────────────

START_DATE        = "01-Oct-2026"   # format: DD-Mon-YYYY
END_DATE          = "31-Dec-2026"   # format: DD-Mon-YYYY

CAPITAL           = 100_000.0       # capital per contract (used for position sizing)
ROC_PERIOD        = 18              # lookback period (in bars) for ROC calculation

# Option leg toggle. Restrict the backtest to a single option side:
#   "CE"   → test only CALL options
#   "PE"   → test only PUT options
#   "BOTH" → test both legs (default)
OPTION_SIDE       = "BOTH"

# Master toggle for the entry direction.
#   True  : reversal — BUY on a fall to -ROC_BUY_THRESHOLD,
#                      SELL on a rise to +ROC_SELL_THRESHOLD
#   False : momentum — BUY on a rise to +ROC_BUY_THRESHOLD,
#                      SELL on a fall to -ROC_SELL_THRESHOLD
ENABLE_REVERSAL_ENTRY = True
# Toggle for which side(s) to take entries on.
#   "BOTH" : BUY and SELL entries
#   "BUY"  : BUY entries only
#   "SELL" : SELL entries only
# A crossover on the disabled side is ignored and the scan carries on, so a
# later crossover on the enabled side can still be taken that day.
ENTRY_SIDE = "BUY"   # "BUY" | "SELL" | "BOTH"
if ENTRY_SIDE not in ("BUY", "SELL", "BOTH"):
    raise ValueError(f"Unknown ENTRY_SIDE '{ENTRY_SIDE}'. Use 'BUY', 'SELL' or 'BOTH'.")

# Entry triggers: the ROC percentage (price change over ROC_PERIOD bars) that
# has to be crossed. Raise them to demand a stronger move before entering.
ROC_BUY_THRESHOLD  = 18.0
ROC_SELL_THRESHOLD = 18.0

# Exit trigger. While in position, the trade is closed when ROC crosses back
# BELOW ROC_EXIT_THRESHOLD (momentum has faded). 0.0 exits when ROC turns flat/
# negative; set it above 0 to exit earlier while momentum is still mildly
# positive, or below 0 to give the trade more room.
# Set ROC_EXIT_ENABLED to False to switch this exit off; positions are then
# closed only by the stops below and the 15:20 square-off.
ROC_EXIT_ENABLED   = False
ROC_EXIT_THRESHOLD = 1.0

# Volume confirmation for entries. The entry bar's volume must be at least
# VOLUME_FACTOR times the rolling-average volume (over ROC_PERIOD bars) for the
# ROC crossover signal to be taken. 1.0 = at least average volume; >1.0 demands
# an above-average ("good") volume surge. Set to 0 to disable the volume filter.
VOLUME_FACTOR     = 1.5

# ── Partial Profit Booking / Trailing Stop ────────────────────────────────────

ENABLE_PARTIAL_BOOKING   = True
PARTIAL_BOOK_TRIGGER_PCT = 5.0   # book partial once price moves 1% in favour of entry
PARTIAL_BOOK_FRACTION    = 0.5   # book 50% of the position at the trigger
TRAILING_STOP_PCT        = 1.0   # trail the remaining 50% by this % off the peak
# After the partial is booked the stop on the remaining position is moved to the
# entry price (breakeven), so a full retrace can no longer turn the trade red.

# Initial stop-loss on the full position, used until the partial is booked.
# Only applies when ENABLE_PARTIAL_BOOKING is True.
STOP_LOSS_PCT            = 5.0

# Trailing stop switch. With partial booking on, it controls the trail on the
# remaining position. With it off, the stop trails TRAILING_STOP_PCT percent
# below the highest price reached since entry, on the full position.
TRAILING_STOP_ENABLED    = True

# Break-even stop (only when ENABLE_PARTIAL_BOOKING is False). Once the option
# price moves BREAKEVEN_TRIGGER_PCT percent above entry, the stop-loss is moved
# up to the entry price.
BREAKEVEN_ENABLED        = True
BREAKEVEN_TRIGGER_PCT    = 5.0

# Always fetch raw 1-second bars from Breeze; resampling is done locally.
INTERVAL          = "1second"

# Candle size (in seconds) used for the strategy.
# Supported examples: 1, 5, 10, 15, 30, 45, 60, 120, 300, …
# Set to 1 to use raw 1-second bars without any resampling.
RESAMPLE_SECONDS  = 60

# Print the final resampled DataFrame (with the ROC indicator) alongside the
# trades for each option contract before the summary report.
PRINT_RESAMPLED   = False

# When True, candle data is served ONLY from the local cache — no Breeze API
# calls are made. Any expiry whose data is not already cached is skipped and the
# backtest moves on to the next expiry.
# When False, data is read from cache as usual, and any data not present in the
# cache is fetched from the Breeze API via a historical-data request.
CACHE_ONLY        = True

# When True, a fresh ATM strike is chosen for EACH trading day from that day's
# Nifty 9:15 open (weekends and market holidays are skipped automatically), and
# each day is traded independently against its own ATM option contract.
# When False (default), a single ATM strike is anchored to the week's Monday
# open and traded across the whole expiry window.
PER_DAY_ATM       = True

# NSE market holidays for 2026. When a Tuesday weekly expiry falls on one of
# these dates, the expiry is rolled back to the previous trading day (skipping
# weekends and any further holidays).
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

    strategy = ROCOptionStrategy(
        nifty_service=nifty_service,
        capital=CAPITAL,
        roc_period=ROC_PERIOD,
        roc_buy_threshold=ROC_BUY_THRESHOLD,
        roc_sell_threshold=ROC_SELL_THRESHOLD,
        reversal_entry=ENABLE_REVERSAL_ENTRY,
        entry_side=ENTRY_SIDE,
        roc_exit_threshold=ROC_EXIT_THRESHOLD,
        roc_exit_enabled=ROC_EXIT_ENABLED,
        volume_factor=VOLUME_FACTOR,
        start_date=START_DATE,
        end_date=END_DATE,
        interval=INTERVAL,
        resample_seconds=RESAMPLE_SECONDS,
        print_resampled=PRINT_RESAMPLED,
        cache_only=CACHE_ONLY,
        market_holidays=MARKET_HOLIDAYS,
        per_day_atm=PER_DAY_ATM,
        trailing_stop_enabled=TRAILING_STOP_ENABLED,
        trailing_stop_pct=TRAILING_STOP_PCT,
        breakeven_enabled=BREAKEVEN_ENABLED,
        breakeven_trigger_pct=BREAKEVEN_TRIGGER_PCT,
        option_side=OPTION_SIDE,
        partial_booking_enabled=ENABLE_PARTIAL_BOOKING,
        partial_book_trigger_pct=PARTIAL_BOOK_TRIGGER_PCT,
        partial_book_fraction=PARTIAL_BOOK_FRACTION,
        stop_loss_pct=STOP_LOSS_PCT,
    )

    expiry_results = strategy.run_weekly_backtest()
    ROCOptionStrategy.print_report(expiry_results)
