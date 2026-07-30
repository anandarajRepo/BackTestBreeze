from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass
class ZenTradeResult:
    """
    Result of a single "Zen Credit Spread Overnight" position.

    The position is a two-leg defined-risk credit spread opened intraday and
    HELD OVERNIGHT (across one or more sessions) until a target/stop is hit or
    the weekly expiry forces a square-off:

      • BULL_PUT  → Bull Put Spread  : sell ATM PE + buy protective PE ``wing`` below
      • BEAR_CALL → Bear Call Spread : sell ATM CE + buy protective CE ``wing`` above

    ``net_credit`` is the per-unit premium collected at entry
    (sell_entry − buy_entry). ``exit_value`` is the per-unit cost to close the
    spread at exit (sell_exit − buy_exit). The per-unit P&L is
    (net_credit − exit_value); ``pnl`` is that move scaled by lot_size × lots.

    Max profit  = net_credit                      (both legs expire worthless)
    Max risk    = spread_width − net_credit        (spot beyond the long strike)
    Breakeven   = short_strike − net_credit  (bull put)
                = short_strike + net_credit  (bear call)
    """
    direction: str            # "BULL_PUT" or "BEAR_CALL"
    spread_type: str          # "BULL_PUT_SPREAD" or "BEAR_CALL_SPREAD"
    option_type: str          # "PE" (bull put) or "CE" (bear call)
    expiry_date: date
    sell_strike: int          # short (ATM) leg
    buy_strike: int           # long (protective, ``wing`` away) leg
    entry_time: datetime
    exit_time: datetime
    sell_entry: float         # premium received for the short leg
    buy_entry: float          # premium paid for the long leg
    sell_exit: float          # short-leg premium at exit
    buy_exit: float           # long-leg premium at exit
    net_credit: float         # sell_entry − buy_entry (per unit, collected)
    exit_value: float         # sell_exit − buy_exit    (per unit, cost to close)
    spread_width: int         # |sell_strike − buy_strike| (max risk reference)
    quantity: int             # total units (lot_size × lots)
    pnl: float
    exit_reason: str          # "PROFIT_TARGET" | "STOP_LOSS" | "TRAILING_STOP" | "EXPIRY_SQUARE_OFF"
    breakeven: float          # short_strike ∓ net_credit
    spot_at_entry: float      # Nifty spot when the spread was opened
    spot_at_exit: float       # Nifty spot when the spread was closed
    entry_alpha1: float       # alpha-1 rank at entry (0..1)
    entry_alpha2: float       # alpha-2 rank at entry (0..1)
    hold_days: int            # number of calendar days the position was held
    duration_minutes: int     # entry→exit span in minutes (spans nights)


@dataclass
class ZenWeekResult:
    """Outcome for one weekly-expiry cycle (at most one Zen position per week)."""
    expiry_date: date
    trade: ZenTradeResult | None = None
    reason: str = ""          # why no trade was taken (when ``trade`` is None)


@dataclass
class ZenMetrics:
    label: str
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    profit_factor: float
    best_trade: float
    worst_trade: float
    avg_hold_days: float
    avg_duration_minutes: float
    max_consecutive_losses: int
