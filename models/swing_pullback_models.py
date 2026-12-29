from dataclasses import dataclass
from datetime import date


@dataclass
class SwingTrade:
    symbol: str
    entry_date: date
    exit_date: date
    quantity: int
    entry_price: float
    exit_price: float
    exit_reason: str  # "stop_loss", "trailing_stop", "trend_break", "time_stop" or "end_of_data"
    holding_days: int  # calendar days
    pnl: float         # net of charges
    return_pct: float  # net of charges, on the entry value
    r_multiple: float  # pnl / initial rupee risk
