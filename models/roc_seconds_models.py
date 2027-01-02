from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass
class ROCTradeResult:
    symbol: str
    option_type: str          # "CE" or "PE"
    strike: int
    expiry_date: date
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    exit_reason: str          # "ROC_REVERSAL" | "TRAILING_STOP" | "BREAKEVEN" | "STOP_LOSS" | "SQUARE_OFF"
    roc_at_entry: float
    roc_at_exit: float
    duration_minutes: int
    partial_exit_price: float | None = None   # price at which the partial was booked
    partial_quantity: int = 0                 # quantity booked at the partial
    direction: str = "BUY"                    # "BUY" (long) or "SELL" (short)


@dataclass
class WeeklyExpiryResult:
    expiry_date: date
    atm_strike: int
    nifty_open: float
    ce_trades: list[ROCTradeResult] = field(default_factory=list)
    pe_trades: list[ROCTradeResult] = field(default_factory=list)

    @property
    def all_trades(self) -> list[ROCTradeResult]:
        return self.ce_trades + self.pe_trades


@dataclass
class SymbolMetrics:
    symbol: str
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    profit_factor: float
    best_trade: float
    worst_trade: float
    avg_duration_minutes: float
    max_consecutive_losses: int
