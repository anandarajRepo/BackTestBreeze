"""
Intraday data service for Open Range Breakout backtest via Breeze API.
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta
from time import monotonic, sleep

from breeze_connect import BreezeConnect

from services.candle_cache import CandleCache
from services.nifty_option_service import NiftyOptionService


class BreezeRateLimitError(RuntimeError):
    """Breeze kept rejecting requests for exceeding its call limit."""


class ORBDataService:
    # Breeze allows about 100 calls a minute; space requests to stay under it.
    _MIN_REQUEST_GAP_SECONDS = 0.65
    _MAX_ATTEMPTS = 3
    _RETRY_WAIT_SECONDS = 2
    _RATE_LIMIT_WAIT_SECONDS = 60

    def __init__(self, breeze: BreezeConnect, cache: CandleCache | None = None):
        self.breeze = breeze
        self.cache = cache if cache is not None else CandleCache()
        self._last_request = 0.0

    def get_intraday_candles(
        self,
        stock_code: str,
        exchange_code: str,
        start_date: str,
        end_date: str,
        interval: str = "1second",
    ) -> list[dict]:
        """Return intraday candles for the given date range.

        Breeze caps get_historical_data_v2 responses at about 1000 records, so
        each day's session (9:15-15:30) is paged into chunks under that cap.
        Each completed past day is cached on disk, so an interrupted download
        resumes where it stopped.
        """
        from_dt = datetime.strptime(start_date, "%d-%b-%Y %H:%M:%S")
        to_dt   = datetime.strptime(end_date,   "%d-%b-%Y %H:%M:%S")

        candles: list[dict] = []
        day = from_dt.date()
        while day <= to_dt.date():
            if day.weekday() < 5 or from_dt.date() == to_dt.date():
                candles.extend(
                    c for c in self._get_day(stock_code, exchange_code, day, interval)
                    if from_dt <= datetime.fromisoformat(c["datetime"]) <= to_dt
                )
            day += timedelta(days=1)

        if not candles:
            raise ValueError(f"No intraday data returned for {stock_code} "
                             f"between {start_date} and {end_date}")
        return candles

    def _get_day(
        self, stock_code: str, exchange_code: str, day: date, interval: str
    ) -> list[dict]:
        """One full session, from the cache when possible."""

        def _fetch() -> list[dict]:
            merged: dict[str, dict] = {}
            windows = NiftyOptionService._chunk_windows(
                datetime.combine(day, time.min), datetime.combine(day, time.max), interval
            )
            for chunk_start, chunk_end in windows:
                for candle in self._request(
                    interval=interval,
                    from_date=chunk_start,
                    to_date=chunk_end,
                    stock_code=stock_code,
                    exchange_code=exchange_code,
                    product_type="cash",
                ):
                    merged[candle["datetime"]] = candle
            return [merged[k] for k in sorted(merged)]

        # Today's session may still be in progress, so never cache it.
        if day >= date.today():
            return _fetch()
        return self.cache.get_or_fetch(
            _fetch,
            stock_code=stock_code,
            exchange_code=exchange_code,
            product_type="cash",
            interval=interval,
            day=day,
        )

    def _request(self, **params) -> list[dict]:
        """One throttled API call. Raises on errors so partial days are never cached."""
        for attempt in range(1, self._MAX_ATTEMPTS + 1):
            wait = self._last_request + self._MIN_REQUEST_GAP_SECONDS - monotonic()
            if wait > 0:
                sleep(wait)
            self._last_request = monotonic()

            try:
                resp = self.breeze.get_historical_data_v2(**params)
                error, status = resp.get("Error"), resp.get("Status")
            except Exception as exc:  # network failure or a non-JSON reply
                resp, error, status = {}, str(exc), None

            if status == 200 and not error:
                return resp.get("Success") or []
            if "no data" in str(error).lower():
                return []
            limited = status == 429 or "limit" in str(error).lower()
            if attempt < self._MAX_ATTEMPTS:
                sleep(self._RATE_LIMIT_WAIT_SECONDS if limited else self._RETRY_WAIT_SECONDS)

        message = (f"Breeze request failed for {params['stock_code']} "
                   f"from {params['from_date']}: {error} (status {status})")
        if limited:
            raise BreezeRateLimitError(message)
        raise RuntimeError(message)

    @staticmethod
    def group_by_date(candles: list[dict]) -> dict:
        """Group candle list into {date: [candles]} ordered by time."""
        days: dict = defaultdict(list)
        for candle in candles:
            dt = datetime.fromisoformat(candle["datetime"])
            days[dt.date()].append(candle)
        # Ensure each day's candles are in chronological order
        for d in days:
            days[d].sort(key=lambda c: c["datetime"])
        return days

    @staticmethod
    def get_orb_candles(day_candles: list[dict], orb_minutes: int) -> list[dict]:
        """Return candles within the ORB window: 9:15 AM to 9:15 + orb_minutes."""
        if not day_candles:
            return []
        first_dt = datetime.fromisoformat(day_candles[0]["datetime"])
        # Anchor to fixed market open (9:15 AM), not the first available candle.
        # Use a closed-open window [market_open, cutoff) so pre-open call-auction
        # candles (before 9:15) are excluded; they inflate the ORB range and make
        # post-9:30 breakouts impossible.
        market_open = first_dt.replace(hour=9, minute=15, second=0, microsecond=0)
        cutoff = market_open + timedelta(minutes=orb_minutes)
        return [
            c for c in day_candles
            if market_open <= datetime.fromisoformat(c["datetime"]) < cutoff
        ]

    @staticmethod
    def get_post_orb_candles(day_candles: list[dict], orb_minutes: int) -> list[dict]:
        """Return candles after the ORB window: 9:15 + orb_minutes onwards."""
        if not day_candles:
            return []
        first_dt = datetime.fromisoformat(day_candles[0]["datetime"])
        # Anchor to fixed market open (9:15 AM), not the first available candle
        market_open = first_dt.replace(hour=9, minute=15, second=0, microsecond=0)
        cutoff = market_open + timedelta(minutes=orb_minutes)
        return [c for c in day_candles if datetime.fromisoformat(c["datetime"]) >= cutoff]
