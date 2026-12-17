"""Fake yfinance for offline Yahoo connector tests."""
from __future__ import annotations

import sys
import types

import pandas as pd

class YFRateLimitError(Exception):
    pass


class YFPricesMissingError(Exception):
    """yfinance 0.2.58's error for a range with no bars when raise_errors=True."""

    def __init__(self, ticker, debug_info=""):
        super().__init__(f"${ticker}: possibly delisted; no price data found {debug_info}".rstrip())


class FakeYF:
    """Install with install(monkeypatch). Set fake.answers[symbol] = callable(kwargs) -> DataFrame (or raise).

    A call with period='max' (the full-history actions fetch) goes to fake.actions[symbol] instead, if set.
    Every call is recorded in fake.calls as (symbol, kwargs).

    Opt-in Yahoo behaviours (off by default, so older tests see the plain fake):
    - fake.retention_days = {interval: N} with fake.now = callable() -> tz-aware Timestamp: a bar call whose
      start is older than now() - N days raises Yahoo's "must be within the last N days" error (checked at call time).
    - fake.raise_on_empty = True: a bar call with raise_errors=True whose answer has no rows raises
      YFPricesMissingError ("possibly delisted; no price data found"), as yfinance 0.2.58 does.
    """

    __version__ = "0.2.58"

    def __init__(self):
        self.answers: dict = {}
        self.actions: dict = {}
        self.calls: list = []
        self.retention_days: dict | None = None
        self.now = None
        self.raise_on_empty = False
        self.exceptions = types.SimpleNamespace(
            YFRateLimitError=YFRateLimitError, YFPricesMissingError=YFPricesMissingError)

    def Ticker(self, symbol):  # noqa: N802 (yfinance's name)
        fake = self

        class _Ticker:
            ticker = symbol

            def history(self, *args, **kwargs):
                fake.calls.append((symbol, dict(kwargs)))
                bar_call = kwargs.get("period") != "max"
                interval = kwargs.get("interval")
                if bar_call and fake.retention_days and interval in fake.retention_days:
                    days = fake.retention_days[interval]
                    start = pd.Timestamp(kwargs["start"])
                    if start < fake.now() - pd.Timedelta(days=days):
                        raise YFPricesMissingError(
                            symbol, f"({interval} {kwargs.get('start')} -> {kwargs.get('end')}) "
                                    f"(Yahoo error = \"{interval} data not available for startTime and endTime. "
                                    f"The requested range must be within the last {days} days.\")")
                if kwargs.get("period") == "max" and symbol in fake.actions:
                    answer = fake.actions[symbol]
                else:
                    answer = fake.answers.get(symbol)
                if answer is None:
                    frame = pd.DataFrame()
                else:
                    frame = answer(kwargs) if callable(answer) else answer.copy()
                if bar_call and fake.raise_on_empty and kwargs.get("raise_errors") and frame.empty:
                    raise YFPricesMissingError(
                        symbol, f"({interval} {kwargs.get('start')} -> {kwargs.get('end')})")
                return frame

        return _Ticker()


def install(monkeypatch) -> FakeYF:
    fake = FakeYF()
    module = types.ModuleType("yfinance")
    module.__version__ = fake.__version__
    module.Ticker = fake.Ticker
    module.exceptions = fake.exceptions
    exc_module = types.ModuleType("yfinance.exceptions")
    exc_module.YFRateLimitError = YFRateLimitError
    exc_module.YFPricesMissingError = YFPricesMissingError
    monkeypatch.setitem(sys.modules, "yfinance", module)
    monkeypatch.setitem(sys.modules, "yfinance.exceptions", exc_module)
    return fake
