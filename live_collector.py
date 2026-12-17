"""LiveCollector — background thread that streams Databento live bars into a buffer."""
import logging
import threading
from typing import Optional
import pandas as pd

log = logging.getLogger("flexdata")


class LiveCollector:
    """Accumulates live OHLCV bars from Databento in a thread-safe buffer.

    Lifecycle: start() → runs background thread → stop() or auto-stop at EOD.
    Buffer is keyed by symbol, each value is a list of bar dicts.
    """

    def __init__(self, api_key: str, dataset: str, schema: str = "ohlcv-1m",
                 market_close_et: Optional[pd.Timestamp] = None):
        self._api_key = api_key
        self._dataset = dataset
        self._schema = schema
        self._lock = threading.Lock()
        self._buffers: dict[str, list[dict]] = {}
        self._symbols: set[str] = set()
        self._complete = False
        self._error: Optional[str] = None
        self._buffer_date = pd.Timestamp.now("US/Eastern").date()
        self._thread: Optional[threading.Thread] = None
        self._live_client = None
        self._stopped = threading.Event()
        self._market_close_et = market_close_et or pd.Timestamp(
            f"{self._buffer_date} 16:00:00", tz="US/Eastern"
        )

    def add_bar(self, symbol: str, time: pd.Timestamp,
                open_: float, high: float, low: float, close: float, volume: int):
        """Thread-safe append of a single bar to the buffer."""
        with self._lock:
            if symbol not in self._buffers:
                self._buffers[symbol] = []
            self._buffers[symbol].append({
                "time": time, "symbol": symbol,
                "open": open_, "high": high, "low": low,
                "close": close, "volume": volume,
            })
            self._symbols.add(symbol)

    def get_buffer(self, symbol: str) -> pd.DataFrame:
        """Return a snapshot copy of bars for one symbol."""
        with self._lock:
            rows = self._buffers.get(symbol, [])
            if not rows:
                return pd.DataFrame()
            df = pd.DataFrame(rows)
            return df.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)

    def get_all_buffers(self) -> pd.DataFrame:
        """Return a snapshot copy of all bars across all symbols."""
        with self._lock:
            all_rows = []
            for rows in self._buffers.values():
                all_rows.extend(rows)
            if not all_rows:
                return pd.DataFrame()
            df = pd.DataFrame(all_rows)
            return df.drop_duplicates(subset=["time", "symbol"], keep="last").sort_values("time").reset_index(drop=True)

    def is_stale(self) -> bool:
        today = pd.Timestamp.now("US/Eastern").date()
        return self._buffer_date != today

    def is_complete(self) -> bool:
        return self._complete

    def failure_reason(self) -> Optional[str]:
        """Return the error latched for this collector lifecycle, if any."""
        with self._lock:
            return getattr(self, "_error", None)

    def _latch_error(self, detail: str):
        with self._lock:
            if getattr(self, "_error", None) is None:
                self._error = detail

    @property
    def symbols(self) -> set[str]:
        return set(self._symbols)

    def start(self, symbols: list[str]):
        """Start the background collector thread."""
        if self._thread is not None and self._thread.is_alive():
            log.debug("LiveCollector already running")
            return
        self._symbols.update(s.upper() for s in symbols)
        self._stopped.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="flexdata-live-collector")
        self._thread.start()

    def _run(self):
        """Background thread: subscribe to live data and ingest bars."""
        try:
            from photondata.connectors.databento import _import_databento
            db = _import_databento()
            self._live_client = db.Live(key=self._api_key)
            start_time = pd.Timestamp(f"{self._buffer_date} 09:30:00", tz="US/Eastern")
            self._live_client.subscribe(
                dataset=self._dataset,
                schema=self._schema,
                symbols=sorted(self._symbols),
                start=start_time,
            )
            symbol_map: dict[int, str] = {}
            for record in self._live_client:
                if self._stopped.is_set():
                    break
                if isinstance(record, db.SymbolMappingMsg):
                    symbol_map[record.hd.instrument_id] = record.stype_in_symbol
                elif isinstance(record, db.OHLCVMsg):
                    sym = symbol_map.get(record.instrument_id, None)
                    if sym is None:
                        continue
                    ts = record.pretty_ts_event
                    if hasattr(ts, "tz_convert"):
                        ts = ts.tz_convert(None)
                    self.add_bar(
                        sym, ts,
                        record.pretty_open, record.pretty_high,
                        record.pretty_low, record.pretty_close,
                        record.volume,
                    )
                    now_et = pd.Timestamp.now("US/Eastern")
                    if now_et >= self._market_close_et:
                        log.info("LiveCollector: market close reached, stopping")
                        self._complete = True
                        break
                elif isinstance(record, db.ErrorMsg):
                    log.warning("LiveCollector error from Databento: %s", record.err)
                    self._latch_error(f"Databento ErrorMsg: {record.err}")
        except Exception as exc:
            log.error("LiveCollector thread error: %s", exc)
            self._latch_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._stop_client()

    def stop(self):
        """Stop the collector gracefully."""
        self._stopped.set()
        self._stop_client()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _stop_client(self):
        if self._live_client is not None:
            try:
                self._live_client.stop()
            except Exception:
                pass
            self._live_client = None

    def clear(self):
        """Clear all buffers and reset for a new day."""
        with self._lock:
            self._buffers.clear()
            self._symbols.clear()
            self._complete = False
            self._error = None
            self._buffer_date = pd.Timestamp.now("US/Eastern").date()
