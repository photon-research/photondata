"""DuckDB-based analytical queries over local parquet data.

High-level invariants / gotchas:
- Ranked selection is local-store only. These helpers never fetch missing bars
    or infer data from network sources.
- Ranking filters such as `min_price` apply to ranking-input rows before the
    rolling metric is computed, so they change usable history as well as same-day
    eligibility.
- Ranked ties are broken deterministically by symbol order after descending
    rolling value. Cacheable ranked materialization must preserve that ordering.
"""
import glob
import duckdb
import numpy as np
import pandas as pd
from photondata.utils import exclude_sync_conflict_artifacts

_OHLCV_COLS = ["time", "symbol", "open", "high", "low", "close", "volume"]
_RANKED_COLS = _OHLCV_COLS + [
    "rolling_value",
    "total_stocks",
    "metric_window_count",
    "rank",
]
_DIAGNOSTIC_COLS = [
    "rank_input_symbols",
    "metadata_allowed_symbols",
    "eligible_rows",
    "eligible_symbols",
    "otc_filter_requested",
    "otc_filter_applied",
]
_DIAGNOSTIC_COUNT_COLS = [
    "time",
    "rank_input_symbols",
    "metadata_allowed_symbols",
    "eligible_rows",
    "eligible_symbols",
    "ranked_symbols",
    "otc_filter_requested",
    "otc_filter_applied",
]


def _ephemeral_conn():
    return duckdb.connect(":memory:")


def _sql_quote(value: str) -> str:
    return value.replace("'", "''")


def _parquet_sql_arg(glob_path: str) -> str | None:
    """Return a DuckDB parquet argument excluding recognized conflict copies."""
    matches = sorted(glob.glob(glob_path))
    files = exclude_sync_conflict_artifacts(
        matches, context=f"parquet query {glob_path}",
    )
    if not files:
        return None
    if len(files) == len(matches):
        return f"'{_sql_quote(glob_path)}'"
    quoted = ", ".join(f"'{_sql_quote(path)}'" for path in files)
    return f"[{quoted}]"


def _normalize_allowed_symbols(allowed_symbols) -> list[str] | None:
    if allowed_symbols is None:
        return None
    out = sorted({str(s).upper().strip() for s in allowed_symbols if str(s).strip()})
    return out


def _register_allowed_symbols(con, allowed_symbols) -> bool:
    allowed = _normalize_allowed_symbols(allowed_symbols)
    if allowed is None:
        return False
    con.register("allowed_symbols", pd.DataFrame({"symbol": allowed}))
    return True


def _parquet_columns(con, parquet_arg: str) -> set[str]:
    try:
        df = con.execute(f"SELECT * FROM read_parquet({parquet_arg}) LIMIT 0").df()
    except Exception:
        return set()
    return set(df.columns)


def _date_where(start, end, skip_dates=()) -> str:
    """WHERE clause of a ranking read; ``skip_dates`` are the days left out of the ranking input."""
    where = []
    if start:
        where.append(f"time >= '{start}'")
    if end:
        where.append(f"time <= '{end}'")
    if len(skip_dates):
        where.append(f"CAST(time AS DATE) NOT IN ({', '.join(f'{str(day)[:10]!r}' for day in skip_dates)})")
    return f"WHERE {' AND '.join(where)}" if where else ""


def parquet_columns(glob_path: str) -> set[str]:
    """Return parquet columns for a local glob path, or an empty set if unavailable."""
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return set()
    con = _ephemeral_conn()
    try:
        return _parquet_columns(con, parquet_arg)
    finally:
        con.close()


def _empty_ranked(include_diagnostics_columns: bool = False) -> pd.DataFrame:
    cols = list(_RANKED_COLS)
    if include_diagnostics_columns:
        cols.extend(_DIAGNOSTIC_COLS)
    return pd.DataFrame(columns=cols)


def _empty_ranked_diagnostic_counts() -> pd.DataFrame:
    return pd.DataFrame(columns=_DIAGNOSTIC_COUNT_COLS)


def sql(glob_path: str, query: str) -> pd.DataFrame:
    """Run arbitrary SQL on parquet files. Use 'data' as the table name.
    Example: sql(path, "SELECT symbol, count(*) FROM data GROUP BY symbol")
    """
    con = _ephemeral_conn()
    try:
        parquet_arg = _parquet_sql_arg(glob_path)
        if parquet_arg is None:
            raise FileNotFoundError(f"No parquet files found for path: {glob_path}")
        con.execute(f"CREATE VIEW data AS SELECT * FROM read_parquet({parquet_arg})")
        rendered = query.replace("$bars", parquet_arg)
        return con.execute(rendered).df()
    finally:
        con.close()


def universe_top_n(glob_path: str, n: int, window: int = 63,
                   method: str = "median", min_price: float = 1.0,
                   start: str = None, end: str = None,
                   ewm_alpha: float = 0.2, by: str = "nominal",
                   allowed_symbols: list[str] = None,
                   min_history_sessions: int = None,
                   min_valid_bars_pct: float = None,
                   exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Get top N symbols by rolling metric for each date."""
    df = _ranked(glob_path, window, method, min_price, start, end, ewm_alpha, by=by,
                 allowed_symbols=allowed_symbols,
                 min_history_sessions=min_history_sessions,
                 min_valid_bars_pct=min_valid_bars_pct,
                 exclude_otc=exclude_otc, skip_dates=skip_dates)
    if df.empty:
        return pd.DataFrame(columns=_OHLCV_COLS)
    return df[df["rank"] <= n].drop(columns=[
        "rank", "total_stocks", "rolling_value", "metric_window_count",
        *_DIAGNOSTIC_COLS,
    ], errors="ignore")


def universe_quantile(glob_path: str, q_min: float, q_max: float,
                      window: int = 63, method: str = "median",
                      min_price: float = 1.0,
                      start: str = None, end: str = None,
                      ewm_alpha: float = 0.2, by: str = "nominal",
                      allowed_symbols: list[str] = None,
                      min_history_sessions: int = None,
                      min_valid_bars_pct: float = None,
                      exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    if not (0 <= q_min <= q_max <= 1):
        raise ValueError("Quantiles must satisfy 0 <= q_min <= q_max <= 1")
    df = _ranked(glob_path, window, method, min_price, start, end, ewm_alpha, by=by,
                 allowed_symbols=allowed_symbols,
                 min_history_sessions=min_history_sessions,
                 min_valid_bars_pct=min_valid_bars_pct,
                 exclude_otc=exclude_otc, skip_dates=skip_dates)
    if df.empty:
        return pd.DataFrame(columns=_OHLCV_COLS)
    rank_lo = (df["total_stocks"] * q_min).round().astype(int) + 1
    rank_hi = (df["total_stocks"] * q_max).round().astype(int)
    df = df[(df["rank"] >= rank_lo) & (df["rank"] <= rank_hi)]
    return df.drop(columns=[
        "rank", "total_stocks", "rolling_value", "metric_window_count",
        *_DIAGNOSTIC_COLS,
    ], errors="ignore")


def universe_rank_range(glob_path: str, rank_min: int, rank_max: int,
                        window: int = 63, method: str = "median",
                        min_price: float = 1.0,
                        start: str = None, end: str = None,
                        ewm_alpha: float = 0.2, by: str = "nominal",
                        allowed_symbols: list[str] = None,
                        min_history_sessions: int = None,
                        min_valid_bars_pct: float = None,
                        exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    df = _ranked(glob_path, window, method, min_price, start, end, ewm_alpha, by=by,
                 allowed_symbols=allowed_symbols,
                 min_history_sessions=min_history_sessions,
                 min_valid_bars_pct=min_valid_bars_pct,
                 exclude_otc=exclude_otc, skip_dates=skip_dates)
    if df.empty:
        return pd.DataFrame(columns=_OHLCV_COLS)
    df = df[(df["rank"] >= rank_min) & (df["rank"] <= rank_max)]
    return df.drop(columns=[
        "rank", "total_stocks", "rolling_value", "metric_window_count",
        *_DIAGNOSTIC_COLS,
    ], errors="ignore")


def _ranked(glob_path: str, window: int, method: str,
            min_price: float, start: str, end: str,
            ewm_alpha: float = 0.2, *, by: str = "nominal",
            min_periods: int = 1,
            allowed_symbols: list[str] = None,
            min_history_sessions: int = None,
            min_valid_bars_pct: float = None,
            exclude_otc: bool = False, skip_dates=(),
            include_diagnostics_columns: bool = False) -> pd.DataFrame:
    """Core ranking query: compute rolling metric → rank per date via DuckDB."""
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return _empty_ranked(include_diagnostics_columns)
    if method not in ("median", "mean", "ewm"):
        raise ValueError("method must be 'median', 'mean', or 'ewm'")
    by = str(by or "nominal").lower().strip()
    if by not in ("nominal", "volume"):
        raise ValueError("by must be 'nominal' or 'volume'")
    if window < 1:
        raise ValueError("window must be >= 1")
    if min_periods < 1:
        raise ValueError("min_periods must be >= 1")
    if min_periods > window:
        raise ValueError("min_periods cannot exceed window")
    if min_history_sessions is not None and int(min_history_sessions) < 1:
        raise ValueError("min_history_sessions must be >= 1")
    if min_valid_bars_pct is not None:
        pct = float(min_valid_bars_pct)
        if pct <= 0 or pct > 1:
            raise ValueError("min_valid_bars_pct must be in (0, 1]")
    allowed = _normalize_allowed_symbols(allowed_symbols)
    if allowed is not None and not allowed:
        return _empty_ranked(include_diagnostics_columns)
    frame_count_expr = (
        f"COUNT(metric) OVER (PARTITION BY symbol ORDER BY time "
        f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
    )
    if method == "median":
        raw_rolling_expr = (
            f"MEDIAN(metric) OVER (PARTITION BY symbol ORDER BY time "
            f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
        )
    elif method == "mean":
        raw_rolling_expr = (
            f"AVG(metric) OVER (PARTITION BY symbol ORDER BY time "
            f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
        )
    else:
        weights = np.exp(-ewm_alpha * np.arange(window))
        weights = weights / weights.sum()
        numerator_terms = [
            f"{float(w):.16f} * COALESCE(LAG(metric, {i}) OVER (PARTITION BY symbol ORDER BY time), 0)"
            for i, w in enumerate(weights)
        ]
        denominator_terms = [
            f"{float(w):.16f} * CASE WHEN LAG(metric, {i}) OVER (PARTITION BY symbol ORDER BY time) IS NOT NULL THEN 1 ELSE 0 END"
            for i, w in enumerate(weights)
        ]
        raw_rolling_expr = (
            f"({' + '.join(numerator_terms)}) / NULLIF(({' + '.join(denominator_terms)}), 0)"
        )
    con = _ephemeral_conn()
    try:
        allowed_requested = _register_allowed_symbols(con, allowed)
        if allowed_requested and not allowed:
            return _empty_ranked(include_diagnostics_columns)
        input_columns = _parquet_columns(con, parquet_arg)
        has_otc = "otc" in input_columns
        eligibility_mode = (
            min_history_sessions is not None
            or min_valid_bars_pct is not None
            or bool(exclude_otc and has_otc)
        )
        allowed_join_input_raw = "JOIN allowed_symbols a ON upper(input_raw.symbol) = a.symbol" if allowed_requested else ""
        allowed_join_raw = "JOIN allowed_symbols a ON upper(raw.symbol) = a.symbol" if allowed_requested else ""
        metadata_allowed_sql = "SELECT COUNT(*) FROM allowed_symbols" if allowed_requested else "SELECT NULL::BIGINT"
        date_where_sql = _date_where(start, end, skip_dates)
        metric_expr = "close * volume" if by == "nominal" else "volume"

        if not eligibility_mode:
            query = f"""
            WITH
            input_raw AS (
                SELECT d.time, d.symbol, d.open, d.high, d.low, d.close, d.volume
                FROM read_parquet({parquet_arg}) d
                {date_where_sql}
            ),
            raw_counts AS (
                SELECT time, COUNT(DISTINCT upper(symbol)) AS rank_input_symbols
                FROM input_raw
                GROUP BY time
            ),
            filtered_raw AS (
                SELECT input_raw.*
                FROM input_raw
                {allowed_join_input_raw}
            ),
            raw AS (
                SELECT *
                FROM filtered_raw
                WHERE close >= {float(min_price)}
            ),
            eligibility_counts AS (
                SELECT
                    time,
                    COUNT(*) AS eligible_rows,
                    COUNT(DISTINCT upper(symbol)) AS eligible_symbols
                FROM raw
                GROUP BY time
            ),
            base AS (
                SELECT *, {metric_expr} AS metric
                FROM raw
            ),
            rolling_values AS (
                SELECT *,
                       {frame_count_expr} AS metric_window_count,
                       CASE
                           WHEN {frame_count_expr} >= {int(min_periods)} THEN {raw_rolling_expr}
                           ELSE NULL
                       END AS rolling_value
                FROM base
            ),
            stocks_per_date AS (
                SELECT time, COUNT(*) AS total_stocks
                FROM rolling_values
                WHERE rolling_value IS NOT NULL
                GROUP BY time
            ),
            ranked AS (
                SELECT r.time, r.symbol, r.open, r.high, r.low, r.close, r.volume,
                       r.rolling_value, s.total_stocks, r.metric_window_count,
                       ROW_NUMBER() OVER (
                           PARTITION BY r.time ORDER BY r.rolling_value DESC, r.symbol ASC
                       ) AS rank,
                       COALESCE(rc.rank_input_symbols, 0) AS rank_input_symbols,
                       ({metadata_allowed_sql}) AS metadata_allowed_symbols,
                       COALESCE(ec.eligible_rows, 0) AS eligible_rows,
                       COALESCE(ec.eligible_symbols, 0) AS eligible_symbols,
                       {str(bool(exclude_otc)).upper()} AS otc_filter_requested,
                       FALSE AS otc_filter_applied
                FROM rolling_values r
                JOIN stocks_per_date s ON r.time = s.time
                LEFT JOIN raw_counts rc ON r.time = rc.time
                LEFT JOIN eligibility_counts ec ON r.time = ec.time
                WHERE r.rolling_value IS NOT NULL
            )
            SELECT * FROM ranked ORDER BY time, rank
            """
            df = con.execute(query).df()
            if include_diagnostics_columns:
                return df
            return df.drop(columns=_DIAGNOSTIC_COLS, errors="ignore")

        required_valid = int(min_periods)
        if min_valid_bars_pct is not None:
            required_valid = max(required_valid, int(np.ceil(window * float(min_valid_bars_pct))))
        required_history = int(min_history_sessions or 1)
        otc_select = "CAST(otc AS BOOLEAN) AS otc" if has_otc else "FALSE AS otc"
        otc_valid_clause = "AND (NOT COALESCE(otc, FALSE))" if exclude_otc and has_otc else ""
        query = f"""
        WITH
        raw AS (
            SELECT time, symbol, open, high, low, close, volume, {otc_select}
            FROM read_parquet({parquet_arg})
            {date_where_sql}
        ),
        raw_counts AS (
            SELECT time, COUNT(DISTINCT upper(symbol)) AS rank_input_symbols
            FROM raw
            GROUP BY time
        ),
        filtered_raw AS (
            SELECT raw.*
            FROM raw
            {allowed_join_raw}
        ),
        validity AS (
            SELECT *,
                   CASE
                       WHEN close IS NOT NULL
                            AND volume IS NOT NULL
                            AND close >= {float(min_price)}
                            {otc_valid_clause}
                       THEN 1 ELSE 0
                   END AS is_valid_bar,
                   CASE
                       WHEN close IS NOT NULL
                            AND volume IS NOT NULL
                            AND close >= {float(min_price)}
                            {otc_valid_clause}
                       THEN {metric_expr} ELSE NULL
                   END AS metric
            FROM filtered_raw
        ),
        eligibility_counts AS (
            SELECT
                time,
                SUM(is_valid_bar) AS eligible_rows,
                COUNT(DISTINCT CASE WHEN is_valid_bar = 1 THEN upper(symbol) END) AS eligible_symbols
            FROM validity
            GROUP BY time
        ),
        rolling_values AS (
            SELECT *,
                   {frame_count_expr} AS metric_window_count,
                   COUNT(*) OVER (
                       PARTITION BY symbol ORDER BY time
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS history_count,
                   CASE
                       WHEN is_valid_bar = 1
                            AND {frame_count_expr} >= {required_valid}
                            AND COUNT(*) OVER (
                                PARTITION BY symbol ORDER BY time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                            ) >= {required_history}
                       THEN {raw_rolling_expr}
                       ELSE NULL
                   END AS rolling_value
            FROM validity
        ),
        stocks_per_date AS (
            SELECT time, COUNT(*) AS total_stocks
            FROM rolling_values
            WHERE rolling_value IS NOT NULL
            GROUP BY time
        ),
        ranked AS (
            SELECT r.time, r.symbol, r.open, r.high, r.low, r.close, r.volume,
                   r.rolling_value, s.total_stocks, r.metric_window_count,
                   ROW_NUMBER() OVER (
                       PARTITION BY r.time ORDER BY r.rolling_value DESC, r.symbol ASC
                   ) AS rank,
                   COALESCE(rc.rank_input_symbols, 0) AS rank_input_symbols,
                   ({metadata_allowed_sql}) AS metadata_allowed_symbols,
                   COALESCE(ec.eligible_rows, 0) AS eligible_rows,
                   COALESCE(ec.eligible_symbols, 0) AS eligible_symbols,
                   {str(bool(exclude_otc)).upper()} AS otc_filter_requested,
                   {str(bool(exclude_otc and has_otc)).upper()} AS otc_filter_applied
            FROM rolling_values r
            JOIN stocks_per_date s ON r.time = s.time
            LEFT JOIN raw_counts rc ON r.time = rc.time
            LEFT JOIN eligibility_counts ec ON r.time = ec.time
            WHERE r.rolling_value IS NOT NULL
        )
        SELECT * FROM ranked ORDER BY time, rank
        """
        df = con.execute(query).df()
        if include_diagnostics_columns:
            return df
        return df.drop(columns=_DIAGNOSTIC_COLS, errors="ignore")
    finally:
        con.close()


def _ranked_diagnostic_counts(glob_path: str, *, window: int, method: str,
                              min_price: float, start: str = None, end: str = None,
                              ewm_alpha: float = 0.2, by: str = "nominal",
                              min_periods: int = 1, allowed_symbols: list[str] = None,
                              min_history_sessions: int = None,
                              min_valid_bars_pct: float = None,
                              exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Return date-level diagnostics, including dates with zero ranked rows."""
    # Keep this helper's eligibility semantics aligned with _ranked(); it is
    # intentionally separate so diagnostics can preserve zero-ranked dates.
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return _empty_ranked_diagnostic_counts()
    if method not in ("median", "mean", "ewm"):
        raise ValueError("method must be 'median', 'mean', or 'ewm'")
    by = str(by or "nominal").lower().strip()
    if by not in ("nominal", "volume"):
        raise ValueError("by must be 'nominal' or 'volume'")
    if window < 1:
        raise ValueError("window must be >= 1")
    if min_periods < 1:
        raise ValueError("min_periods must be >= 1")
    if min_periods > window:
        raise ValueError("min_periods cannot exceed window")
    if min_history_sessions is not None and int(min_history_sessions) < 1:
        raise ValueError("min_history_sessions must be >= 1")
    if min_valid_bars_pct is not None:
        pct = float(min_valid_bars_pct)
        if pct <= 0 or pct > 1:
            raise ValueError("min_valid_bars_pct must be in (0, 1]")
    allowed = _normalize_allowed_symbols(allowed_symbols)
    frame_count_expr = (
        f"COUNT(metric) OVER (PARTITION BY symbol ORDER BY time "
        f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
    )
    if method == "median":
        raw_rolling_expr = (
            f"MEDIAN(metric) OVER (PARTITION BY symbol ORDER BY time "
            f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
        )
    elif method == "mean":
        raw_rolling_expr = (
            f"AVG(metric) OVER (PARTITION BY symbol ORDER BY time "
            f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)"
        )
    else:
        weights = np.exp(-ewm_alpha * np.arange(window))
        weights = weights / weights.sum()
        numerator_terms = [
            f"{float(w):.16f} * COALESCE(LAG(metric, {i}) OVER (PARTITION BY symbol ORDER BY time), 0)"
            for i, w in enumerate(weights)
        ]
        denominator_terms = [
            f"{float(w):.16f} * CASE WHEN LAG(metric, {i}) OVER (PARTITION BY symbol ORDER BY time) IS NOT NULL THEN 1 ELSE 0 END"
            for i, w in enumerate(weights)
        ]
        raw_rolling_expr = (
            f"({' + '.join(numerator_terms)}) / NULLIF(({' + '.join(denominator_terms)}), 0)"
        )
    con = _ephemeral_conn()
    try:
        allowed_requested = _register_allowed_symbols(con, allowed)
        input_columns = _parquet_columns(con, parquet_arg)
        has_otc = "otc" in input_columns
        eligibility_mode = (
            min_history_sessions is not None
            or min_valid_bars_pct is not None
            or bool(exclude_otc and has_otc)
        )
        allowed_join_input_raw = "JOIN allowed_symbols a ON upper(input_raw.symbol) = a.symbol" if allowed_requested else ""
        allowed_join_raw = "JOIN allowed_symbols a ON upper(raw.symbol) = a.symbol" if allowed_requested else ""
        metadata_allowed_sql = "SELECT COUNT(*) FROM allowed_symbols" if allowed_requested else "SELECT NULL::BIGINT"
        date_where_sql = _date_where(start, end, skip_dates)
        metric_expr = "close * volume" if by == "nominal" else "volume"

        if not eligibility_mode:
            query = f"""
            WITH
            input_raw AS (
                SELECT d.time, d.symbol, d.open, d.high, d.low, d.close, d.volume
                FROM read_parquet({parquet_arg}) d
                {date_where_sql}
            ),
            input_dates AS (
                SELECT DISTINCT time
                FROM input_raw
            ),
            raw_counts AS (
                SELECT time, COUNT(DISTINCT upper(symbol)) AS rank_input_symbols
                FROM input_raw
                GROUP BY time
            ),
            filtered_raw AS (
                SELECT input_raw.*
                FROM input_raw
                {allowed_join_input_raw}
            ),
            raw AS (
                SELECT *
                FROM filtered_raw
                WHERE close >= {float(min_price)}
            ),
            eligibility_counts AS (
                SELECT
                    time,
                    COUNT(*) AS eligible_rows,
                    COUNT(DISTINCT upper(symbol)) AS eligible_symbols
                FROM raw
                GROUP BY time
            ),
            base AS (
                SELECT *, {metric_expr} AS metric
                FROM raw
            ),
            rolling_values AS (
                SELECT *,
                       {frame_count_expr} AS metric_window_count,
                       CASE
                           WHEN {frame_count_expr} >= {int(min_periods)} THEN {raw_rolling_expr}
                           ELSE NULL
                       END AS rolling_value
                FROM base
            ),
            stocks_per_date AS (
                SELECT time, COUNT(*) AS ranked_symbols
                FROM rolling_values
                WHERE rolling_value IS NOT NULL
                GROUP BY time
            )
            SELECT
                d.time,
                COALESCE(rc.rank_input_symbols, 0) AS rank_input_symbols,
                ({metadata_allowed_sql}) AS metadata_allowed_symbols,
                COALESCE(ec.eligible_rows, 0) AS eligible_rows,
                COALESCE(ec.eligible_symbols, 0) AS eligible_symbols,
                COALESCE(spd.ranked_symbols, 0) AS ranked_symbols,
                {str(bool(exclude_otc)).upper()} AS otc_filter_requested,
                FALSE AS otc_filter_applied
            FROM input_dates d
            LEFT JOIN raw_counts rc ON d.time = rc.time
            LEFT JOIN eligibility_counts ec ON d.time = ec.time
            LEFT JOIN stocks_per_date spd ON d.time = spd.time
            ORDER BY d.time
            """
            return con.execute(query).df()

        required_valid = int(min_periods)
        if min_valid_bars_pct is not None:
            required_valid = max(required_valid, int(np.ceil(window * float(min_valid_bars_pct))))
        required_history = int(min_history_sessions or 1)
        otc_select = "CAST(otc AS BOOLEAN) AS otc" if has_otc else "FALSE AS otc"
        otc_valid_clause = "AND (NOT COALESCE(otc, FALSE))" if exclude_otc and has_otc else ""
        query = f"""
        WITH
        raw AS (
            SELECT time, symbol, open, high, low, close, volume, {otc_select}
            FROM read_parquet({parquet_arg})
            {date_where_sql}
        ),
        input_dates AS (
            SELECT DISTINCT time
            FROM raw
        ),
        raw_counts AS (
            SELECT time, COUNT(DISTINCT upper(symbol)) AS rank_input_symbols
            FROM raw
            GROUP BY time
        ),
        filtered_raw AS (
            SELECT raw.*
            FROM raw
            {allowed_join_raw}
        ),
        validity AS (
            SELECT *,
                   CASE
                       WHEN close IS NOT NULL
                            AND volume IS NOT NULL
                            AND close >= {float(min_price)}
                            {otc_valid_clause}
                       THEN 1 ELSE 0
                   END AS is_valid_bar,
                   CASE
                       WHEN close IS NOT NULL
                            AND volume IS NOT NULL
                            AND close >= {float(min_price)}
                            {otc_valid_clause}
                       THEN {metric_expr} ELSE NULL
                   END AS metric
            FROM filtered_raw
        ),
        eligibility_counts AS (
            SELECT
                time,
                SUM(is_valid_bar) AS eligible_rows,
                COUNT(DISTINCT CASE WHEN is_valid_bar = 1 THEN upper(symbol) END) AS eligible_symbols
            FROM validity
            GROUP BY time
        ),
        rolling_values AS (
            SELECT *,
                   {frame_count_expr} AS metric_window_count,
                   COUNT(*) OVER (
                       PARTITION BY symbol ORDER BY time
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS history_count,
                   CASE
                       WHEN is_valid_bar = 1
                            AND {frame_count_expr} >= {required_valid}
                            AND COUNT(*) OVER (
                                PARTITION BY symbol ORDER BY time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                            ) >= {required_history}
                       THEN {raw_rolling_expr}
                       ELSE NULL
                   END AS rolling_value
            FROM validity
        ),
        stocks_per_date AS (
            SELECT time, COUNT(*) AS ranked_symbols
            FROM rolling_values
            WHERE rolling_value IS NOT NULL
            GROUP BY time
        )
        SELECT
            d.time,
            COALESCE(rc.rank_input_symbols, 0) AS rank_input_symbols,
            ({metadata_allowed_sql}) AS metadata_allowed_symbols,
            COALESCE(ec.eligible_rows, 0) AS eligible_rows,
            COALESCE(ec.eligible_symbols, 0) AS eligible_symbols,
            COALESCE(spd.ranked_symbols, 0) AS ranked_symbols,
            {str(bool(exclude_otc)).upper()} AS otc_filter_requested,
            {str(bool(exclude_otc and has_otc)).upper()} AS otc_filter_applied
        FROM input_dates d
        LEFT JOIN raw_counts rc ON d.time = rc.time
        LEFT JOIN eligibility_counts ec ON d.time = ec.time
        LEFT JOIN stocks_per_date spd ON d.time = spd.time
        ORDER BY d.time
        """
        return con.execute(query).df()
    finally:
        con.close()


def ranked_pairs(glob_path: str, *, top: int, window: int = 63,
                 method: str = "median", by: str = "nominal",
                 min_price: float = 1.0, start: str = None, end: str = None,
                 ewm_alpha: float = 0.2, min_periods: int = 1,
                 allowed_symbols: list[str] = None,
                 min_history_sessions: int = None,
                 min_valid_bars_pct: float = None,
                 exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Return only (time, symbol) membership for a dynamic ranked universe."""
    if top < 1:
        raise ValueError("top must be >= 1")
    df = _ranked(
        glob_path,
        window,
        method,
        min_price,
        start,
        end,
        ewm_alpha,
        by=by,
        min_periods=min_periods,
        allowed_symbols=allowed_symbols,
        min_history_sessions=min_history_sessions,
        min_valid_bars_pct=min_valid_bars_pct,
        exclude_otc=exclude_otc,
        skip_dates=skip_dates,
    )
    if df.empty:
        return pd.DataFrame(columns=["time", "symbol"])
    out = df.loc[df["rank"] <= int(top), ["time", "symbol"]].copy()
    out["time"] = pd.to_datetime(out["time"])
    out["symbol"] = out["symbol"].astype(str)
    return out.sort_values(["time", "symbol"]).reset_index(drop=True)


def ranked_membership(glob_path: str, *, top: int, window: int = 63,
                      method: str = "median", by: str = "nominal",
                      min_price: float = 1.0, start: str = None, end: str = None,
                      ewm_alpha: float = 0.2, min_periods: int = 1,
                      allowed_symbols: list[str] = None,
                      min_history_sessions: int = None,
                      min_valid_bars_pct: float = None,
                      exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Return selected ranked members with opt-in explain columns."""
    if top < 1:
        raise ValueError("top must be >= 1")
    df = _ranked(
        glob_path,
        window,
        method,
        min_price,
        start,
        end,
        ewm_alpha,
        by=by,
        min_periods=min_periods,
        allowed_symbols=allowed_symbols,
        min_history_sessions=min_history_sessions,
        min_valid_bars_pct=min_valid_bars_pct,
        exclude_otc=exclude_otc,
        skip_dates=skip_dates,
    )
    cols = [
        "time",
        "symbol",
        "universe_rank",
        "universe_metric",
        "universe_total_eligible",
        "universe_metric_window_count",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)
    selected = df.loc[df["rank"] <= int(top), ["time", "symbol", "rank", "rolling_value", "total_stocks", "metric_window_count"]].copy()
    selected = selected.rename(columns={
        "rank": "universe_rank",
        "rolling_value": "universe_metric",
        "total_stocks": "universe_total_eligible",
        "metric_window_count": "universe_metric_window_count",
    })
    selected["time"] = pd.to_datetime(selected["time"])
    selected["symbol"] = selected["symbol"].astype(str)
    return selected.sort_values(["time", "symbol"]).reset_index(drop=True)[cols]


def ranked_diagnostics(glob_path: str, *, top: int, window: int = 63,
                       method: str = "median", by: str = "nominal",
                       min_price: float = 1.0, start: str = None, end: str = None,
                       ewm_alpha: float = 0.2, min_periods: int = 1,
                       allowed_symbols: list[str] = None,
                       min_history_sessions: int = None,
                       min_valid_bars_pct: float = None,
                       exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Return per-decision-date ranked universe diagnostics."""
    cols = [
        "time",
        "decision_time",
        "rank_input_symbols",
        "metadata_allowed_symbols",
        "eligible_rows",
        "eligible_symbols",
        "ranked_symbols",
        "selected_symbols",
        "median_price",
        "median_dollar_volume",
        "otc_filter_requested",
        "otc_filter_applied",
    ]
    if top < 1:
        raise ValueError("top must be >= 1")
    counts = _ranked_diagnostic_counts(
        glob_path,
        window=window,
        method=method,
        min_price=min_price,
        start=start,
        end=end,
        ewm_alpha=ewm_alpha,
        by=by,
        min_periods=min_periods,
        allowed_symbols=allowed_symbols,
        min_history_sessions=min_history_sessions,
        min_valid_bars_pct=min_valid_bars_pct,
        exclude_otc=exclude_otc,
        skip_dates=skip_dates,
    )
    df = _ranked(
        glob_path,
        window,
        method,
        min_price,
        start,
        end,
        ewm_alpha,
        by=by,
        min_periods=min_periods,
        allowed_symbols=allowed_symbols,
        min_history_sessions=min_history_sessions,
        min_valid_bars_pct=min_valid_bars_pct,
        exclude_otc=exclude_otc,
        skip_dates=skip_dates,
        include_diagnostics_columns=True,
    )
    if counts.empty:
        return pd.DataFrame(columns=cols)
    grouped = counts.copy()
    grouped["time"] = pd.to_datetime(grouped["time"])
    if df.empty:
        summary = pd.DataFrame(columns=[
            "time",
            "selected_symbols",
            "median_price",
            "median_dollar_volume",
        ])
    else:
        work = df.copy()
        work["time"] = pd.to_datetime(work["time"])
        work["_selected"] = work["rank"] <= int(top)
        work["_dollar_volume"] = work["close"] * work["volume"]
        summary = work.groupby("time", as_index=False).agg(
            selected_symbols=("_selected", "sum"),
            median_price=("close", "median"),
            median_dollar_volume=("_dollar_volume", "median"),
        )
    grouped = grouped.merge(summary, on="time", how="left")
    grouped["selected_symbols"] = grouped["selected_symbols"].fillna(0).astype(int)
    grouped["decision_time"] = pd.to_datetime(grouped["time"])
    grouped = grouped[cols]
    return grouped.sort_values("time").reset_index(drop=True)


def ranking_input_counts(glob_path: str, *, start: str = None, end: str = None,
                         allowed_symbols: list[str] = None) -> pd.Series:
    """Names with a bar on each stored date (0 on a date that has only names outside ``allowed_symbols``)."""
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return pd.Series(dtype=int, index=pd.DatetimeIndex([]))
    con = _ephemeral_conn()
    try:
        allowed = _register_allowed_symbols(con, allowed_symbols)
        df = con.execute(f"""
        SELECT time, {"COUNT(a.symbol)" if allowed else "COUNT(*)"} AS names
        FROM read_parquet({parquet_arg}) d
        {"LEFT JOIN allowed_symbols a ON upper(d.symbol) = a.symbol" if allowed else ""}
        {_date_where(start, end)}
        GROUP BY time
        ORDER BY time
        """).df()
    finally:
        con.close()
    return df.set_index("time")["names"]


def fetch_symbols_data(glob_path: str, symbols: list[str],
                       start: str = None, end: str = None) -> pd.DataFrame:
    """Fetch raw data for specific symbols from parquet glob (for `include` handling)."""
    if not symbols:
        return pd.DataFrame(columns=["time", "symbol", "open", "high", "low", "close", "volume"])
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return pd.DataFrame(columns=["time", "symbol", "open", "high", "low", "close", "volume"])
    sym_list = ", ".join(f"'{_sql_quote(s)}'" for s in symbols)
    where = [f"symbol IN ({sym_list})"]
    if start:
        where.append(f"time >= '{start}'")
    if end:
        where.append(f"time <= '{end}'")
    where_sql = " AND ".join(where)
    query = f"""
    SELECT time, symbol, open, high, low, close, volume
    FROM read_parquet({parquet_arg})
    WHERE {where_sql}
    ORDER BY time, symbol
    """
    con = _ephemeral_conn()
    try:
        return con.execute(query).df()
    finally:
        con.close()


def top_symbols_by_volume(glob_path: str, top: int = 1000, window: int = 63,
                          as_of: str = None, min_price: float = 0.0,
                          start: str = None, end: str = None,
                          allowed_symbols: list[str] = None,
                          min_history_sessions: int = None,
                          min_valid_bars_pct: float = None,
                          exclude_otc: bool = False, skip_dates=()) -> pd.DataFrame:
    """Top symbols by rolling mean volume on one anchor date.

    History/valid-bar filters use stored-row windows; invalid bars null the
    rolling metric but do not compress the lookback window.
    """
    if top < 1:
        raise ValueError("top must be >= 1")
    if window < 1:
        raise ValueError("window must be >= 1")
    parquet_arg = _parquet_sql_arg(glob_path)
    if parquet_arg is None:
        return pd.DataFrame(columns=["time", "symbol", "rolling_volume"])
    allowed = _normalize_allowed_symbols(allowed_symbols)
    if allowed is not None and not allowed:
        return pd.DataFrame(columns=["time", "symbol", "rolling_volume"])
    if min_history_sessions is not None and int(min_history_sessions) < 1:
        raise ValueError("min_history_sessions must be >= 1")
    if min_valid_bars_pct is not None:
        pct = float(min_valid_bars_pct)
        if pct <= 0 or pct > 1:
            raise ValueError("min_valid_bars_pct must be in (0, 1]")
    con = _ephemeral_conn()
    try:
        allowed_requested = _register_allowed_symbols(con, allowed)
        input_columns = _parquet_columns(con, parquet_arg)
        has_otc = "otc" in input_columns
        allowed_join = "JOIN allowed_symbols a ON upper(d.symbol) = a.symbol" if allowed_requested else ""
        valid_volume_conditions = [
            f"d.close >= {float(min_price)}",
            "d.volume IS NOT NULL",
        ]
        if exclude_otc and has_otc:
            valid_volume_conditions.append("NOT COALESCE(d.otc, FALSE)")
        valid_volume_condition = " AND ".join(valid_volume_conditions)
        history_expr = ""
        history_clauses = []
        if min_valid_bars_pct is not None or min_history_sessions is not None:
            history_expr = (
                f", COUNT(valid_volume) OVER (PARTITION BY symbol ORDER BY time "
                f"ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW) AS volume_window_count"
                ", COUNT(*) OVER (PARTITION BY symbol ORDER BY time "
                "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS history_count"
            )
        if min_valid_bars_pct is not None:
            required_valid = max(1, int(np.ceil(window * float(min_valid_bars_pct))))
            history_clauses.append(f"r.volume_window_count >= {required_valid}")
        if min_history_sessions is not None:
            required_history = int(min_history_sessions)
            history_clauses.append(f"r.history_count >= {required_history}")
        history_clause = ""
        if history_clauses:
            history_clause = "AND " + " AND ".join(history_clauses)
        where_sql = _date_where(start, min(filter(None, (end, as_of)), default=None), skip_dates)
        if as_of:
            anchor_sql = (
                "SELECT MAX(time) AS as_of FROM rolling_values "
                f"WHERE time <= CAST('{as_of}' AS DATE)"
            )
        else:
            anchor_sql = "SELECT MAX(time) AS as_of FROM rolling_values"
        query = f"""
        WITH
        base AS (
            SELECT
                d.time,
                d.symbol,
                d.close,
                d.volume,
                CASE
                    WHEN {valid_volume_condition} THEN d.volume
                    ELSE NULL
                END AS valid_volume,
                CASE
                    WHEN {valid_volume_condition} THEN 1
                    ELSE 0
                END AS is_valid_bar
            FROM read_parquet({parquet_arg}) d
            {allowed_join}
            {where_sql}
        ),
        rolling_values AS (
            SELECT
                time,
                symbol,
                is_valid_bar,
                AVG(valid_volume) OVER (
                    PARTITION BY symbol
                    ORDER BY time
                    ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW
                ) AS rolling_volume
                {history_expr}
            FROM base
        ),
        anchor AS (
            {anchor_sql}
        )
        SELECT r.time, r.symbol, r.rolling_volume
        FROM rolling_values r
        JOIN anchor a ON r.time = a.as_of
        WHERE r.rolling_volume IS NOT NULL
          AND r.is_valid_bar = 1
          {history_clause}
        ORDER BY r.rolling_volume DESC, r.symbol ASC
        LIMIT {int(top)}
        """
        return con.execute(query).df()
    finally:
        con.close()
