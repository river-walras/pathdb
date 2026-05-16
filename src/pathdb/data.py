from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd

BYBIT_INDEX_ROOT = Path("/share/bybit_data/contract/index_klines/1m")
BINANCE_INDEX_ROOT = Path("/share/binance_data/futures/um")
BYBIT_PX_ROOT = Path("/share/bybit_data/contract/klines/1m")
BINANCE_PX_ROOT = Path("/share/binance_data/futures/um")
BYBIT_FUNDING_ROOT = Path("/share/bybit_data/contract/funding_rates")
BINANCE_FUNDING_ROOT = Path("/share/binance_data/futures/um")

__all__ = ["get_symbols", "load_index_px", "load_px", "load_funding"]


def _parse_utc(value: str | None, *, is_end: bool = False) -> datetime | None:
    if value is None:
        return None

    value = value.strip()
    if not value:
        return None

    date_only = len(value) == 10

    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        dt = datetime.strptime(value, "%Y-%m-%d")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)

    if is_end and date_only:
        dt += timedelta(days=1)

    return dt


def _dedupe_symbols(symbols: list[str]) -> list[str]:
    return list(dict.fromkeys(str(symbol).upper() for symbol in symbols))


def get_symbols(
    data_type: Literal["px", "index_px", "funding"],
    exchange: Literal["binance", "bybit"],
) -> list[str]:
    data_type = data_type.lower().strip()
    exchange = exchange.lower().strip()

    symbols: set[str] = set()

    if data_type == "index_px":
        if exchange == "bybit":
            for path in BYBIT_INDEX_ROOT.glob("*_index_kline_*.parquet"):
                name = path.name
                if "_index_kline_" in name:
                    symbols.add(name.split("_index_kline_", 1)[0].upper())
        elif exchange == "binance":
            for period in ("daily", "monthly"):
                root = BINANCE_INDEX_ROOT / period / "indexPriceKlines"
                if root.exists():
                    for path in root.iterdir():
                        if path.is_dir():
                            symbols.add(path.name.upper())
        else:
            raise ValueError("exchange must be one of: 'binance', 'bybit'")
    elif data_type == "px":
        if exchange == "bybit":
            for path in BYBIT_PX_ROOT.glob("*_kline_*.parquet"):
                name = path.name
                if "_kline_" in name:
                    symbols.add(name.split("_kline_", 1)[0].upper())
        elif exchange == "binance":
            for period in ("daily", "monthly"):
                root = BINANCE_PX_ROOT / period / "klines"
                if root.exists():
                    for path in root.iterdir():
                        if path.is_dir():
                            symbols.add(path.name.upper())
        else:
            raise ValueError("exchange must be one of: 'binance', 'bybit'")
    elif data_type == "funding":
        if exchange == "bybit":
            prefix = "funding_rate_history_"
            suffix = ".parquet"
            for path in BYBIT_FUNDING_ROOT.glob(f"{prefix}*{suffix}"):
                name = path.name
                if name.startswith(prefix) and name.endswith(suffix):
                    symbols.add(name[len(prefix) : -len(suffix)].upper())
        elif exchange == "binance":
            for period in ("daily", "monthly"):
                root = BINANCE_FUNDING_ROOT / period / "funding_rate"
                if root.exists():
                    for path in root.glob("*.parquet"):
                        symbols.add(path.stem.upper())
        else:
            raise ValueError("exchange must be one of: 'binance', 'bybit'")
    else:
        raise ValueError("data_type must be one of: 'px', 'index_px', 'funding'")

    return sorted(symbols)


def _index_files(symbols: list[str], exchange: str) -> list[str]:
    files: list[Path] = []

    if exchange == "bybit":
        for symbol in symbols:
            files.extend(BYBIT_INDEX_ROOT.glob(f"{symbol}_index_kline_*.parquet"))
    elif exchange == "binance":
        for symbol in symbols:
            for path in ("daily", "monthly"):
                files.extend(
                    (
                        BINANCE_INDEX_ROOT
                        / path
                        / "indexPriceKlines"
                        / symbol
                        / "1m"
                    ).glob("*.parquet")
                )
    else:
        raise ValueError("exchange must be one of: 'binance', 'bybit'")

    return [str(path) for path in sorted(files)]


def load_index_px(
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    exchange: str = "binance",
) -> pd.DataFrame:
    exchange = exchange.lower().strip()
    symbols = _dedupe_symbols(symbols)
    columns = ["exchange", "symbol", "timestamp", "open", "high", "low", "close"]

    if not symbols:
        return pd.DataFrame(columns=columns)

    start_dt = _parse_utc(start)
    end_dt = _parse_utc(end, is_end=True)
    files = _index_files(symbols, exchange)

    if not files:
        return pd.DataFrame(columns=columns)

    if exchange == "binance":
        where = ["symbol IN (SELECT unnest(?))"]
        params = [exchange, files, symbols]

        if start_dt is not None:
            where.append("open_time >= ?")
            params.append(int(start_dt.timestamp() * 1000))
        if end_dt is not None:
            where.append("open_time < ?")
            params.append(int(end_dt.timestamp() * 1000))

        sql = """
        SELECT DISTINCT
          ? AS exchange,
          symbol,
          make_timestamptz(open_time * 1000) AS timestamp,
          CAST(open AS DOUBLE) AS open,
          CAST(high AS DOUBLE) AS high,
          CAST(low AS DOUBLE) AS low,
          CAST(close AS DOUBLE) AS close
        FROM read_parquet(?)
        WHERE {where_clause}
        ORDER BY symbol, timestamp
        """.format(where_clause=" AND ".join(where))
    else:
        where = ["symbol IN (SELECT unnest(?))"]
        params = [exchange, files, symbols]

        if start_dt is not None:
            where.append("timestamp >= ?")
            params.append(start_dt)
        if end_dt is not None:
            where.append("timestamp < ?")
            params.append(end_dt)

        sql = """
        SELECT DISTINCT
          ? AS exchange,
          symbol,
          timestamp,
          CAST(open AS DOUBLE) AS open,
          CAST(high AS DOUBLE) AS high,
          CAST(low AS DOUBLE) AS low,
          CAST(close AS DOUBLE) AS close
        FROM read_parquet(?)
        WHERE {where_clause}
        ORDER BY symbol, timestamp
        """.format(where_clause=" AND ".join(where))

    with duckdb.connect(database=":memory:") as conn:
        df = conn.execute(sql, params).df()

    if df.empty:
        return pd.DataFrame(columns=columns)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df[columns]


def _px_files(symbols: list[str], exchange: str) -> list[str]:
    files: list[Path] = []

    if exchange == "bybit":
        for symbol in symbols:
            files.extend(BYBIT_PX_ROOT.glob(f"{symbol}_kline_*.parquet"))
    elif exchange == "binance":
        for symbol in symbols:
            for path in ("daily", "monthly"):
                files.extend(
                    (BINANCE_PX_ROOT / path / "klines" / symbol / "1m").glob(
                        "*.parquet"
                    )
                )
    else:
        raise ValueError("exchange must be one of: 'binance', 'bybit'")

    return [str(path) for path in sorted(files)]


def load_px(
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    exchange: str = "binance",
) -> pd.DataFrame:
    exchange = exchange.lower().strip()
    symbols = _dedupe_symbols(symbols)
    columns = ["exchange", "symbol", "timestamp", "open", "high", "low", "close"]

    if not symbols:
        return pd.DataFrame(columns=columns)

    start_dt = _parse_utc(start)
    end_dt = _parse_utc(end, is_end=True)
    files = _px_files(symbols, exchange)

    if not files:
        return pd.DataFrame(columns=columns)

    if exchange == "binance":
        where = ["symbol IN (SELECT unnest(?))"]
        params = [exchange, files, symbols]

        if start_dt is not None:
            where.append("open_time >= ?")
            params.append(int(start_dt.timestamp() * 1000))
        if end_dt is not None:
            where.append("open_time < ?")
            params.append(int(end_dt.timestamp() * 1000))

        sql = """
        SELECT DISTINCT
          ? AS exchange,
          symbol,
          make_timestamptz(open_time * 1000) AS timestamp,
          CAST(open AS DOUBLE) AS open,
          CAST(high AS DOUBLE) AS high,
          CAST(low AS DOUBLE) AS low,
          CAST(close AS DOUBLE) AS close
        FROM read_parquet(?)
        WHERE {where_clause}
        ORDER BY symbol, timestamp
        """.format(where_clause=" AND ".join(where))
    else:
        where = ["symbol IN (SELECT unnest(?))"]
        params = [exchange, files, symbols]

        if start_dt is not None:
            where.append("timestamp >= ?")
            params.append(start_dt)
        if end_dt is not None:
            where.append("timestamp < ?")
            params.append(end_dt)

        sql = """
        SELECT DISTINCT
          ? AS exchange,
          symbol,
          timestamp,
          CAST(open AS DOUBLE) AS open,
          CAST(high AS DOUBLE) AS high,
          CAST(low AS DOUBLE) AS low,
          CAST(close AS DOUBLE) AS close
        FROM read_parquet(?)
        WHERE {where_clause}
        ORDER BY symbol, timestamp
        """.format(where_clause=" AND ".join(where))

    with duckdb.connect(database=":memory:") as conn:
        df = conn.execute(sql, params).df()

    if df.empty:
        return pd.DataFrame(columns=columns)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df[columns]


def _funding_files(symbols: list[str], exchange: str) -> list[str]:
    files: list[Path] = []

    if exchange == "bybit":
        for symbol in symbols:
            files.extend(
                BYBIT_FUNDING_ROOT.glob(f"funding_rate_history_{symbol}.parquet")
            )
    elif exchange == "binance":
        for symbol in symbols:
            for path in ("daily", "monthly"):
                files.extend(
                    (BINANCE_FUNDING_ROOT / path / "funding_rate").glob(
                        f"{symbol}.parquet"
                    )
                )
    else:
        raise ValueError("exchange must be one of: 'binance', 'bybit'")

    return [str(path) for path in sorted(files)]


def _normalize_timestamp(raw: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(raw):
        raw_num = pd.to_numeric(raw, errors="coerce")
        if raw_num.dropna().empty:
            return pd.to_datetime(raw_num, utc=True, errors="coerce")
        unit = "ms" if raw_num.dropna().abs().max() >= 10**12 else "s"
        return pd.to_datetime(raw_num, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(raw, utc=True, errors="coerce")


def _symbol_from_filename(path: str, exchange: str) -> str:
    name = Path(path).name
    if exchange == "bybit" and name.startswith("funding_rate_history_"):
        return name[len("funding_rate_history_") : -len(".parquet")].upper()
    return Path(path).stem.upper()


def load_funding(
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    exchange: str = "binance",
) -> pd.DataFrame:
    exchange = exchange.lower().strip()
    symbols = _dedupe_symbols(symbols)
    columns = ["exchange", "symbol", "timestamp", "funding_rate"]

    if not symbols:
        return pd.DataFrame(columns=columns)

    start_dt = _parse_utc(start)
    end_dt = _parse_utc(end, is_end=True)
    files = _funding_files(symbols, exchange)

    if not files:
        return pd.DataFrame(columns=columns)

    with duckdb.connect(database=":memory:") as conn:
        df = conn.execute(
            "SELECT * FROM read_parquet(?, union_by_name=true, filename=true)",
            [files],
        ).df()

    if df.empty:
        return pd.DataFrame(columns=columns)

    ts_candidates = [
        "timestamp",
        "funding_time",
        "fundingTime",
        "funding_rate_timestamp",
        "fundingRateTimestamp",
    ]
    funding_candidates = ["funding_rate", "fundingRate", "fundingrate"]
    symbol_candidates = ["symbol", "instId", "instrument_name"]

    ts_col = next((c for c in ts_candidates if c in df.columns), None)
    funding_col = next((c for c in funding_candidates if c in df.columns), None)
    symbol_col = next((c for c in symbol_candidates if c in df.columns), None)

    if ts_col is None or funding_col is None:
        return pd.DataFrame(columns=columns)

    out = pd.DataFrame(
        {
            "exchange": exchange,
            "timestamp": _normalize_timestamp(df[ts_col]),
            "funding_rate": pd.to_numeric(df[funding_col], errors="coerce"),
        }
    )

    if symbol_col is not None:
        out["symbol"] = df[symbol_col].astype(str).str.upper()
    elif "filename" in df.columns:
        out["symbol"] = df["filename"].map(
            lambda p: _symbol_from_filename(str(p), exchange)
        )
    else:
        return pd.DataFrame(columns=columns)

    out = out.dropna(subset=["timestamp", "funding_rate"])
    out = out[out["symbol"].isin(symbols)]

    if start_dt is not None:
        out = out[out["timestamp"] >= start_dt]
    if end_dt is not None:
        out = out[out["timestamp"] < end_dt]

    if out.empty:
        return pd.DataFrame(columns=columns)

    out = out.sort_values(["symbol", "timestamp"]).drop_duplicates(
        subset=["symbol", "timestamp"], keep="last"
    )
    return out[columns].reset_index(drop=True)
