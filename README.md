# pathdb

Minimal parquet data loader.

```python
from pathdb import get_symbols, load_funding, load_index_px, load_px

symbols = get_symbols("px", "binance")
px = load_px(["BTCUSDT"], start="2026-01-01", end="2026-01-02")
index_px = load_index_px(["BTCUSDT"], exchange="binance")
funding = load_funding(["BTCUSDT"], exchange="binance")
```

The loaders read the existing local parquet roots:

```text
/share/bybit_data/contract/index_klines/1m
/share/bybit_data/contract/klines/1m
/share/bybit_data/contract/funding_rates
/share/binance_data/futures/um
```

All loader functions return pandas dataframes.
