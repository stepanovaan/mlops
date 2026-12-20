"""Read and compare price predictions independently of the web interface."""

import numpy as np
import pandas as pd


def read_prices(source) -> pd.Series:
    try:
        table = pd.read_csv(source, encoding="utf-8-sig")
    except (ValueError, UnicodeError) as error:
        raise ValueError("Проверьте формат CSV и кодировку UTF-8.") from error
    if "predicted_price" not in table:
        raise ValueError("Нужен столбец predicted_price. Разделитель полей — запятая.")
    prices = pd.to_numeric(table["predicted_price"], errors="coerce")
    if prices.empty:
        raise ValueError("В файле нет прогнозов.")
    if pd.api.types.is_bool_dtype(prices):
        raise ValueError("Укажите числовые цены.")
    invalid = ~np.isfinite(prices) | (prices < 0)
    if invalid.any():
        raise ValueError(f"Пустых, отрицательных или некорректных цен — {invalid.sum()}.")
    return prices.astype(float)


def distribution(samples: dict[str, pd.Series], bins: int) -> pd.DataFrame:
    """Use shared intervals and normalize each sample by its own size."""
    edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=bins)
    rows = []
    for label, prices in samples.items():
        counts, _ = np.histogram(prices, bins=edges)
        for start, end, count in zip(edges[:-1], edges[1:], counts, strict=True):
            rows.append((label, start, end, count, count / len(prices)))
    return pd.DataFrame(rows, columns=["sample", "start", "end", "count", "share"])
