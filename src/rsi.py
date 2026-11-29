# -*- coding: utf-8 -*-
"""
Wilder RSI implementation aligned with TA-Lib and ZhuLinsen/daily_stock_analysis/src/utils/rsi.py.
Pure NumPy/Pandas (no C extension required).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEUTRAL_RSI = 50.0


def wilder_rsi(close: pd.Series, period: int, *, fill_warmup: bool = True) -> pd.Series:
    """
    Compute Wilder's Smoothed RSI (TA-Lib compatible).

    - Seeds avg_gain / avg_loss with the simple mean of the first `period` price changes.
    - Recursively updates: avg_t = (avg_{t-1} * (period - 1) + val_t) / period.
    - Flat series or warmup bars return 50.0 when `fill_warmup=True`.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    series = pd.Series(close, dtype="float64")
    arr = series.to_numpy(dtype="float64", copy=False)
    n = len(arr)
    out = np.full(n, np.nan, dtype="float64")

    if n > period:
        deltas = np.diff(arr)
        gains = np.where(deltas > 0.0, deltas, 0.0)
        losses = np.where(deltas < 0.0, -deltas, 0.0)

        avg_gain = float(np.mean(gains[:period]))
        avg_loss = float(np.mean(losses[:period]))

        if avg_loss == 0.0:
            out[period] = 50.0 if avg_gain == 0.0 else 100.0
        else:
            rs = avg_gain / avg_loss
            out[period] = 100.0 - (100.0 / (1.0 + rs))

        for i in range(period + 1, n):
            avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
            if avg_loss == 0.0:
                out[i] = 50.0 if avg_gain == 0.0 else 100.0
            else:
                rs = avg_gain / avg_loss
                out[i] = 100.0 - (100.0 / (1.0 + rs))

    result = pd.Series(out, index=series.index, dtype="float64")
    no_move_yet = series.diff().abs().fillna(0.0).cumsum().eq(0.0)
    result = result.mask(no_move_yet & result.notna(), NEUTRAL_RSI)
    return result.fillna(NEUTRAL_RSI) if fill_warmup else result
