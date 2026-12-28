"""ECB 欧元参考汇率：读取与缺失处理。

数据源：ECB Data Portal, Euro foreign exchange reference rates（eurofxref-hist.csv）。
字段：Date（交易日）+ 41 个货币列（1 EUR 兑该货币的日频参考价）。
原始 7010 个交易日 × 41 种货币（1999-01-04 ~ 2026-05-21）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAJOR_CURRENCIES = ["USD", "JPY", "GBP", "CHF", "AUD", "CAD", "CNY"]
TRADING_DAYS = 252


def load(path: str | Path) -> pd.DataFrame:
    """读取原始 CSV，按日期升序索引。"""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y/%m/%d", errors="coerce")
    return df.set_index("Date").sort_index()


@dataclass
class SelectionReport:
    missing_rate: pd.Series        # 各货币缺失率（0~1）
    kept: list[str]                # 缺失率 ≤ 阈值，保留
    dropped: list[str]             # 缺失率 > 阈值，剔除
    n_rows: int


def select_currencies(df: pd.DataFrame, threshold: float = 0.5) -> tuple[pd.DataFrame, SelectionReport]:
    """按缺失率阈值筛选货币：>50% 的多为已退出流通的历史货币（CYP/EEK/GRD/SIT/SKK/TLF 等）。

    保留货币的零散缺失（主要是未发布或节假日）用前向填充，序列开头剩余缺失用后向填充。
    """
    missing_rate = df.isna().mean()
    kept = sorted(missing_rate[missing_rate <= threshold].index.tolist())
    dropped = sorted(missing_rate[missing_rate > threshold].index.tolist())
    filled = df[kept].ffill().bfill()
    report = SelectionReport(missing_rate=missing_rate.sort_values(), kept=kept, dropped=dropped, n_rows=len(df))
    return filled, report


def daily_returns(rates: pd.DataFrame) -> pd.DataFrame:
    """日简单收益率（%），去掉首行 NaN。"""
    return rates.pct_change().dropna()
