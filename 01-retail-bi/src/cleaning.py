"""服装零售销售数据：读取、清洗与口径统一。

数据源：天池「优衣库销售数据」（原始 2047 行 × 15 字段，2023-01-02 ~ 2023-11-11）。
清洗步骤与原分析保持一致，新增：星期字段由订单日期派生，避免与日期不一致。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATE_COL = "订单日期"
NUM_COLS = ["客户数量", "销售金额", "订单数量", "购买的产品数量", "成本", "单价", "利润"]
NON_NEG_COLS = ["客户数量", "销售金额", "订单数量", "购买的产品数量", "单价"]
CLIP_COLS = ["单价", "销售金额", "购买的产品数量", "成本"]
CAT_COLS = ["门店所在城市", "渠道", "性别群体", "年龄群体", "产品类别"]
WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# 字段口径：README 与指标字典引用的唯一来源
FIELD_DICT = {
    "商店ID": "门店编号（数值型编码）",
    "门店所在城市": "门店所属城市（杭州/深圳/西安/重庆）",
    "渠道": "销售渠道（线下/线上）",
    "性别群体": "下单客户性别分组",
    "年龄群体": "下单客户年龄段分组",
    "产品类别": "商品大类（T恤/毛衣/牛仔裤/当季新品/配件/袜子）",
    "客户数量": "该订单覆盖的客户数（人次）",
    "销售金额": "订单销售金额（元）",
    "订单数量": "订单笔数",
    "购买的产品数量": "售出件数",
    "成本": "订单对应成本（元），按 1.5 倍 IQR 缩尾",
    "单价": "商品单价（元），按 1.5 倍 IQR 缩尾",
    "利润": "利润 = 销售金额 − 成本（元）",
    "订单日期": "订单发生日期",
    "星期": "由订单日期派生",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """读取原始 Excel。"""
    return pd.read_excel(path, engine="openpyxl")


def _clip_iqr(s: pd.Series, k: float = 1.5) -> pd.Series:
    """按 1.5 倍四分位距缩尾，抑制极端值对汇总口径的影响。"""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return s.clip(q1 - k * iqr, q3 + k * iqr)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """执行清洗与特征派生，返回分析用宽表。

    步骤：
    1. 删除全空行、完全重复行（原始 2047 → 2047-7-16 之前先做行级去重）；
    2. 数值字段强制转型；数量/金额类负值视为录入错误，置为缺失；
    3. 单价、销售金额、购买数量、成本按 1.5 倍 IQR 缩尾；
    4. 剔除订单日期缺失的记录，得到 2030 条有效订单；
    5. 派生季度、月份、是否周末、星期，并统一剔除文本首尾空格、金额保留 2 位。
    """
    df = df.dropna(how="all").drop_duplicates().copy()

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in NON_NEG_COLS:
        df.loc[df[col] < 0, col] = np.nan
    for col in CLIP_COLS:
        df[col] = _clip_iqr(df[col])

    df = df.dropna(subset=[DATE_COL]).copy()

    df["季度"] = df[DATE_COL].dt.quarter.map(lambda q: f"Q{q}")
    df["月份"] = df[DATE_COL].dt.to_period("M").astype(str)
    df["是否周末"] = df[DATE_COL].dt.weekday >= 5
    df["星期"] = df[DATE_COL].dt.weekday.map(dict(enumerate(WEEKDAY_ORDER)))
    df["星期"] = pd.Categorical(df["星期"], categories=WEEKDAY_ORDER, ordered=True)

    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip()
    for col in ["销售金额", "成本", "利润"]:
        df[col] = df[col].round(2)

    return df.reset_index(drop=True)
