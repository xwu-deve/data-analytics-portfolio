"""服装零售销售数据：OLAP 汇总、驱动因素、RFM 分群、预测与性别分类。

所有函数只接收 cleaning.clean() 产出的宽表，返回 DataFrame / dict，
不依赖绘图与文件 IO，便于单独测试与复用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cleaning import DATE_COL

RFM_SEGMENTS = ["门店所在城市", "商店ID", "性别群体", "年龄群体"]
CLUSTER_NAMES = ["高价值核心群", "中频活跃群", "新客/低频群", "流失风险群"]


# ---------------------------------------------------------------- OLAP 汇总
def time_trends(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按季度 / 月份 / 周末 / 星期汇总销量、销售额、利润。"""
    agg = {"购买的产品数量": "sum", "销售金额": "sum", "利润": "sum", "订单数量": "sum"}

    def with_share(g: pd.DataFrame, key: str) -> pd.DataFrame:
        g = g.reset_index()
        for col in ["购买的产品数量", "销售金额", "利润"]:
            g[f"{col}占比"] = g[col] / g[col].sum()
        return g.sort_values(key)

    quarter = df.groupby("季度").agg(agg)
    quarter = with_share(quarter, "季度")
    order = ["Q1", "Q2", "Q3", "Q4"]
    quarter["季度"] = pd.Categorical(quarter["季度"], categories=order, ordered=True)
    quarter = quarter.sort_values("季度")

    month = with_share(df.groupby("月份").agg(agg), "月份")
    weekend = with_share(df.groupby("是否周末").agg(agg), "是否周末")
    weekday = with_share(df.groupby("星期", observed=True).agg(agg), "星期")
    return {"quarter": quarter, "month": month, "weekend": weekend, "weekday": weekday}


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    """各品类销量 / 销售额 / 利润及其占比，按销售额降序。"""
    cat = (
        df.groupby("产品类别")
        .agg(
            销量=("购买的产品数量", "sum"),
            销售额=("销售金额", "sum"),
            利润=("利润", "sum"),
            平均单价=("单价", "mean"),
        )
        .reset_index()
    )
    for col, share in [("销量", "销量占比"), ("销售额", "销售额占比"), ("利润", "利润占比")]:
        cat[share] = cat[col] / cat[col].sum()
    cat["利润率"] = cat["利润"] / cat["销售额"]
    return cat.sort_values("销售额", ascending=False).reset_index(drop=True)


def store_performance(df: pd.DataFrame) -> pd.DataFrame:
    """门店级绩效：销售额、利润、利润率、客户数、订单数。"""
    store = (
        df.groupby(["商店ID", "门店所在城市"])
        .agg(销售额=("销售金额", "sum"), 利润=("利润", "sum"), 客户数=("客户数量", "sum"), 订单数=("订单数量", "sum"))
        .reset_index()
    )
    store["利润率"] = np.where(store["销售额"] > 0, store["利润"] / store["销售额"], np.nan)
    return store.sort_values("销售额", ascending=False).reset_index(drop=True)


def city_performance(df: pd.DataFrame) -> pd.DataFrame:
    """城市级汇（对应 Tableau 城市销售地图的数据底座）。"""
    city = df.groupby("门店所在城市").agg(销售额=("销售金额", "sum"), 利润=("利润", "sum"), 门店数=("商店ID", "nunique")).reset_index()
    city["利润率"] = city["利润"] / city["销售额"]
    return city.sort_values("销售额", ascending=False).reset_index(drop=True)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """核心数值字段的 Pearson 相关矩阵（含单价—数量、客户数—利润等关键对）。"""
    cols = ["客户数量", "销售金额", "利润", "单价", "购买的产品数量", "订单数量"]
    return df[cols].corr(method="pearson")


# ---------------------------------------------------------------- RFM 分层
@dataclass
class RFMResult:
    segments: pd.DataFrame          # 明细：每个客群分组的 R/F/M 与所属群
    summary: pd.DataFrame           # 各群画像与规模、利润占比
    cluster_names: dict[int, str]   # cluster -> 业务命名
    shares: dict[str, dict[str, float]]


def _name_clusters(summary: pd.DataFrame) -> dict[int, str]:
    """按 RFM 画像给 4 个簇业务命名（规则可解释，不依赖人工指定）。

    规则：M 最高且 F 最高 → 高价值核心群；其余簇中 R 最高 → 流失风险群；
    其次 R 最低 → 新客/低频群；剩下 → 中频活跃群。
    """
    s = summary.copy()
    order_m = s.sort_values(["M", "F"], ascending=False)
    names: dict[int, str] = {}
    top = order_m.index[0]
    names[top] = "高价值核心群"
    rest = s.drop(index=top)
    churn = rest["R"].idxmax()
    names[churn] = "流失风险群"
    rest2 = rest.drop(index=churn)
    new = rest2["R"].idxmin()
    names[new] = "新客/低频群"
    for cid in rest2.drop(index=new).index:
        names[cid] = "中频活跃群"
    return names


def rfm_segments(df: pd.DataFrame, k: int = 4, random_state: int = 42) -> RFMResult:
    """以「城市 × 门店 × 性别 × 年龄」为客群单元做 RFM + K-Means 分群。

    R：最近一次消费距数据末日的天数；F：累计订单数；M：累计销售额。
    三特征标准化后 K-Means 聚为 k 簇，再按画像命名并统计规模/利润占比。
    """
    max_date = df[DATE_COL].max()
    seg = (
        df.groupby(RFM_SEGMENTS)
        .agg(最近消费=(DATE_COL, "max"), F=("订单数量", "sum"), M=("销售金额", "sum"), 利润=("利润", "sum"))
        .reset_index()
    )
    seg["R"] = (max_date - seg["最近消费"]).dt.days
    X = StandardScaler().fit_transform(seg[["R", "F", "M"]])
    seg["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)

    summary = seg.groupby("cluster").agg(
        分组数=("R", "size"), R=("R", "mean"), F=("F", "mean"), M=("M", "mean"), 利润=("利润", "sum"), 销售额=("M", "sum")
    )
    summary["分组占比"] = summary["分组数"] / summary["分组数"].sum()
    summary["销售额占比"] = summary["销售额"] / summary["销售额"].sum()
    summary["利润占比"] = summary["利润"] / summary["利润"].sum()

    names = _name_clusters(summary)
    summary.insert(0, "客户类型", [names[i] for i in summary.index])
    seg["客户类型"] = seg["cluster"].map(names)

    shares = {
        names[i]: {
            "分组占比": float(summary.loc[i, "分组占比"]),
            "销售额占比": float(summary.loc[i, "销售额占比"]),
            "利润占比": float(summary.loc[i, "利润占比"]),
        }
        for i in summary.index
    }
    return RFMResult(seg, summary.sort_values("利润占比", ascending=False), names, shares)


# ---------------------------------------------------------------- 销售预测
def forecast_next_month(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """门店下月销售额预测：近 window 个有销售月份的简单移动平均。

    口径与数据质量约束：
    - 仅使用最近 window 个「有销售」的月份求均值，预测月份为最近销售月的下一个月；
    - 若这 window 个月在日历上不连续（中间有整月无销售，如门店 831 3 月后断档至 8 月），
      说明经营不连续或数据缺失，不做外推，预测值留空并标记「月度不连续」；
    - 多数门店只有 1–2 个有销售月份，预测更接近「最近一次销售水平的延续」，仅作备货/预算量级参考。
    """
    m = df[[DATE_COL, "商店ID", "销售金额"]].copy()
    m["月份"] = m[DATE_COL].dt.to_period("M").dt.to_timestamp()
    monthly = m.groupby(["商店ID", "月份"], as_index=False)["销售金额"].sum()

    rows = []
    for sid, g in monthly.groupby("商店ID"):
        g = g.sort_values("月份")
        tail = g.tail(window)
        months = list(tail["月份"])
        # 连续性检查：相邻有销售月份间隔必须恰好 1 个月
        gaps = [(b.year - a.year) * 12 + (b.month - a.month) for a, b in zip(months[:-1], months[1:])]
        continuous = all(d == 1 for d in gaps)
        rows.append({
            "商店ID": sid,
            "有销售月份数": int(g["月份"].nunique()),
            "最近月份": months[-1].strftime("%Y-%m"),
            "预测月份": (months[-1] + pd.offsets.MonthBegin(1)).strftime("%Y-%m"),
            "预测销售额": round(float(tail["销售金额"].mean()), 2) if continuous else np.nan,
            "备注": "月度连续，可外推" if continuous else "月度不连续（有整月无销售），不外推",
        })
    return pd.DataFrame(rows).sort_values("预测销售额", ascending=False, na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------- 性别分类
def gender_model(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> dict:
    """用「品类/城市/年龄/渠道」独热特征分别训练线性 SVM 与决策树，对比性别预测能力。

    这是对「性别群体能否由行为/属性字段区分」的检验：若仅略高于多数类基线，说明该字段与
    其他维度几乎独立，运营上不宜用性别做定向投放的替代指标。
    """
    feat_cols = ["产品类别", "门店所在城市", "年龄群体", "渠道"]
    X = pd.get_dummies(df[feat_cols], drop_first=False)
    y = df["性别群体"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler(with_mean=False)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    svm = SVC(kernel="linear", random_state=random_state).fit(X_train_s, y_train)
    tree = DecisionTreeClassifier(random_state=random_state, max_depth=6).fit(X_train, y_train)

    svm_pred, tree_pred = svm.predict(X_test_s), tree.predict(X_test)
    majority = float(y.value_counts(normalize=True).max())

    importance = (
        pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
    )
    return {
        "svm_acc": float(accuracy_score(y_test, svm_pred)),
        "svm_f1": float(f1_score(y_test, svm_pred, average="macro")),
        "tree_acc": float(accuracy_score(y_test, tree_pred)),
        "tree_f1": float(f1_score(y_test, tree_pred, average="macro")),
        "majority_baseline": majority,
        "feature_importance": importance,
    }
