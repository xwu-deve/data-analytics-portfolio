"""汇率分析：描述统计、波动率、相关性与可预测性检验。

包含两条线：
1. 可视化分析底座：标准化走势、滚动波动率、相关矩阵、波动率分布；
2. 建模对比：以 EUR/CNY 日收益率为例，对比 ARIMA / XGBoost / LightGBM 与「预测为 0」基线，
   再用 GARCH(1,1) 检验收益率二阶矩（波动率）是否可预测。
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from xgboost import XGBRegressor

from src.data import TRADING_DAYS

warnings.filterwarnings("ignore")


def standardize(rates: pd.DataFrame) -> pd.DataFrame:
    """按列 Z-score 标准化：消除货币量纲差异，比较相对走势。"""
    return (rates - rates.mean()) / rates.std()


def rolling_volatility(returns: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """滚动 window 日波动率年化（%）：std × sqrt(252) × 100。"""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS) * 100


def volatility_summary(rolling_vol: pd.DataFrame) -> pd.DataFrame:
    """各货币年化波动率画像：中位数、90 分位、最大值及其日期。"""
    rows = []
    for col in rolling_vol.columns:
        s = rolling_vol[col].dropna()
        if s.empty:
            continue
        rows.append({
            "货币": col,
            "中位数": s.median(),
            "P90": s.quantile(0.9),
            "最大值": s.max(),
            "峰值日期": s.idxmax().strftime("%Y-%m-%d"),
        })
    return pd.DataFrame(rows).sort_values("中位数", ascending=False).reset_index(drop=True)


def top_corr_pairs(rates: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """相关性最高的 k 个货币对（按 |r| 排序）。"""
    corr = rates.corr()
    cols = corr.columns
    rows = [
        {"货币对": f"{cols[i]}/{cols[j]}", "相关系数": corr.iloc[i, j]}
        for i in range(len(cols)) for j in range(i + 1, len(cols))
    ]
    out = pd.DataFrame(rows)
    out["绝对值"] = out["相关系数"].abs()
    return out.sort_values("绝对值", ascending=False).head(k).drop(columns="绝对值").reset_index(drop=True)


# ------------------------------------------------------------------ 建模
def _features(returns: pd.Series) -> pd.DataFrame:
    """构造「用截至 t-1 的信息预测 t 日收益率」的特征表。

    特征：滞后 1~3 期收益率、截至 t-1 的 5 日滚动均值与标准差；
    目标 target＝t 日收益率。滚动统计先 shift(1) 再 rolling，杜绝把当日收益泄漏进特征。
    """
    df = returns.to_frame("ret")
    df["target"] = df["ret"]
    prev = df["ret"].shift(1)
    for lag in (1, 2, 3):
        df[f"lag_{lag}"] = df["ret"].shift(lag)
    df["roll_mean_5"] = prev.rolling(5).mean()
    df["roll_std_5"] = prev.rolling(5).std()
    return df.dropna()[["target", "lag_1", "lag_2", "lag_3", "roll_mean_5", "roll_std_5"]]


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """MAE、RMSE、方向准确率（符号一致占比）。"""
    y_pred = np.asarray(y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "方向准确率": float((np.sign(y_true.values) == np.sign(y_pred)).mean()),
    }


def compare_models(returns: pd.Series, train_ratio: float = 0.8, random_state: int = 42) -> dict:
    """ARIMA(1,0,1) / XGBoost / LightGBM 对比下一日收益率预测，附「预测为 0」基线。

    说明：日收益率接近白噪声，模型 MAE 若与「预测恒为 0」持平或更差，即说明均值方向不可预测；
    此时更应转向波动率建模（见 garch_fit）。
    """
    data = _features(returns)
    n_train = int(len(data) * train_ratio)
    train, test = data.iloc[:n_train], data.iloc[n_train:]
    feat_cols = [c for c in data.columns if c != "target"]

    results = {}

    # ARIMA
    arima = ARIMA(train["target"].to_numpy(), order=(1, 0, 1)).fit()
    results["ARIMA(1,0,1)"] = _metrics(test["target"], np.asarray(arima.forecast(len(test))))

    # 树模型
    for name, model in [
        ("XGBoost", XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=random_state, verbosity=0)),
        ("LightGBM", LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=random_state, verbose=-1)),
    ]:
        model.fit(train[feat_cols], train["target"])
        results[name] = _metrics(test["target"], model.predict(test[feat_cols]))

    # 零收益基线：永远预测 0
    results["零收益基线"] = _metrics(test["target"], np.zeros(len(test)))
    results["零收益基线"]["方向准确率"] = np.nan  # 恒预测 0 没有方向含义

    table = pd.DataFrame(results).T[["MAE", "RMSE", "方向准确率"]]

    # 方向准确率的多数类基线（涨/跌哪个多就恒预测哪个）
    pos_share = float((test["target"] > 0).mean())
    direction_baseline = max(pos_share, 1 - pos_share)

    # 特征重要性（LightGBM）用于解释性
    lgbm = LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=random_state, verbose=-1).fit(
        train[feat_cols], train["target"]
    )
    importance = pd.Series(lgbm.feature_importances_, index=feat_cols).sort_values(ascending=False)

    return {
        "table": table,
        "direction_baseline": direction_baseline,
        "importance": importance,
        "split": {
            "train": [train.index.min().strftime("%Y-%m-%d"), train.index.max().strftime("%Y-%m-%d")],
            "test": [test.index.min().strftime("%Y-%m-%d"), test.index.max().strftime("%Y-%m-%d")],
            "n_train": int(len(train)),
            "n_test": int(len(test)),
        },
    }


def stationarity_tests(returns: pd.Series) -> dict:
    """ADF 平稳性检验、收益率分布统计（JB 正态性）、以及 ARCH 效应（LB 平方序列检验）。"""
    adf_stat, adf_p, *_ = adfuller(returns, autolag="AIC")
    jb_stat, jb_p = stats.jarque_bera(returns)[:2]
    lb = acorr_ljungbox(returns**2, lags=[10], return_df=True)
    return {
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "jb_stat": float(jb_stat),
        "jb_p": float(jb_p),
        "lb_sq_stat": float(lb["lb_stat"].iloc[0]),
        "lb_sq_p": float(lb["lb_pvalue"].iloc[0]),
    }


def garch_fit(returns: pd.Series, start: str = "2010-01-01") -> dict:
    """GARCH(1,1)（正态扰动）：估计条件波动率与长期持续性。

    收益率缩放为百分数后拟合；返回参数、α+β（持续性）、年化无条件波动率与条件波动率序列（年化%）。
    """
    from arch import arch_model

    r = returns[returns.index >= pd.Timestamp(start)] * 100
    res = arch_model(r, vol="Garch", p=1, q=1, dist="normal").fit(disp="off")
    params = res.params
    conditional_vol_ann = (res.conditional_volatility * np.sqrt(TRADING_DAYS)).rename("条件波动率(年化%)")
    desc = pd.Series({
        "mu": params.get("mu", np.nan),
        "omega": params["omega"],
        "alpha": params["alpha[1]"],
        "beta": params["beta[1]"],
        "alpha+beta": params["alpha[1]"] + params["beta[1]"],
        "年化无条件波动率(%)": float(r.std() * np.sqrt(TRADING_DAYS)),
        "最新年化条件波动率(%)": float(conditional_vol_ann.iloc[-1]),
        "样本起点": r.index.min().strftime("%Y-%m-%d"),
        "样本终点": r.index.max().strftime("%Y-%m-%d"),
        "样本数": int(len(r)),
    })
    return {"result": res, "summary": desc, "conditional_vol": conditional_vol_ann}
