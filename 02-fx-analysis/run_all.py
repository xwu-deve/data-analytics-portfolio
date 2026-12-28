"""全球外汇汇率分析流水线入口。

用法（在 02-fx-analysis 目录下）：
    python run_all.py --data "path/to/eurofxref-hist.csv"

产出：
    figures/*.png   9 张图表（描述性分析 + 可预测性检验）
    outputs/*.csv   缺失率、波动率画像、模型对比等汇总表
    outputs/metrics.json  关键指标（供 README 引用）
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from src import analysis, data, plots

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    raise TypeError(f"not serializable: {type(o)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="全球外汇汇率波动可视化与多模型预测")
    parser.add_argument("--data", required=True, help="ECB eurofxref-hist.csv 路径")
    args = parser.parse_args()

    raw = data.load(args.data)
    rates, report = data.select_currencies(raw)
    major = [c for c in data.MAJOR_CURRENCIES if c in rates.columns]

    std = analysis.standardize(rates)
    rets = data.daily_returns(rates)
    rvol = analysis.rolling_volatility(rets, window=30)
    vol_summary = analysis.volatility_summary(rvol)
    pairs = analysis.top_corr_pairs(rates, k=10)

    cny = rets["CNY"]
    model_res = analysis.compare_models(cny)
    stats_cny = analysis.stationarity_tests(cny)
    garch = analysis.garch_fit(cny)

    # ---------------- 图表
    plots.plot_missing_rate(report, FIG_DIR)
    plots.plot_standardized_trends(std, major, FIG_DIR)
    plots.plot_rolling_vol(rvol, major, FIG_DIR)
    plots.plot_correlation(rates, major, FIG_DIR)
    plots.plot_vol_boxplot(rvol, major, FIG_DIR)
    plots.plot_cny_ridgeline(cny, FIG_DIR)
    plots.plot_returns_diagnostics(cny, FIG_DIR)
    plots.plot_model_comparison(model_res, FIG_DIR)
    plots.plot_garch(cny, garch, FIG_DIR)

    # ---------------- 汇总表
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "缺失率": report.missing_rate,
        "是否保留": [c in report.kept for c in report.missing_rate.index],
    }).to_csv(OUT_DIR / "currency_missing_rate.csv", encoding="utf-8-sig")
    vol_summary.to_csv(OUT_DIR / "volatility_by_currency.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(OUT_DIR / "top_correlated_pairs.csv", index=False, encoding="utf-8-sig")
    model_res["table"].to_csv(OUT_DIR / "model_comparison.csv", encoding="utf-8-sig")

    metrics = {
        "raw_shape": [int(raw.shape[0]), int(raw.shape[1])],
        "date_range": [str(raw.index.min().date()), str(raw.index.max().date())],
        "currencies_raw": int(raw.shape[1]),
        "currencies_kept": len(report.kept),
        "currencies_dropped": report.dropped,
        "major": major,
        "cny": {
            "n_returns": int(len(cny)),
            "annual_vol_pct": round(float(cny.std() * np.sqrt(data.TRADING_DAYS) * 100), 2),
            "skew": round(float(cny.skew()), 3),
            "excess_kurtosis": round(float(cny.kurtosis()), 2),
        },
        "stationarity": {k: round(v, 4) if abs(v) < 1e4 else round(v, 1) for k, v in stats_cny.items()},
        "model_comparison": {
            k: {kk: round(float(vv), 6) for kk, vv in row.items()} for k, row in model_res["table"].iterrows()
        },
        "direction_baseline": round(float(model_res["direction_baseline"]), 4),
        "split": model_res["split"],
        "garch": {
            "alpha": round(float(garch["summary"]["alpha"]), 4),
            "beta": round(float(garch["summary"]["beta"]), 4),
            "alpha_plus_beta": round(float(garch["summary"]["alpha+beta"]), 4),
            "unconditional_vol_ann_pct": round(float(garch["summary"]["年化无条件波动率(%)"]), 2),
            "latest_cond_vol_ann_pct": round(float(garch["summary"]["最新年化条件波动率(%)"]), 2),
            "sample": [garch["summary"]["样本起点"], garch["summary"]["样本终点"]],
            "n": int(garch["summary"]["样本数"]),
        },
        "volatility_top5": vol_summary.head(5).round(2).to_dict(orient="records"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")

    # ---------------- 摘要
    print(f"原始 {raw.shape[0]} 交易日 × {raw.shape[1]} 货币，{raw.index.min().date()} ~ {raw.index.max().date()}")
    print(f"保留 {len(report.kept)} 种，剔除 {len(report.dropped)} 种：{report.dropped}")
    print(f"CNY 年化波动 {metrics['cny']['annual_vol_pct']}%，偏度 {metrics['cny']['skew']}，超额峰度 {metrics['cny']['excess_kurtosis']}")
    print("模型对比（下一日收益率）：")
    print(model_res["table"].round(5).to_string())
    print(f"方向准确率基线（多数类）：{model_res['direction_baseline']:.2%}")
    print("GARCH(1,1)：α+β = {:.4f}，年化无条件波动 {:.1f}%，样本 {}".format(
        garch["summary"]["alpha+beta"], garch["summary"]["年化无条件波动率(%)"], garch["summary"]["样本数"]))
    print("ADF p=%.4g，JB p=%.4g，LB(10) on squared p=%.4g" % (stats_cny["adf_p"], stats_cny["jb_p"], stats_cny["lb_sq_p"]))
    print("图表已输出到", FIG_DIR)


if __name__ == "__main__":
    main()
