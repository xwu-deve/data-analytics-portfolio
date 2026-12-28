"""服装零售 BI 分析流水线入口。

用法（在 01-retail-bi 目录下）：
    python run_all.py --data "path/to/uniqlo_sell.xlsx"

产出：
    figures/*.png   7 张分析图表
    outputs/*.csv   品类绩效、门店绩效、RFM 分群、下月预测等汇总表
    outputs/metrics.json  关键指标（供 README 引用）
数据文件不随仓库分发，见 README「数据来源」。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")  # 避免 joblib 在无 wmic 的环境刷警告

from src import analysis, cleaning, plots

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="服装零售销售洞察与策略优化")
    parser.add_argument("--data", required=True, help="优衣库销售数据 xlsx 路径")
    args = parser.parse_args()

    raw = cleaning.load_raw(args.data)
    df = cleaning.clean(raw)

    trends = analysis.time_trends(df)
    cat = analysis.category_performance(df)
    store = analysis.store_performance(df)
    city = analysis.city_performance(df)
    corr = analysis.correlation_matrix(df)
    rfm = analysis.rfm_segments(df)
    forecast = analysis.forecast_next_month(df)
    gender = analysis.gender_model(df)

    # ---------------- 图表
    plots.plot_monthly_sales_profit(df, FIG_DIR)
    plots.plot_category_share(cat, FIG_DIR)
    plots.plot_store_matrix(store, FIG_DIR)
    plots.plot_correlation(corr, FIG_DIR)
    plots.plot_rfm(rfm, FIG_DIR)
    plots.plot_forecast(forecast, FIG_DIR)
    plots.plot_gender_model(gender, FIG_DIR)

    # ---------------- 汇总表（可作为指标字典的落地样例）
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat.to_csv(OUT_DIR / "category_performance.csv", index=False, encoding="utf-8-sig")
    store.to_csv(OUT_DIR / "store_performance.csv", index=False, encoding="utf-8-sig")
    city.to_csv(OUT_DIR / "city_performance.csv", index=False, encoding="utf-8-sig")
    rfm.summary.to_csv(OUT_DIR / "rfm_segments.csv", index=False, encoding="utf-8-sig")
    forecast.to_csv(OUT_DIR / "forecast_next_month.csv", index=False, encoding="utf-8-sig")
    trends["quarter"].to_csv(OUT_DIR / "olap_quarter.csv", index=False, encoding="utf-8-sig")
    trends["weekend"].to_csv(OUT_DIR / "olap_weekend.csv", index=False, encoding="utf-8-sig")

    q3_share = float(trends["quarter"].set_index("季度").loc["Q3", "销售金额占比"])
    weekend = trends["weekend"].set_index("是否周末")["销售金额占比"]
    tshirt = cat.set_index("产品类别").loc["T恤"]
    hit = rfm.shares
    valid_fc = forecast.dropna(subset=["预测销售额"])
    metrics = {
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(df)),
        "stores": int(df["商店ID"].nunique()),
        "cities": sorted(df["门店所在城市"].unique().tolist()),
        "date_range": [str(df["订单日期"].min().date()), str(df["订单日期"].max().date())],
        "q3_sales_share": round(q3_share, 4),
        "weekday_sales_share": round(float(weekend.get(False, float("nan"))), 4),
        "tshirt": {
            "qty_share": round(float(tshirt["销量占比"]), 4),
            "sales_share": round(float(tshirt["销售额占比"]), 4),
            "profit_share": round(float(tshirt["利润占比"]), 4),
        },
        "corr_customer_profit": round(float(corr.loc["客户数量", "利润"]), 3),
        "corr_price_qty": round(float(corr.loc["单价", "购买的产品数量"]), 3),
        "rfm_shares": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in hit.items()},
        "forecast_range": [round(float(valid_fc["预测销售额"].min()), 2), round(float(valid_fc["预测销售额"].max()), 2)],
        "forecast_excluded_stores": [int(x) for x in forecast.loc[forecast["预测销售额"].isna(), "商店ID"]],
        "gender_model": {
            "svm_acc": round(gender["svm_acc"], 4),
            "tree_acc": round(gender["tree_acc"], 4),
            "majority_baseline": round(gender["majority_baseline"], 4),
        },
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 控制台摘要
    pd.set_option("display.unicode.east_asian_width", True)
    print(f"清洗后：{len(df)} 行 × {df.shape[1]} 列，{df['商店ID'].nunique()} 家门店，时间 {df['订单日期'].min().date()} ~ {df['订单日期'].max().date()}")
    print(f"Q3 销售额占比 {q3_share:.1%}，工作日占比 {weekend.get(False, float('nan')):.1%}")
    print(cat.round(3).to_string(index=False))
    print(rfm.summary.round(3).to_string())
    print(f"预测区间：{valid_fc['预测销售额'].min():,.2f} ~ {valid_fc['预测销售额'].max():,.2f} 元（未纳入：{metrics['forecast_excluded_stores']}）")
    print(f"SVM {gender['svm_acc']:.2%}，决策树 {gender['tree_acc']:.2%}，多数类基线 {gender['majority_baseline']:.2%}")
    print("图表已输出到", FIG_DIR)


if __name__ == "__main__":
    main()
