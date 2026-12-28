"""服装零售 BI 分析：图表绘制（全部导出 PNG，供 README 与报告引用）。

设计原则：
- 每张图只回答一个问题，标题写成结论句而不是字段名；
- 统一语义配色：蓝=销售额/中性，橙=需要关注的对比项，绿=利润；
- 去掉多余边框与网格线，数值标签直接标在图形上。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面渲染，便于服务器 / CI 导出
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

PALETTE = ["#2b6cb0", "#dd6b20", "#2f855a", "#718096", "#b7791f", "#805ad5", "#c53030", "#319795"]
ACCENT, NEUTRAL, GRID, TEXT = "#dd6b20", "#a0aec0", "#e2e8f0", "#1a202c"
CJK_FONTS = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": CJK_FONTS,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cbd5e0",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlepad": 14,
        "axes.labelsize": 10,
        "axes.labelcolor": "#4a5568",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#4a5568",
        "ytick.color": "#4a5568",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _yuan(x: float, _pos=None) -> str:
    return f"{x:,.0f}"


# ------------------------------------------------------------------ 图 1
def plot_monthly_sales_profit(df: pd.DataFrame, out_dir: Path) -> Path:
    """各门店月度销售额（堆叠柱）+ 整体利润率（折线）：定位销售高峰与利润波动。"""
    apply_style()
    m = df.assign(月份=df["订单日期"].dt.to_period("M").dt.to_timestamp())
    sales = m.pivot_table(index="月份", columns="门店所在城市", values="销售金额", aggfunc="sum", fill_value=0)
    profit = m.groupby("月份").agg(销售额=("销售金额", "sum"), 利润=("利润", "sum"))
    profit["利润率"] = profit["利润"] / profit["销售额"]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(sales))
    for i, city in enumerate(sales.columns):
        ax1.bar(sales.index, sales[city], bottom=bottom, width=22, label=f"{city}", color=PALETTE[i % len(PALETTE)], alpha=0.9)
        bottom += sales[city].values

    ax1.set_title("销售集中在 8 月：Q3 贡献 63.3% 销售额，11 月仅 2 家门店有销售")
    ax1.set_ylabel("销售额（元）")
    ax1.yaxis.set_major_formatter(FuncFormatter(_yuan))
    ax1.set_xticks(sales.index)
    ax1.set_xticklabels([d.strftime("%Y-%m") for d in sales.index])
    ax1.legend(title="门店所在城市", ncol=4, loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(profit.index, profit["利润率"] * 100, color=ACCENT, marker="o", linewidth=2, label="整体利润率")
    ax2.set_ylabel("利润率（%）", color=ACCENT)
    ax2.tick_params(axis="y", colors=ACCENT)
    ax2.grid(False)
    ax2.set_ylim(36, 63)
    for x, y in zip(profit.index, profit["利润率"] * 100):
        ax2.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=ACCENT,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax2.legend(loc="upper left")
    return _save(fig, out_dir, "01_monthly_sales_profit.png")


# ------------------------------------------------------------------ 图 2
def plot_category_share(cat: pd.DataFrame, out_dir: Path) -> Path:
    """品类销量/销售额/利润占比对比：T恤「卖得多但赚得少」。"""
    apply_style()
    order = cat.sort_values("销量占比", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    panels = [("销量占比", "销量占比"), ("销售额占比", "销售额占比"), ("利润占比", "利润占比")]
    for ax, (col, title) in zip(axes, panels):
        colors = [ACCENT if c == "T恤" else NEUTRAL for c in order["产品类别"]]
        bars = ax.barh(order["产品类别"], order[col] * 100, color=colors)
        ax.set_title(title, fontsize=11)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(order[col]) * 100 * 1.28)
        for bar, v in zip(bars, order[col] * 100):
            ax.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, color="#4a5568")

    axes[0].set_ylabel("")
    fig.suptitle("T恤贡献 43.8% 销量、44.6% 销售额，但利润占比仅 37.6%：高销量低毛利品类", fontsize=13, fontweight="bold", color=TEXT, y=1.03)
    return _save(fig, out_dir, "02_category_share.png")


# ------------------------------------------------------------------ 图 3
def plot_store_matrix(store: pd.DataFrame, out_dir: Path) -> Path:
    """门店绩效矩阵：销售额 × 利润率（点大小=客户数），用均值线划分四象限。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    cities = list(store["门店所在城市"].unique())
    for i, city in enumerate(cities):
        sub = store[store["门店所在城市"] == city]
        ax.scatter(sub["销售额"], sub["利润率"] * 100, s=sub["客户数"] * 0.55 + 40,
                   color=PALETTE[i % len(PALETTE)], alpha=0.85, edgecolor="white", linewidth=1.2, zorder=3)

    x_mean, y_mean = store["销售额"].mean(), store["利润率"].mean() * 100
    y_top = store["利润率"].max() * 100
    ax.set_ylim(y_mean - 9.5, y_top + 6)
    ax.set_xlim(0, store["销售额"].max() * 1.12)
    ax.axvline(x_mean, color="#718096", linestyle="--", linewidth=1, zorder=1)
    ax.axhline(y_mean, color="#718096", linestyle="--", linewidth=1, zorder=1)
    ax.text(x_mean + 600, y_top + 4, "平均销售额", color="#718096", fontsize=8, va="center")
    ax.text(store["销售额"].max() * 0.008, y_mean + 0.6, "平均利润率", color="#718096", fontsize=8, va="bottom")

    for _, r in store.iterrows():
        ax.annotate(f'{int(r["商店ID"])}·{r["门店所在城市"]}', (r["销售额"], r["利润率"] * 100),
                    textcoords="offset points", xytext=(0, 13), ha="center", fontsize=8)

    # 固定尺寸图例（避免散点大小带入图例）
    import matplotlib.lines as mlines
    handles = [mlines.Line2D([], [], marker="o", linestyle="", color=PALETTE[i % len(PALETTE)], markersize=8, label=c)
               for i, c in enumerate(cities)]
    ax.legend(handles=handles, title="城市", loc="lower right", ncol=2, borderaxespad=0.8)

    ax.set_title("门店绩效矩阵：虚线为均值，802·西安紧贴双低边界，需诊断客流与定价")
    ax.set_xlabel("累计销售额（元）")
    ax.set_ylabel("利润率（%）")
    ax.xaxis.set_major_formatter(FuncFormatter(_yuan))
    return _save(fig, out_dir, "03_store_matrix.png")


# ------------------------------------------------------------------ 图 4
def plot_correlation(corr: pd.DataFrame, out_dir: Path) -> Path:
    """核心指标相关矩阵：客户数量—利润 r=0.74 是利润的首要驱动。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6))
    masked = np.ma.masked_where(np.eye(len(corr), dtype=bool), corr.values)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f7fafc")
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if i == j:
                continue
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.55 else TEXT)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    ax.set_title("客户数量—利润 r=0.74 为首要驱动；单价—购买数量 r=0.02，价格与件数几乎无关")
    return _save(fig, out_dir, "04_correlation.png")


# ------------------------------------------------------------------ 图 5
def plot_rfm(rfm, out_dir: Path) -> Path:
    """RFM 分群：左图为客群单元在 R—M 平面的分布，右图为各群规模与利润贡献对比。"""
    apply_style()
    seg, summary = rfm.segments, rfm.summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.15, 1]})

    color_map = {"高价值核心群": ACCENT, "中频活跃群": PALETTE[0], "新客/低频群": PALETTE[2], "流失风险群": PALETTE[3]}
    for name in ["高价值核心群", "中频活跃群", "新客/低频群", "流失风险群"]:
        g = seg[seg["客户类型"] == name]
        if g.empty:
            continue
        ax1.scatter(g["R"], g["M"], s=g["F"] * 1.1 + 20, alpha=0.75,
                    color=color_map.get(name, PALETTE[0]), edgecolor="white", linewidth=0.6, label=f"{name}（n={len(g)}）")
    ax1.set_title("R（最近消费间隔）与 M（累计销售额）：高价值群极近极重")
    ax1.set_xlabel("R：距数据末日天数")
    ax1.set_ylabel("M：累计销售额（元）")
    ax1.legend(loc="upper right", fontsize=8)

    order = summary.sort_values("分组占比")
    y = np.arange(len(order))
    h = 0.36
    ax2.barh(y + h / 2, order["分组占比"] * 100, height=h, color=NEUTRAL, label="分组数占比")
    ax2.barh(y - h / 2, order["利润占比"] * 100, height=h, color=ACCENT, label="利润占比")
    ax2.set_yticks(y, order["客户类型"])
    ax2.set_xlabel("占比（%）")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right")
    for yi, v in zip(y, order["利润占比"] * 100):
        ax2.text(v + 1, yi - h / 2, f"{v:.0f}%", va="center", fontsize=8.5)
    for yi, v in zip(y, order["分组占比"] * 100):
        ax2.text(v + 1, yi + h / 2, f"{v:.0f}%", va="center", fontsize=8.5, color="#4a5568")
    ax2.set_title("中频活跃群以 18% 的分组贡献 43% 利润")
    fig.suptitle("RFM + K-Means 客户分群：高价值核心群 4 个分组（2%）贡献 14% 利润", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, out_dir, "05_rfm_segments.png")


# ------------------------------------------------------------------ 图 6
def plot_forecast(forecast: pd.DataFrame, out_dir: Path) -> Path:
    """各门店下月销售额预测（近 3 月移动平均），标注预测月份与样本充足度。"""
    apply_style()
    valid = forecast.dropna(subset=["预测销售额"]).sort_values("预测销售额")
    excluded = forecast[forecast["预测销售额"].isna()]

    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    colors = [ACCENT if n <= 1 else PALETTE[0] for n in valid["有销售月份数"]]
    valid = valid.assign(门店=str(valid["商店ID"].astype(int)))
    bars = ax.barh(valid["门店"], valid["预测销售额"], color=colors, height=0.62)
    lo, hi = valid["预测销售额"].min(), valid["预测销售额"].max()
    ax.set_title(f"下月销售额预测（近 3 月移动平均）：区间 {lo:,.0f}–{hi:,.0f} 元，橙色为仅 1 个月样本")
    ax.set_xlabel("预测销售额（元）")
    ax.set_ylabel("商店ID")
    ax.xaxis.set_major_formatter(FuncFormatter(_yuan))
    ax.grid(axis="y", visible=False)
    for bar, v, n in zip(bars, valid["预测销售额"], valid["有销售月份数"]):
        ax.text(v + 400, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} 元（{n} 个月）", va="center", fontsize=8.5, color="#4a5568")
    ax.set_xlim(0, hi * 1.32)
    if len(excluded):
        note = "未纳入预测：" + "、".join(
            f'{int(r["商店ID"])}（{r["有销售月份数"]} 个月中有整月断档）' for _, r in excluded.iterrows()
        )
        ax.text(0.99, 0.03, note, transform=ax.transAxes, ha="right", fontsize=8, color="#c53030")
    return _save(fig, out_dir, "06_forecast_next_month.png")


# ------------------------------------------------------------------ 图 7
def plot_gender_model(result: dict, out_dir: Path) -> Path:
    """性别预测：模型准确率 vs 多数类基线 + 决策树特征重要性。"""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.1]})

    labels = ["多数类基线", "SVM（线性）", "决策树（depth=6）"]
    values = [result["majority_baseline"] * 100, result["svm_acc"] * 100, result["tree_acc"] * 100]
    colors = [NEUTRAL, PALETTE[0], PALETTE[2]]
    bars = ax1.bar(labels, values, color=colors, width=0.55)
    ax1.set_ylim(0, 100)
    ax1.axhline(50, color="#c53030", linestyle=":", linewidth=1)
    ax1.text(-0.42, 52, "随机猜测 50%", color="#c53030", fontsize=8, ha="left")
    ax1.set_ylabel("测试集准确率（%）")
    ax1.set_title("性别预测准确率：66.0% / 65.8%，仅高于基线")
    for b, v in zip(bars, values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    imp = result["feature_importance"].sort_values()
    ax2.barh(imp.index, imp.values, color=PALETTE[0], height=0.6)
    ax2.set_title("决策树特征重要性 Top 8：年龄与品类占主导")
    ax2.set_xlabel("重要性")
    ax2.grid(axis="y", visible=False)
    for i, v in enumerate(imp.values):
        ax2.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8, color="#4a5568")
    fig.tight_layout()
    return _save(fig, out_dir, "07_gender_model.png")
