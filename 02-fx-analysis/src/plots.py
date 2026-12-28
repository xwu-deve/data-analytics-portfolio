"""汇率分析：图表绘制。

配色语义：
- 蓝 / 灰：多数货币与中性参照；
- 橙：需要关注的对比对象（CNY、超阈值货币、被检验的模型）；
- 阴影：重大危机区间，用事件带而不是文字堆叠。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

PALETTE = ["#2b6cb0", "#dd6b20", "#2f855a", "#718096", "#b7791f", "#805ad5", "#c53030", "#319795"]
ACCENT, NEUTRAL, GRID, TEXT = "#dd6b20", "#a0aec0", "#e2e8f0", "#1a202c"
CJK_FONTS = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]

CRISES = [
    ("互联网泡沫", "2000-03-01", "2002-10-31"),
    ("全球金融危机", "2008-09-01", "2009-06-30"),
    ("欧债危机", "2011-07-01", "2012-12-31"),
    ("疫情冲击", "2020-02-01", "2020-06-30"),
]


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
        "legend.fontsize": 8.5,
    })


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _shade(ax, y_text=None, alpha=0.10) -> None:
    for label, start, end in CRISES:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#718096", alpha=alpha, linewidth=0, zorder=0)
        if y_text is not None:
            ax.text(pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2, y_text, label,
                    ha="center", va="top", fontsize=8, color="#4a5568")


# ------------------------------------------------------------------ 图 1
def plot_missing_rate(report, out_dir: Path) -> Path:
    """各货币缺失率：阈值 50% 一刀切，剔除已退出流通的 7 种货币。"""
    apply_style()
    mr = report.missing_rate * 100
    colors = [ACCENT if v > 50 else PALETTE[0] for v in mr.values]
    fig, ax = plt.subplots(figsize=(13, 5))
    bars = ax.bar(range(len(mr)), mr.values, color=colors, width=0.72)
    ax.axhline(50, color="#c53030", linestyle="--", linewidth=1.2)
    ax.text(-0.4, 52, "50% 缺失率阈值", color="#c53030", ha="left", fontsize=9)
    ax.set_xticks(range(len(mr)), mr.index, rotation=45, ha="right")
    ax.set_ylabel("缺失率（%）")
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_title(f"41 种货币中 {len(report.dropped)} 种缺失率超 50%（已退出流通），保留 {len(report.kept)} 种")
    ax.text(0.01, 0.95, f"剔除：{', '.join(report.dropped)}", transform=ax.transAxes, fontsize=8.5, color="#c53030", va="top")
    ax.text(0.01, 0.88, f"保留：{', '.join(report.kept)}", transform=ax.transAxes, fontsize=8, color="#4a5568", va="top", wrap=True)
    return _save(fig, out_dir, "01_missing_rate.png")


# ------------------------------------------------------------------ 图 2
def plot_standardized_trends(standardized: pd.DataFrame, major: list[str], out_dir: Path) -> Path:
    """主要货币 Z-score 走势（带危机期阴影）：危机时避险货币与新兴货币明显分化。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 5.6))
    for i, c in enumerate(major):
        lw, alpha, z = (1.0, 0.85, 2) if c != "CNY" else (1.8, 1.0, 4)
        ax.plot(standardized.index, standardized[c], label=c, color=PALETTE[i % len(PALETTE)], linewidth=lw, alpha=alpha, zorder=z)
    _shade(ax, y_text=standardized.max().max() + 0.25)
    ax.axhline(0, color="#718096", linestyle=":", linewidth=0.8)
    ax.set_title("主要货币相对走势（Z-score，1 EUR 兑该货币）：危机期走势分化，CNY 在 2005 年前近乎水平直线")
    ax.set_ylabel("标准化汇率（Z-score）")
    ax.set_ylim(standardized.min().min() - 0.4, standardized.max().max() + 0.7)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(ncol=7, loc="upper left", bbox_to_anchor=(0, -0.09))
    return _save(fig, out_dir, "02_standardized_trends.png")


# ------------------------------------------------------------------ 图 3
def plot_rolling_vol(rolling_vol: pd.DataFrame, major: list[str], out_dir: Path) -> Path:
    """30 日滚动年化波动率：危机期波动率脉冲式抬升（2008、2020）。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, c in enumerate(major):
        lw, alpha, z = (0.9, 0.75, 2) if c != "CNY" else (1.8, 1.0, 4)
        ax.plot(rolling_vol.index, rolling_vol[c], label=c, color=PALETTE[i % len(PALETTE)], linewidth=lw, alpha=alpha, zorder=z)
    for label, start, end in [("金融危机", "2008-09-01", "2009-06-30"), ("疫情冲击", "2020-02-01", "2020-06-30")]:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#718096", alpha=0.10, linewidth=0)
        ax.text(pd.Timestamp(start), rolling_vol[major].max().max() * 1.0, label, fontsize=8, color="#4a5568", rotation=90, va="top", ha="right")
    ax.set_title("30 日滚动年化波动率：2008 年金融危机与 2020 年疫情冲击出现明显脉冲")
    ax.set_ylabel("年化波动率（%）")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(ncol=7, loc="upper left", bbox_to_anchor=(0, -0.09))
    return _save(fig, out_dir, "03_rolling_volatility.png")


# ------------------------------------------------------------------ 图 4
def plot_correlation(rates: pd.DataFrame, cols: list[str], out_dir: Path) -> Path:
    """主要货币汇率水平值的相关系数矩阵。"""
    apply_style()
    corr = rates[cols].corr()
    fig, ax = plt.subplots(figsize=(7.2, 6))
    cmap = plt.get_cmap("RdBu_r").copy()
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color="white" if abs(v) > 0.6 else TEXT)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    ax.set_title("主要货币汇率相关性：CHF–CNY 0.91、AUD–CAD 0.70，GBP 与 CHF/CNY 负相关（−0.7）")
    return _save(fig, out_dir, "04_correlation.png")


# ------------------------------------------------------------------ 图 5
def plot_vol_boxplot(rolling_vol: pd.DataFrame, major: list[str], out_dir: Path) -> Path:
    """全部保留货币的年化波动率分布（箱线，按中位数排序），主要货币标橙。"""
    apply_style()
    stats_df = pd.DataFrame({"中位数": rolling_vol.median()}).sort_values("中位数")
    order = stats_df.index.tolist()
    data = [rolling_vol[c].dropna().values for c in order]
    fig, ax = plt.subplots(figsize=(11, 7.6))
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.62, showfliers=False,
                    medianprops=dict(color="white", linewidth=1.4),
                    whiskerprops=dict(color="#a0aec0"), capprops=dict(color="#a0aec0"))
    for patch, c in zip(bp["boxes"], order):
        patch.set_facecolor(ACCENT if c in major else "#90cdf4")
        patch.set_edgecolor("white")
        patch.set_alpha(0.95)
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=8)
    ax.set_xlabel("30 日滚动年化波动率（%）")
    ax.grid(axis="y", visible=False)
    ax.set_title("各货币年化波动率分布：ZAR、BRL、JPY 最高，CHF 等避险货币最低")
    ax.text(0.985, 0.04, "橙色 = 主要货币（USD/JPY/GBP/CHF/AUD/CAD/CNY）", transform=ax.transAxes, ha="right", fontsize=8.5, color="#4a5568")
    return _save(fig, out_dir, "05_volatility_boxplot.png")


# ------------------------------------------------------------------ 图 6
def plot_cny_ridgeline(returns_cny: pd.Series, out_dir: Path) -> Path:
    """EUR/CNY 日收益率按年分布的 Ridgeline 图（最新在上）：看肥尾与波动聚集。"""
    apply_style()
    df = returns_cny.to_frame("ret")
    df["year"] = df.index.year
    years = sorted(df["year"].unique(), reverse=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    rng = np.random.default_rng(0)
    for i, y in enumerate(years):
        vals = df.loc[df["year"] == y, "ret"].values * 100
        if len(vals) < 20:
            continue
        xs = np.linspace(-3, 3, 300)
        if vals.std() < 1e-8:  # 2005 年前人民币盯住美元，日收益率恒为 0
            dens = np.exp(-xs**2 / (2 * 0.012**2))
        else:
            dens = stats.gaussian_kde(vals, bw_method=0.25)(xs)
        dens = dens / dens.max() * 0.85
        base = i
        ax.fill_between(xs, base, base + dens, color=PALETTE[i % len(PALETTE)], alpha=0.75, linewidth=0.8, edgecolor="white")
        ax.plot(xs, base + dens, color="white", linewidth=0.6)
        ax.text(-3.15, base + 0.08, str(y), fontsize=7.5, color="#4a5568", ha="right")
        ax.axhline(base, color="#e2e8f0", linewidth=0.5, zorder=0)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.6, len(years) + 0.4)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("EUR/CNY 日收益率（%）")
    ax.set_title("EUR/CNY 日收益率年度分布演变（Ridgeline）：2005 年前恒为 0 的单点峰，2008、2015 与 2022 年后明显变宽")
    return _save(fig, out_dir, "06_cny_return_ridgeline.png")


# ------------------------------------------------------------------ 图 7
def plot_returns_diagnostics(returns_cny: pd.Series, out_dir: Path) -> Path:
    """CNY 收益率：分布 vs 正态、ACF、PACF（判断均值是否白噪声、是否存在 ARCH 效应）。"""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    # 剔除 2005 年汇改前固定汇率造成的零收益点，否则直方图会被单点峰压扁
    x = returns_cny[returns_cny != 0].values * 100
    ax = axes[0]
    ax.hist(x, bins=80, density=True, color="#90cdf4", edgecolor="white", linewidth=0.3, alpha=0.9)
    xs = np.linspace(x.min(), x.max(), 300)
    ax.plot(xs, stats.norm.pdf(xs, x.mean(), x.std()), color=ACCENT, linewidth=1.8, label="同均值方差正态")
    ax.set_title("分布：尖峰肥尾（超额峰度 6.7，剔除固定汇率期零收益）")
    ax.set_xlabel("日收益率（%）")
    ax.set_ylabel("密度")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(-3, 3)

    plot_acf(returns_cny, lags=30, ax=axes[1], title="ACF：收益率自相关几乎都在置信带内", color=PALETTE[0], vlines_kwargs={"colors": PALETTE[0]})
    plot_pacf(returns_cny, lags=30, ax=axes[2], title="PACF：无显著偏自相关（均值接近白噪声）", color=PALETTE[0], method="ywm")
    for a in axes[1:]:
        a.set_xlabel("滞后阶数")
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, out_dir, "07_returns_diagnostics.png")


# ------------------------------------------------------------------ 图 8
def plot_model_comparison(result: dict, out_dir: Path) -> Path:
    """ARIMA / XGBoost / LightGBM 与零收益基线对比：MAE、RMSE、方向准确率。"""
    apply_style()
    table = result["table"]
    models = ["零收益基线", "ARIMA(1,0,1)", "XGBoost", "LightGBM"]
    models = [m for m in models if m in table.index]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    colors = [NEUTRAL] + [PALETTE[i % len(PALETTE)] for i in range(len(models) - 1)]

    for ax, metric, fmt, title in [
        (axes[0], "MAE", "{:.4f}", "MAE（越低越好）：ARIMA 与「预测为 0」持平"),
        (axes[1], "RMSE", "{:.4f}", "RMSE（越低越好）：树模型误差略高于基线"),
    ]:
        vals = table.loc[models, metric].values
        bars = ax.bar(models, vals, color=colors, width=0.6)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0, max(vals) * 1.22)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, fmt.format(v), ha="center", fontsize=8.5)
        ax.tick_params(axis="x", rotation=15)

    vals = table.loc[models, "方向准确率"].values * 100
    base = result["direction_baseline"] * 100
    plot_vals = np.nan_to_num(vals, nan=0.0)
    bars = axes[2].bar(models, plot_vals, color=colors, width=0.6)
    axes[2].axhline(50, color="#718096", linestyle=":", linewidth=1.2)
    axes[2].axhline(base, color="#c53030", linestyle="--", linewidth=1.2)
    axes[2].text(-0.42, 48.6, "随机 50%", fontsize=8, color="#718096", ha="left")
    axes[2].text(-0.42, base + 0.5, f"多数类基线 {base:.1f}%", fontsize=8, color="#c53030", ha="left")
    axes[2].set_ylim(35, 62)
    axes[2].set_title("方向准确率：约 50%–51%，无法稳定预测涨跌", fontsize=10.5)
    axes[2].tick_params(axis="x", rotation=15)
    for b, v in zip(bars, vals):
        label = "—" if np.isnan(v) else f"{v:.1f}%"
        y_pos = 36 if np.isnan(v) else v + 0.6
        axes[2].text(b.get_x() + b.get_width() / 2, y_pos, label, ha="center", fontsize=8.5)

    fig.suptitle("下一日收益率预测对比：三种模型均未能优于「预测为 0」的基线，均值方向不可预测", fontsize=12.5, fontweight="bold", color=TEXT, y=1.04)
    fig.tight_layout()
    return _save(fig, out_dir, "08_model_comparison.png")


# ------------------------------------------------------------------ 图 9
def plot_garch(returns_cny: pd.Series, garch: dict, out_dir: Path) -> Path:
    """GARCH(1,1) 条件波动率 vs 30 日实现波动率：波动率具有聚集性与可预测性。"""
    apply_style()
    cond = garch["conditional_vol"]
    realized = (returns_cny.rolling(30).std() * np.sqrt(252) * 100).reindex(cond.index)
    desc = garch["summary"]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(realized.index, realized, color=NEUTRAL, linewidth=1.1, label="30 日实现波动率（年化）")
    ax.plot(cond.index, cond, color=ACCENT, linewidth=1.6, label="GARCH(1,1) 条件波动率（年化）")
    ax.set_title("GARCH(1,1) 条件波动率与实际波动率高度同步：收益率二阶矩存在明显聚集性")
    ax.set_ylabel("年化波动率（%）")
    ax.set_ylim(0, max(realized.max(), cond.max()) * 1.12)
    ax.legend(loc="upper right")
    info = f"样本：{desc['样本起点']} ~ {desc['样本终点']}（{int(desc['样本数'])} 个交易日）\nα+β = {desc['alpha+beta']:.4f}（持续性接近 1）\n年化无条件波动率 = {desc['年化无条件波动率(%)']:.1f}%"
    ax.text(0.012, 0.04, info, transform=ax.transAxes, va="bottom", fontsize=8.5, color="#4a5568",
            bbox=dict(facecolor="white", edgecolor="#e2e8f0", boxstyle="round,pad=0.4"))
    return _save(fig, out_dir, "09_garch_conditional_vol.png")
