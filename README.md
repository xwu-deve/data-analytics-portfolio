# 数据分析作品集 · Data Analytics Portfolio

面向 **数据分析 / 数据运营 / 商业分析** 岗位的个人项目仓库。两个项目都按「业务问题 → 数据口径 → 分析方法 → 结论与建议」组织，代码为可复现的模块化脚本，图表由脚本直接导出。

> 说明：两个项目使用的原始数据均不随仓库分发（见各项目 README 的「数据来源」），仓库仅保留代码、汇总结果与图表。报告与代码中的姓名、学号等个人信息已脱敏。

## 项目一览

| 项目 | 业务问题 | 关键结果 | 技术栈 |
|---|---|---|---|
| [01 · 服装零售销售洞察与策略优化](01-retail-bi/) | 9 家门店销售与利润波动大、缺少系统归因，如何定位关键驱动并给出运营动作 | 清洗 2047 → 2030 条订单；Q3 贡献 63.3% 销售额；T恤占 43.8% 销量但利润仅 37.6%；客户数量—利润 r=0.74；RFM 四群；下月预测 8,849–36,182 元 | Python（pandas / scikit-learn）、SQL 口径、Matplotlib、RFM、K-Means、SVM / 决策树、时间序列移动平均 |
| [02 · 全球外汇汇率波动可视化与多模型预测](02-fx-analysis/) | 41 种货币、27 年日频汇率：如何刻画波动与联动，并检验汇率是否可预测 | 缺失率 50% 阈值保留 34 种货币；CNY 超额峰度 6.74；ARIMA / XGBoost / LightGBM 均未优于「预测为 0」基线（MAE 0.0029–0.0031）；GARCH(1,1) α+β=0.9955 → 均值不可预测、波动率可预测 | Python、statsmodels、arch、LightGBM、XGBoost、Plotly / Seaborn |

## 仓库结构

```
data-analytics-portfolio/
├── 01-retail-bi/
│   ├── run_all.py          # 一键运行：清洗 → 汇总 → 图表 → 指标
│   ├── src/                # cleaning.py / analysis.py / plots.py
│   ├── figures/            # 7 张分析图
│   ├── outputs/            # 汇总表 csv + metrics.json
│   └── README.md
├── 02-fx-analysis/
│   ├── run_all.py
│   ├── src/                # data.py / analysis.py / plots.py
│   ├── figures/            # 9 张分析图
│   ├── outputs/            # 汇总表 csv + metrics.json
│   └── README.md
├── requirements.txt
└── README.md
```

## 如何复现

```bash
pip install -r requirements.txt

# 项目一：零售 BI（需要优衣库销售数据 xlsx）
cd 01-retail-bi
python run_all.py --data "path/to/uniqlo_sell.xlsx"

# 项目二：外汇分析（需要 ECB eurofxref-hist.csv）
cd 02-fx-analysis
python run_all.py --data "path/to/eurofxref-hist.csv"
```

两个脚本都只依赖命令行传入的数据路径，不会修改原始数据；图表写入 `figures/`，汇总表写入 `outputs/`。

## 数据来源

- **零售**：天池「优衣库销售数据」（UCI / 天池公开数据集），共 2047 行、15 字段；因数据许可未随仓库分发，字段口径见 [01-retail-bi/README.md](01-retail-bi/README.md)。
- **汇率**：欧洲央行 ECB Data Portal，Euro foreign exchange reference rates（`eurofxref-hist.csv`，1999-01-04 至 2026-05-21，7010 个交易日 × 41 种货币），公开数据。

## 技能索引

- **取数与处理**：SQL（多表关联 / 分组汇总 / 口径对齐）、Python（pandas / numpy）、Excel（透视表）
- **指标体系**：指标定义与口径对齐、指标分层与多维下钻（OLAP）、字段口径说明
- **分析与建模**：RFM、K-Means、逻辑回归 / 随机森林 / LightGBM / XGBoost、ARIMA / GARCH、假设检验
- **可视化**：Tableau、Plotly、Matplotlib / Seaborn，看板搭建与周期性分析报告
