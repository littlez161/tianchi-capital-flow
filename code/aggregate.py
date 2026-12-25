"""原始流水聚合器：把账户级明细整理为日级总量与渠道分层表。

本模块负责整个预测流程的数据准备阶段。输入是天池官方提供的账户级流水
（user_balance_table，约 284 万行），输出三张日级聚合表：

    * daily_totals     每日申购 / 赎回总额
    * channel_tiers    按「月份 × 渠道 × 金额档」拆分的日级分量
    * purchase_detail  申购渠道及活跃账户数的日级明细

金额档（大额 / 小额）的划分，采用该月起始之前 8 周内、金额为正的账户日
金额分位数（Q90 / Q95）作为门槛。这样做的好处是门槛随市场规模自动调整，
不会因为余额宝整体规模的增长而把越来越多的账户误判为「大额」。
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ---- 全局常量：时间轴与字段映射 -------------------------------------------
ROOT = Path(__file__).resolve().parent

PREDICT_PERIOD = pd.Period("2014-09", "M")
ALL_PERIODS = pd.period_range("2013-09", PREDICT_PERIOD, freq="M")
BACKTEST_PERIODS = pd.period_range("2014-03", PREDICT_PERIOD, freq="M")

OUTPUT_COLUMNS = ["date", "purchase", "redeem"]

CHANNEL_BY_SIDE = {
    "purchase": ["purchase_bank_amt", "purchase_bal_amt"],
    "redeem": ["tftocard_amt", "tftobal_amt"],
}
TOTAL_BY_SIDE = {"purchase": "total_purchase_amt", "redeem": "total_redeem_amt"}

# 法定节假日区间（含调休，数据中出现的所有假期）
HOLIDAY_RANGES = [
    ("2013-09-19", "2013-09-21"), ("2013-10-01", "2013-10-07"),
    ("2014-01-01", "2014-01-01"), ("2014-01-31", "2014-02-06"),
    ("2014-04-05", "2014-04-07"), ("2014-05-01", "2014-05-04"),
    ("2014-05-31", "2014-06-02"), ("2014-09-06", "2014-09-08"),
]
HOLIDAYS = pd.DatetimeIndex(
    [d for lo, hi in HOLIDAY_RANGES for d in pd.date_range(lo, hi)]
)

# 大额门槛所用的分位数
TIER_QUANTILES = (0.9, 0.95)

# 向后兼容的别名（其他模块沿用旧名）
TEST = PREDICT_PERIOD
PERIODS = ALL_PERIODS
HOLDOUTS = BACKTEST_PERIODS
COLS = OUTPUT_COLUMNS
AMOUNTS = CHANNEL_BY_SIDE
TOTALS = TOTAL_BY_SIDE


def _slice_tiers(flow, period):
    """为某个月份、所有渠道、所有分位数，切出大额/小额日级分量。"""
    channels = [c for pair in CHANNEL_BY_SIDE.values() for c in pair]
    start = period.start_time
    window_start = start - pd.Timedelta(weeks=8)
    history = flow[flow.date.between(window_start, start - pd.Timedelta(days=1))]
    scope = flow[flow.date.between(window_start, period.end_time)]

    pieces = []
    for channel, q in product(channels, TIER_QUANTILES):
        positive = history.loc[history[channel].gt(0), channel]
        if positive.empty:
            continue
        cutoff = float(positive.quantile(q))
        amount = scope[channel]
        frame = pd.DataFrame({
            "date": scope.date,
            "small": amount.where(amount.lt(cutoff), 0),
            "large": amount.where(amount.ge(cutoff), 0),
            "large_users": amount.ge(cutoff).astype(int),
        })
        daily = frame.groupby("date").sum()
        daily["large_ticket"] = daily.large / daily.large_users.replace(0, np.nan)
        daily["month"] = str(period)
        daily["channel"] = channel
        daily["quantile"] = q
        daily["threshold"] = cutoff
        pieces.append(daily.reset_index())
    return pieces


def build(raw_path):
    """从官方原始流水一次性生成全部中间聚合文件。"""
    channels = [c for pair in CHANNEL_BY_SIDE.values() for c in pair]
    usecols = ["report_date", *channels, *TOTAL_BY_SIDE.values(), "share_amt"]

    flow = pd.read_csv(raw_path, usecols=usecols)
    flow = flow[flow.report_date.between(20130701, 20140831)].copy()
    flow["date"] = pd.to_datetime(flow.report_date.astype(str))

    # 1) 渠道分层表
    tier_blocks = []
    for period in ALL_PERIODS:
        tier_blocks.extend(_slice_tiers(flow, period))
    pd.concat(tier_blocks, ignore_index=True).to_csv(
        ROOT / "data/tier_daily.csv", index=False)

    # 2) 每日总量表
    flow.groupby("date")[list(TOTAL_BY_SIDE.values())].sum().to_csv(
        ROOT / "data/totals.csv")

    # 3) 申购明细表（含活跃账户数）
    purchase_cols = ["purchase_bank_amt", "purchase_bal_amt", "share_amt",
                     TOTAL_BY_SIDE["purchase"]]
    active_counts = flow[purchase_cols[:2]].gt(0).astype(int).add_prefix("n_")
    daily_purchase = flow[purchase_cols].join(active_counts) \
        .groupby(flow.report_date).sum().rename_axis("date")
    daily_purchase.to_csv(ROOT / "data/purchase_daily.csv")
