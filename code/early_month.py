"""月初 / 月中 / 周末窗口的赎回渠道修正。

思路与主流程一致：把某窗口的赎回按「渠道 × 金额档」拆开，以过去 8 周
同星期中位数为基准，估计该窗口的对数偏差（水平 + 形状），作为对基线
赎回的修正依据。本模块额外支持「按工作日对齐」和「按周序对齐」两种
窗口定位方式，用于处理月初第 n 个开市日这类不规则窗口。
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import HOLDOUTS, HOLIDAYS, PERIODS, TEST, TOTALS, build
from core import ROOT, apply, delta, estimate, gaps, load

FIELDS = ["window", "alignment", "channel", "percentile", "tier", "feature",
          "months", "mechanism", "strength"]

WINDOWS = {
    "early_1_2": (1, 2), "early_1_3": (1, 2, 3), "early_1_4": (1, 2, 3, 4),
    "early_4_5": (4, 5), "middle_10_12": (10, 11, 12),
    "middle_11_13": (11, 12, 13), "weekend_13_14": (13, 14),
}
CHANNELS = ("tftocard_amt", "tftobal_amt", "consume_amt", "total_redeem_amt")


def slots(month, days, alignment):
    """把「第几日」映射到某月实际日期。

    支持三种对齐：
        ordinal  按「星期几 + 月内周序」对齐（与测试月同型）
        working  按「第 n 个开市日」对齐（跳过周末与节假日）
        其它     直接取该月第几天
    """
    month_calendar = pd.date_range(month.start_time, month.end_time.normalize())
    target = pd.date_range(TEST.start_time, TEST.end_time.normalize())[np.array(days) - 1]

    if alignment == "ordinal":
        return pd.DatetimeIndex(
            [month_calendar[month_calendar.weekday == d.weekday()][(d.day - 1) // 7]
             for d in target]
        )
    if alignment == "working":
        open_days = month_calendar[(month_calendar.weekday < 5) & ~month_calendar.isin(HOLIDAYS)]
        test_open = pd.bdate_range(TEST.start_time, TEST.end_time.normalize())
        test_open = test_open[~test_open.isin(HOLIDAYS)]
        ranks = test_open.get_indexer(target)
        return open_days[ranks]
    return month_calendar[np.array(days) - 1]


def normal(series, month, dates, weeks):
    """过去 weeks 周、同星期的中位数基准。"""
    start = month.start_time
    training = series.loc[start - pd.Timedelta(weeks=weeks):start - pd.Timedelta(days=1)]
    training = training.loc[~training.index.isin(HOLIDAYS)]
    return training.groupby(training.index.weekday).median().reindex(dates.weekday).to_numpy()


def source(cohorts, daily, month, channel, q, tier, feature):
    """取出某渠道某分层的分量（金额 / 账户数 / 笔均）。

    tier == "all" 时直接用日级总量表；否则取渠道分层表里的对应档。
    feature 决定返回的「信号」是金额本身、账户数还是笔均金额。
    """
    if tier == "all":
        if feature == "count":
            return daily[channel], daily[f"n_{channel}"]
        if feature == "ticket":
            return daily[channel], daily[channel] / daily[f"n_{channel}"].replace(0, np.nan)
        return daily[channel], daily[channel]

    tier_data = cohorts.get((str(month), channel, q))
    if tier_data is None:
        return None
    if feature == "ticket":
        return tier_data.large, tier_data.large_ticket
    if feature == "count":
        return tier_data.large, tier_data.large_users
    return tier_data[tier], tier_data[tier]


def observations(cohorts, daily, days, alignment, channel, q, tier, feature):
    """抽取所有月份该窗口的观测与对数偏差。"""
    total = daily.total_redeem_amt
    records = {}
    learned = {}
    for month in PERIODS:
        ds = slots(month, days, alignment)
        if ds.isin(HOLIDAYS).any() or (ds.month != month.month).any():
            continue
        series = source(cohorts, daily, month, channel, q, tier, feature)
        if series is None:
            continue
        amount, signal = series
        usual = normal(amount, month, ds, 8)
        daily_base = normal(total, month, ds, 8)
        if not ((usual > 0).all() and (daily_base > 0).all()):
            continue

        prior = normal(signal, month, ds, 8)
        active = signal.reindex(ds).to_numpy()
        # 当月其余日期的相对趋势
        ordinary = signal[(signal.index >= month.start_time) & (signal.index <= month.end_time)
                          & ~signal.index.isin(ds) & ~signal.index.isin(HOLIDAYS)]
        relative = ordinary / normal(signal, month, ordinary.index, 8)
        ratio = relative.where(np.isfinite(relative)) \
            .groupby(ordinary.index.weekday).median().reindex(ds.weekday).to_numpy()
        need = prior * ratio

        if month < TEST and (need > 0).all() and (active > 0).all():
            if feature == "amount":
                level = np.log(active.sum() / need.sum())
                shape = np.log(active / active.sum()) - np.log(need / need.sum())
                learned[month] = np.r_[level, shape]
            else:
                learned[month] = np.log(active / need)
        records[month] = (ds, usual, daily_base, total.reindex(ds).to_numpy())
    return records, learned
