"""周末分渠道修正：把赎回拆成「转银行卡 / 转余额 / 消费」三个分量。

针对每月若干关键日期窗口（月初 10-12、月中 15-16、月末 23-24），分别
估计各渠道在「金额、账户数、笔均金额」上的对数偏差，再叠加成对赎回
总量的修正。控制组取当月 1-25 日中、不属于任何窗口的日期。
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

# 三个赎回渠道及其对应的账户数字段
AMOUNT = ["tftocard_amt", "tftobal_amt", "consume_amt"]
COUNT = [f"n_{channel}" for channel in AMOUNT]

HOLIDAYS = pd.DatetimeIndex([d for start, end in [
    ("2013-09-19", "2013-09-21"), ("2013-10-01", "2013-10-07"), ("2014-01-01", "2014-01-01"),
    ("2014-01-31", "2014-02-06"), ("2014-04-05", "2014-04-07"), ("2014-05-01", "2014-05-04"),
    ("2014-05-31", "2014-06-02"),
] for d in pd.date_range(start, end)])

WINDOWS = {"early": (10, 11, 12), "middle": (15, 16), "late": (23, 24)}

# 参与修正的变量：转卡账户数、转卡笔均、转卡合计、转余额账户数、消费账户数、全渠道账户数
VARIABLES = ("card_count", "card_ticket", "card_both",
             "wallet_count", "consume_count", "all_count")

CONTROL = [d for d in range(1, 26) if all(d not in w for w in WINDOWS.values())]
TEST_MONTH = pd.Period("2014-09", "M")


def load_history(raw):
    """加载（或从原始流水构建）日级赎回渠道明细。"""
    if raw:
        frame = pd.read_csv(raw, usecols=["report_date", "total_redeem_amt", *AMOUNT])
        frame = frame[frame.report_date.between(20130701, 20140831)].copy()
        for amount, count in zip(AMOUNT, COUNT):
            frame[count] = frame[amount].gt(0).astype(int)
        frame = frame.groupby("report_date").sum()
        frame.to_csv(ROOT / "data" / "daily.csv")
    else:
        frame = pd.read_csv(ROOT / "data" / "daily.csv", index_col=0)
    assert frame.index.max() == 20140831
    assert frame[AMOUNT].sum(axis=1).equals(frame.total_redeem_amt)
    frame.index = pd.to_datetime(frame.index.astype(str))
    return frame


def snapshot(history, month):
    """用前 8 周的同星期中位数做基准，估计某月各窗口各渠道的对数偏差。

    返回 (基准, 实际, 各窗口效果)：
        基准    该月每日的同星期中位数水平
        实际    该月每日的真实观测
        效果    {窗口: 各渠道变量的对数偏差（相对控制组）}
    """
    start = month.start_time
    past = history.loc[start - pd.Timedelta(weeks=8):start - pd.Timedelta(days=1)]
    past = past[~past.index.isin(HOLIDAYS)]
    shape = past.groupby(past.index.weekday)[AMOUNT + COUNT].median()

    dates = pd.date_range(start, month.end_time.normalize())
    normal = shape.loc[dates.weekday].set_axis(dates)
    actual = history.reindex(dates)

    logs = np.log(actual[AMOUNT + COUNT].div(normal).where(actual[AMOUNT + COUNT].gt(0)))
    logs = logs[~logs.index.isin(HOLIDAYS)]
    logs["card_ticket"] = logs[AMOUNT[0]] - logs[COUNT[0]]

    control = logs.loc[logs.index.day.isin(CONTROL)].median()
    effects = {}
    for key, days in WINDOWS.items():
        window_logs = logs[logs.index.day.isin(days)]
        effects[key] = window_logs.median() - control
    return normal, actual, effects


def factors(archive, month, lookback):
    """用过去 lookback 个月的效果做中位数收缩估计。"""
    past = pd.period_range(end=month - 1, periods=lookback, freq="M")
    return {key: pd.DataFrame([archive[m][2][key] for m in past]).median().fillna(0) * lookback / (lookback + 2)
            for key in WINDOWS}


def deltas(normal, effects):
    """把各窗口的对数偏差叠加成每个渠道变量的金额修正量。"""
    adjustments = {v: np.zeros(len(normal)) for v in VARIABLES}
    for key, days in WINDOWS.items():
        take = normal.index.day.isin(days)
        n = normal.loc[take]
        f = effects[key]
        # 每个变量对应哪些渠道的对数偏差组合
        recipes = {
            "card_count": [(0, f[COUNT[0]])],
            "card_ticket": [(0, f["card_ticket"])],
            "card_both": [(0, f[COUNT[0]] + f["card_ticket"])],
            "wallet_count": [(1, f[COUNT[1]])],
            "consume_count": [(2, f[COUNT[2]])],
            "all_count": [(i, f[c]) for i, c in enumerate(COUNT)],
        }
        for label, changes in recipes.items():
            adjustments[label][take] = sum(n[AMOUNT[i]] * np.expm1(v) for i, v in changes)
    return adjustments
