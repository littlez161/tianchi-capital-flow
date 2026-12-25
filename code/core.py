"""预测引擎的底层数学工具箱。

这里集中了渠道修正方案里反复出现的几类基础运算：

    日期对齐      aligned_dates      把「第几日」翻译成某月的真实日期
    窗口抽样      historical_window  抽取某月某窗口的分量、基准与趋势
    偏差编码      archived_effect    把窗口偏差拆成「水平 + 形状」对数项
    稳健估计      estimate           历史中位数 × n/(n+2) 收缩
    金额折算      delta / apply      对数偏差 → 金额修正 → 写回基线
    数据加载      load / gaps        冻结数据读取、相对参考的差距度量

设计约定：所有「偏差」都在对数域表示，折算回金额时用 expm1，避免大数
相减损失精度；所有「估计」都带样本量收缩，防止小样本过拟合。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import (
    AMOUNTS, COLS, HOLDOUTS, HOLIDAYS, PERIODS, TEST, TOTALS, build,
)

ROOT = Path(__file__).resolve().parent

# 申购 / 赎回在评分中的权重
SCORE_WEIGHTS = np.array([0.45, 0.55])


def aligned_dates(month, days, alignment):
    """把「第几日」映射到某月的实际日期。

    alignment == "day"  时直接取该月的第几天；
    否则按测试月对应日期的「星期几 + 第几周」在历史月里对齐。
    """
    month_calendar = pd.date_range(month.start_time, month.end_time.normalize())
    if alignment == "day":
        return month_calendar[np.array(days) - 1]

    # 用测试月的日历确定每个目标日的 (星期几, 月内周序)
    test_calendar = pd.date_range(TEST.start_time, periods=30)
    anchors = [(test_calendar[d - 1].weekday(), (d - 1) // 7) for d in days]
    return pd.DatetimeIndex(
        [month_calendar[month_calendar.weekday == w][k] for w, k in anchors]
    )


def historical_window(block, total, month, days, alignment, tier):
    """抽取某月某日期窗口的历史分量、基准（同星期中位数）与趋势。"""
    start = month.start_time
    dates = aligned_dates(month, days, alignment)
    if month != TEST and dates.isin(HOLIDAYS).any():
        return None

    # 月初之前的同星期中位数 → 基准水平
    prior = block.loc[(block.index < start) & ~block.index.isin(HOLIDAYS), tier]
    weekday_level = prior.groupby(prior.index.weekday).median()
    normal = weekday_level.reindex(dates.weekday).to_numpy()

    # 当月该窗口的实际观测
    raw = block.loc[(block.index >= start) & ~block.index.isin(HOLIDAYS), tier]
    observed = raw.reindex(dates).to_numpy()

    # 当月其余日期的相对趋势（用于把基准微调向当月水平）
    controls = raw.loc[~raw.index.isin(dates)]
    shares = controls / weekday_level.reindex(controls.index.weekday).set_axis(controls.index)
    same_weekdays = shares.where(np.isfinite(shares)).groupby(shares.index.weekday).median()
    trend = same_weekdays.reindex(dates.weekday).to_numpy()

    # 过去 8 周总量的同星期中位数 → 总量基准
    old = total.loc[start - pd.Timedelta(weeks=8):start - pd.Timedelta(days=1)]
    old = old.loc[~old.index.isin(HOLIDAYS)]
    old_total = old.groupby(old.index.weekday).median().reindex(dates.weekday).to_numpy()

    return dates, normal, observed, trend, old_total, total.reindex(dates).to_numpy()


def archived_effect(normal, observed, trend, center):
    """把某月窗口的观测相对基准的对数偏差拆成「水平 + 形状」两部分。

    center == "weekday" 用纯同星期基准，否则叠加当月趋势。
    返回 [水平项, 形状项1, 形状项2, ...]；形状项之和恒为 0（对数域）。
    """
    expected = normal if center == "weekday" else normal * trend
    if not (np.all(expected > 0) and np.all(observed > 0)):
        return None
    level = np.log(observed.sum() / expected.sum())
    timing = np.log(observed / observed.sum()) - np.log(expected / expected.sum())
    return np.r_[level, timing]


def estimate(evidence, month, lookback):
    """用过去 lookback 个月的对数偏差做稳健估计：中位数 × n/(n+2)。"""
    past = pd.period_range(end=month - 1, periods=lookback, freq="M")
    sample = [evidence[m] for m in past if evidence.get(m) is not None]
    if len(sample) < 3:
        return None
    return np.median(sample, axis=0) * len(sample) / (len(sample) + 2)


def delta(cohort, factors, mechanism, strength):
    """把「水平 + 形状」对数偏差折算成金额修正量。

    mechanism:
        "level"  只调整窗口总量，内部按比例分配
        "shape"  只调整内部结构，窗口总量不变
        其它     总量与结构都调
    """
    level, shape = factors[0], factors[1:]
    size = cohort.sum()
    if mechanism != "shape":
        size *= np.exp(strength * level)
    allocation = cohort if mechanism == "level" else cohort * np.exp(strength * shape)
    change = size * allocation / allocation.sum() - cohort
    if mechanism == "shape":
        assert abs(change.sum()) < 1e-5
    return change


def apply(base, side, days, changes, preserve_sum):
    """把修正量写回基线，可选保持窗口总和不变（仅重分配）。"""
    out = base.copy()
    mask = out.date.mod(100).isin(days)
    seq = [days.index(d) for d in out.loc[mask, "date"].mod(100)]
    rounded = np.rint(changes[seq]).astype("int64")
    if preserve_sum:
        rounded[np.argmax(np.abs(rounded))] -= rounded.sum()
    out.loc[mask, side] = base.loc[mask, side].to_numpy() + rounded
    return out


def load():
    """加载冻结的中间聚合表、基线预测与参考预测。"""
    data = pd.read_csv(ROOT / "data/tier_daily.csv", parse_dates=["date"])
    cohorts = {key: block.set_index("date") for key, block in data.groupby(["month", "channel", "quantile"])}
    totals = pd.read_csv(ROOT / "data/totals.csv", index_col=0, parse_dates=True)
    assert totals.index.max() == pd.Timestamp("2014-08-31")
    base = pd.read_csv(ROOT / "data/baseline.csv", header=None, names=COLS)
    refs = [pd.read_csv(ROOT / f"data/ref{n}.csv", header=None, usecols=[0, 1, 2], names=COLS) for n in (189, 196)]
    assert all(base.date.equals(r.date) for r in refs)
    return cohorts, totals, base, refs


def gaps(prediction, refs):
    """计算预测相对两份参考预测的逐列平均绝对相对差（申购 45% / 赎回 55% 加权）。"""
    losses = [(prediction.iloc[:, 1:] / ref.iloc[:, 1:] - 1).abs().mean().to_numpy() for ref in refs]
    return tuple(v for x in losses for v in (*x, x @ SCORE_WEIGHTS))


def make_archive(cohorts, totals, side, days, alignment, channel, quantile, tier):
    return {m: historical_window(cohorts[str(m), channel, quantile], totals[TOTALS[side]], m, days, alignment, tier)
            for m in PERIODS if (str(m), channel, quantile) in cohorts}


def effects(archives, center):
    return {m: archived_effect(*a[1:4], center) for m, a in archives.items() if a is not None and m < TEST}
