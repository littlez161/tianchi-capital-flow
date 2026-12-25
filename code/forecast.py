"""主流程：搜索并施加「第二个周末大额转银行卡赎回」的最优修正。

从冻结的 v46 基线出发，针对每月第二个周末（13、14 日）的大额转银行卡赎回，
评估其相对普通周末的对数偏差，用「过去六个月中位数 × 收缩」估计，以半强度
叠加到基线赎回上，生成最终 30 天预测（申购列保持基线不变）。

用法：
    python forecast.py                # 全量搜索 + 留月回测（较慢）
    python forecast.py --selected-only  # 只跑 data/selection.csv 里冻结的配置
"""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from aggregate import HOLDOUTS, HOLIDAYS, PERIODS, TEST
from core import ROOT, apply, delta, estimate, gaps, load
from early_month import normal, source
import weekend_components as weekend

# 候选窗口：第二个周末（13/14）、第三个周末（20/21）及其单日变体
WINDOWS = {
    "second_pair": (13, 14), "second_sat": (13,), "second_sun": (14,),
    "third_pair": (20, 21), "third_sat": (20,),
}
KEYS = ["window", "alignment", "channel", "tier", "percentile", "feature",
        "months", "mechanism", "strength"]
CHANNELS = ("tftocard_amt", "tftobal_amt", "consume_amt", "total_redeem_amt")


def dates_for(month, days, alignment):
    """把「第几日」映射到某月实际日期，支持按日 / 按第 n 个周末 / 相邻对齐。"""
    calendar = pd.date_range(month.start_time, month.end_time.normalize())
    if alignment == "date":
        return calendar[np.array(days) - 1]
    if alignment == "nth_weekend":
        return pd.DatetimeIndex(
            [calendar[calendar.weekday == ((d - 13) % 7 + 5)][(d - 1) // 7] for d in days]
        )
    # adjacent：以该月第 (days[0]-1)//7 个周六为锚点，向后顺延
    sat = calendar[calendar.weekday == 5][(days[0] - 1) // 7]
    return pd.DatetimeIndex([sat + pd.Timedelta(days=(d - 13) % 7) for d in days])


def existing(daily_totals):
    """重建已有修正：六个月半强度的周日项，叠加月初（10-12 日）的周末分量修正。

    这是 v46 基线里已经包含的两类修正，需要在评估新修正时先还原出来，
    避免重复计算。
    """
    total = daily_totals.total_redeem_amt
    sunday_factor = {}
    cards = {m: weekend.snapshot(daily_totals, m) for m in PERIODS}

    # 估计每月「周日相对工作日」的对数偏差
    for m in PERIODS[PERIODS < TEST]:
        dates = pd.date_range(m.start_time, m.end_time.normalize())
        relative = total.reindex(dates) / normal(total, m, dates, 8)
        select = (dates.day >= 7) & (dates.day <= 25) & ~dates.isin(HOLIDAYS)
        sunday = relative[select & (dates.weekday == 6)].median()
        weekday = relative[select & (dates.weekday < 5)].median()
        if sunday > 0 and weekday > 0:
            sunday_factor[m] = np.log(sunday / weekday)

    # 把周日项与月初周末分量叠加
    augments = {}
    for m in HOLDOUTS:
        daily, _, _ = cards[m]
        weekdays = daily.index.weekday
        previous = weekend.deltas(daily, weekend.factors(cards, m, 6))["card_both"]
        adjustment = np.where(daily.index.day.isin([10, 11, 12]), previous, 0.)
        shrink = estimate(sunday_factor, m, 6)
        if shrink is not None:
            include = (weekdays == 6) & (daily.index.day >= 7) & (daily.index.day <= 25) & ~daily.index.isin(HOLIDAYS)
            adjustment += normal(total, m, daily.index, 8) * np.expm1(.5 * shrink) * include
        augments[m] = pd.Series(adjustment, index=daily.index)
    return augments


def observe(book, daily_totals, days, alignment, channel, tier, q, feature):
    """抽取所有月份该窗口的分量份额与对数偏差。

    返回：
        outcomes  {月份: (日期, 渠道份额, 真实赎回总量)}
        factors   {月份: 对数偏差（水平+形状 / 直接）}
    """
    total = daily_totals.total_redeem_amt
    outcomes = {}
    factors = {}
    for m in PERIODS:
        dates = dates_for(m, days, alignment)
        if dates.isin(HOLIDAYS).any() or (dates.month != m.month).any():
            continue
        series = source(book, daily_totals, m, channel, q, tier, feature)
        if series is None:
            continue
        amount, measure = series
        ordinary = normal(amount, m, dates, 8)
        totals = normal(total, m, dates, 8)
        if not ((ordinary > 0).all() and (totals > 0).all()):
            continue

        # 渠道份额 = 该渠道大额分量 / 总赎回
        outcomes[m] = (dates, ordinary / totals, total.reindex(dates).to_numpy())
        if m == TEST:
            continue

        # 用当月其余日期估计趋势，再算窗口的对数偏差
        selection = measure.loc[m.start_time:m.end_time]
        selection = selection.loc[~selection.index.isin(dates) & ~selection.index.isin(HOLIDAYS)]
        ratio = selection / normal(measure, m, selection.index, 8)
        center = ratio.where(np.isfinite(ratio)).groupby(selection.index.weekday).median()
        benchmark = normal(measure, m, dates, 8) * center.reindex(dates.weekday).to_numpy()
        truth = measure.reindex(dates).to_numpy()
        if (benchmark > 0).all() and (truth > 0).all():
            log = np.log(truth / benchmark)
            if feature == "amount":
                log = np.r_[np.log(truth.sum() / benchmark.sum()),
                            np.log(truth / truth.sum()) - np.log(benchmark / benchmark.sum())]
            factors[m] = log
    return outcomes, factors


def _candidate_configs():
    """枚举待评估的 (渠道, 金额档, 分位数, 特征) 组合。"""
    configs = [(c, "all", .9, "amount") for c in CHANNELS]
    configs += [(c, "all", .9, f) for c, f in product(CHANNELS[:3], ("count", "ticket"))]
    configs += [(c, "large", q, f)
                for c, q, f in product(CHANNELS[:2], (.9, .95), ("amount", "count", "ticket"))]
    return configs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--selected-only", action="store_true",
                        help="Run the saved configuration only.")
    args = parser.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    cfg = ROOT / "data/selection.csv"
    chosen = tuple(pd.read_csv(cfg).iloc[0][k] for k in KEYS) if cfg.exists() else None
    if args.selected_only and chosen is None:
        parser.error("--selected-only requires data/selection.csv")

    book, _, base, refs = load()
    daily_totals = pd.read_csv(ROOT / "data/legacy_daily.csv", index_col=0)
    daily_totals.index = pd.to_datetime(daily_totals.index.astype(str))
    assert daily_totals.index.max() == pd.Timestamp("2014-08-31")

    prior = existing(daily_totals)
    rows, target, forecasts = [], [], {}

    search_space = product(WINDOWS.items(), ("date", "nth_weekend", "adjacent"),
                           _candidate_configs())
    for (label, days), alignment, (channel, tier, q, feature) in search_space:
        if args.selected_only and (label, alignment, channel, tier, q, feature) != chosen[:6]:
            continue
        archive, learned = observe(book, daily_totals, days, alignment, channel, tier, q, feature)

        for m in HOLDOUTS:
            if m not in archive:
                continue
            dates, share, truth = archive[m]
            share = share.clip(0, 1)
            correction = prior[m].reindex(dates).to_numpy()
            is_test = m == TEST

            if is_test:
                assert dates.day.tolist() == list(days)
                current = base.loc[base.date.mod(100).isin(days), "redeem"].to_numpy()
            else:
                proxies = {w: normal(daily_totals.total_redeem_amt, m, dates, w) + correction
                           for w in (4, 8, 12)}

            for months in (4, 6, 8):
                effect = estimate(learned, m, months)
                if effect is None:
                    continue
                modes = (("level", "shape", "both") if len(days) > 1 else ("level",)) \
                    if feature == "amount" else ("direct",)

                for mode, strength in product(modes, (.5, 1.)):
                    key = (label, alignment, channel, tier, q, feature, months, mode, strength)
                    if args.selected_only and key != chosen:
                        continue

                    def change(current, share=share, effect=effect, mode=mode, strength=strength):
                        amounts = current * share
                        if mode == "direct":
                            return amounts * np.expm1(strength * effect)
                        return delta(amounts, effect, mode, strength)

                    if is_test:
                        add = change(current)
                        result = apply(base, "redeem", days, add, mode == "shape")
                        if result.redeem.gt(0).all():
                            forecasts[key] = result
                            target.append((*key, *gaps(result, refs),
                                           *np.pad(add, (0, 2 - len(add)), constant_values=np.nan)))
                        continue

                    for w, current in proxies.items():
                        for scale in (.97, 1., 1.03):
                            z = current * scale
                            old = np.abs(z / truth - 1).mean()
                            new = np.abs((z + change(z)) / truth - 1).mean()
                            rows.append((*key, str(m), w, scale, old, new, old - new))

    # 汇总回测结果
    history = pd.DataFrame(rows, columns=[*KEYS, "month", "weeks", "scale", "old", "new", "gain"])
    history.to_csv(ROOT / "results/history.csv", index=False)
    score = history.groupby([*KEYS, "weeks", "scale"]).agg(
        old=("old", "mean"), new=("new", "mean"), count=("gain", "size"),
        wins=("gain", lambda x: x.gt(0).sum()),
        trim=("gain", lambda x: x.nsmallest(max(1, len(x) - 2)).mean())).reset_index()
    score.to_csv(ROOT / "results/sensitivity.csv", index=False)
    stress = (score.old > score.new).groupby([score[k] for k in KEYS]).sum().rename("stress").reset_index()

    summary = pd.DataFrame(target, columns=[*KEYS, "p189", "r189", "g189",
                                            "p196", "r196", "g196", "delta1", "delta2"])
    summary = summary.merge(score.query("weeks==8 and scale==1"), on=KEYS).merge(stress, on=KEYS)
    summary.to_csv(ROOT / "results/comparison.csv", index=False)

    print("Baseline", gaps(base, refs))
    print(summary.query("count>=5 and wins>=4 and trim>0 and stress>=8")
          .sort_values("g196").head(22).round(6).to_string(index=False))

    if chosen is not None:
        final = forecasts[chosen]
        assert final.purchase.equals(base.purchase)
        final.to_csv(ROOT / "submission.csv", header=False, index=False)


if __name__ == "__main__":
    main()
