"""留月敏感性检验：逐一拿掉一个训练月，检查所选修正的稳健性。

对每种日期对齐方式（按日 / 按第 n 个周末 / 相邻），分别计算：
    - 完整样本下的修正量
    - 每次剔除一个训练月后的修正量
如果剔除某月后修正量剧烈变化，说明该修正对个别月份过度依赖，需谨慎。
"""
import pandas as pd

from aggregate import TEST
from core import ROOT, delta, estimate, load
from forecast import observe


def main():
    book, _, base, _ = load()
    daily_totals = pd.read_csv(ROOT / "data/legacy_daily.csv", index_col=0)
    daily_totals.index = pd.to_datetime(daily_totals.index.astype(str))

    rows = []
    original = base.loc[base.date.mod(100).isin([13, 14]), "redeem"].to_numpy()

    for mode in ("adjacent", "nth_weekend", "date"):
        archive, signals = observe(book, daily_totals, (13, 14), mode,
                                   "tftocard_amt", "large", .95, "amount")
        local = original * archive[TEST][1].clip(0, 1)
        fit = estimate(signals, TEST, 6)
        rows.append((mode, "none", *delta(local, fit, "level", .5)))

        # 逐一剔除一个训练月
        for m in pd.period_range(end=TEST - 1, periods=6, freq="M"):
            if m not in signals:
                continue
            update = estimate({k: v for k, v in signals.items() if k != m}, TEST, 6)
            if update is not None:
                rows.append((mode, str(m), *delta(local, update, "level", .5)))

    pd.DataFrame(rows, columns=["alignment", "omitted_month", "delta13", "delta14"]).to_csv(
        ROOT / "results/training_month_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
