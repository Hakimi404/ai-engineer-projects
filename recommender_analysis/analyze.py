"""Which version of a recommendation model earns the most, and is it fair?

python -m recommender_analysis.analyze
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from recommender_analysis.make_data import make_events

HERE = Path(__file__).parent


def summarize(events, by):
    """Conversion, profit and return on the AI cost for every group."""
    table = events.groupby(by).agg(
        events=("converted", "size"), conversion=("converted", "mean"), revenue=("revenue", "sum"),
        ai_cost=("inference_cost", "sum"), product_cost=("product_cost", "sum"), profit=("profit", "sum"))
    table["ai_roi_percent"] = 100 * table["profit"] / table["ai_cost"]
    table["overall_roi_percent"] = 100 * table["profit"] / (table["ai_cost"] + table["product_cost"])
    return table


def profit_difference(events, old, new, rounds=2000, seed=0):
    """95 % interval for how much more one visit earns with `new` than with `old` (bootstrap).

    The visits are drawn again and again by chance. If the interval contains 0, the winner is not certain.
    """
    random = np.random.default_rng(seed)

    def means(version):
        profit = events.loc[events["version"] == version, "profit"].to_numpy()
        return np.array([random.choice(profit, len(profit)).mean() for _ in range(rounds)])

    return np.percentile(means(new) - means(old), [2.5, 97.5])


def bias_p_value(events, column):
    """Chance to see such differences if `column` had no influence on being recommended."""
    return chi2_contingency(pd.crosstab(events[column], events["recommended"])).pvalue


def unusual_groups(events, column, limit=0.10):
    """Groups whose recommendation rate is more than `limit` away from the average (relative)."""
    rates = events.groupby(column)["recommended"].mean()
    average = events["recommended"].mean()
    return rates[(rates / average - 1).abs() > limit]


def report(events):
    versions = summarize(events, "version")
    for column in ("region", "age_group"):
        versions["p_" + column] = [bias_p_value(part, column) for _, part in events.groupby("version")]
    return versions


def main():
    events = make_events()
    pd.set_option("display.width", 160, "display.max_columns", 20)
    versions = report(events)
    print("By version\n", versions.round(4).to_string())
    print("\nRecommended or not\n", summarize(events, "recommended")[["conversion", "profit"]].round(4))
    print("\nBy customer segment\n", summarize(events, "segment")[["conversion", "profit"]].round(4))
    print("\nReturn on AI cost in percent\n",
          summarize(events, ["version", "segment"])["ai_roi_percent"].unstack().round(0))
    for old, new in (("v1.0", "v1.1"), ("v1.1", "v2.0")):
        print("\nProfit per visit, {1} compared with {0}: between {2:+.3f} and {3:+.3f}".format(
            old, new, *profit_difference(events, old, new)))
    for version, part in events.groupby("version"):
        for column in ("region", "age_group"):
            for group, rate in unusual_groups(part, column).items():
                average = part["recommended"].mean()
                print("\nPossible bias in {0}: {1} gets recommendations in {2:.1%} of visits, {3} than the average "
                      "of {4:.1%}".format(version, group, rate, "less" if rate < average else "more", average))
    versions.round(4).to_csv(HERE / "results.csv", lineterminator="\n")


if __name__ == "__main__":
    main()
