import pandas as pd

from recommender_analysis.analyze import bias_p_value, profit_difference, report, summarize, unusual_groups
from recommender_analysis.make_data import make_events


def test_summary_by_hand():
    events = pd.DataFrame({"version": ["a", "a"], "converted": [True, False], "revenue": [10.0, 0.0],
                           "product_cost": [6.0, 0.0], "inference_cost": [1.0, 1.0], "profit": [3.0, -1.0]})
    row = summarize(events, "version").loc["a"]
    assert row["conversion"] == 0.5 and row["ai_roi_percent"] == 100 and row["overall_roi_percent"] == 25


def test_analysis_finds_the_built_in_bias_and_nothing_else():
    events = make_events()
    new = events[events["version"] == "v2.0"]
    assert list(unusual_groups(new, "region").index) == ["South"]
    assert bias_p_value(new, "region") < 0.001
    assert unusual_groups(events[events["version"] == "v1.0"], "region").empty
    assert set(report(events).index) == {"v1.0", "v1.1", "v2.0"}


def test_profit_interval_knows_when_the_winner_is_not_certain():
    def events(gain):
        return pd.DataFrame({"version": ["a"] * 200 + ["b"] * 200, "profit": [0.0, 2.0] * 100 + [gain, 2.0 + gain] * 100})
    low, high = profit_difference(events(0), "a", "b", rounds=300)
    assert low < 0 < high
    low, high = profit_difference(events(1), "a", "b", rounds=300)
    assert 0 < low < 1 < high
