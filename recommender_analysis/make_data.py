"""Create shop events for three versions of a recommendation model.

The data is invented. The effects below are built in on purpose, so that the
analysis can be checked against the truth.
"""

import numpy as np
import pandas as pd

CONVERSION = {"v1.0": 0.050, "v1.1": 0.062, "v2.0": 0.066}
COST_PER_CALL = {"v1.0": 0.01, "v1.1": 0.03, "v2.0": 0.12}
RECOMMENDED = 0.60
# Version 2.0 shows fewer recommendations in the South: this is the hidden bias
SOUTH_PENALTY = {"v1.0": 0.0, "v1.1": 0.0, "v2.0": 0.12}
PRICE = {"budget": 18.0, "standard": 42.0, "premium": 110.0}


def make_events(count=60000, seed=42):
    rng = np.random.default_rng(seed)
    events = pd.DataFrame({
        "version": rng.choice(list(CONVERSION), count),
        "region": rng.choice(["North", "East", "South", "West"], count),
        "age_group": rng.choice(["18-29", "30-44", "45-59", "60+"], count),
        "segment": rng.choice(list(PRICE), count, p=[0.45, 0.40, 0.15]),
    })
    chance = RECOMMENDED - events["version"].map(SOUTH_PENALTY) * (events["region"] == "South")
    events["recommended"] = rng.random(count) < chance
    # Without a recommendation, people buy a third less often
    buy = events["version"].map(CONVERSION) * np.where(events["recommended"], 1.0, 0.67)
    events["converted"] = rng.random(count) < buy
    price = events["segment"].map(PRICE) * rng.lognormal(0, 0.3, count)
    events["revenue"] = np.where(events["converted"], price, 0.0)
    events["product_cost"] = events["revenue"] * 0.7
    events["inference_cost"] = events["version"].map(COST_PER_CALL)
    events["profit"] = events["revenue"] - events["product_cost"] - events["inference_cost"]
    return events
