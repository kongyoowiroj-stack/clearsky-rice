import numpy as np
import pandas as pd

from clearsky.confidence import calibrate, confidence_map, shares
from clearsky.fairness import fairness_report


def test_fairness_gap():
    df = pd.DataFrame({"land_type": ["rice"] * 5 + ["urban"] * 5, "core_sam": [5.0] * 5 + [7.0] * 5,
                       "input_core_sam": [10.0] * 10, "ndvi_mae": [0.1] * 10, "has_sar": [True] * 10})
    t, rep = fairness_report(df, "land_type")
    assert abs(rep["gap_deg"] - 2.0) < 1e-9 and rep["worst_group"] == "urban"


def test_confidence_levels():
    P = np.zeros((40, 40), np.float32)
    P[10:30, 10:30] = 0.95
    L = np.ones((6, 40, 40), np.float32)
    z = np.zeros((6, 40, 40), np.float32)
    conf = confidence_map(P, L, z)
    assert conf[0, 0] == 0 and conf[20, 20] == 1                 # outside gate unchanged; dark + no SAR = low
    z[4], z[5] = 1.0, 0.8
    assert confidence_map(P, L, z)[20, 20] == 3                  # same pixel with recent SAR = high
    assert abs(sum(shares(conf).values()) - 1) < 1e-9
    mean, ok = calibrate([(np.array([[1, 2, 3]]), np.array([[9.0, 5.0, 2.0]]))])
    assert ok and mean["low"] == 9.0
