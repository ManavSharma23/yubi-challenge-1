"""Macaulay Duration, Modified Duration, Convexity, and DV01 risk metrics."""

from __future__ import annotations

from typing import Dict
import numpy as np


def compute_risk_metrics(
    cash_flows: np.ndarray,
    times: np.ndarray,
    dirty_price: float,
    ytm: float,
    freq: int,
    face_value: float = 100.0,
) -> Dict[str, float]:
    """Compute Macaulay Duration, Modified Duration, Convexity, and DV01."""
    if cash_flows.size == 0 or dirty_price <= 0.0:
        return {
            "macaulay_duration": 0.0,
            "modified_duration": 0.0,
            "convexity": 0.0,
            "dv01": 0.0,
        }

    f = max(freq, 1)
    scaled_cfs = (cash_flows / face_value) * 100.0
    disc = np.power(1.0 + ytm / f, -f * times)
    pvs = scaled_cfs * disc

    mac_dur = float(np.sum(times * pvs) / dirty_price)
    mod_dur = mac_dur / (1.0 + ytm / f)
    convexity = float(
        np.sum(times * (times + 1.0 / f) * scaled_cfs * np.power(1.0 + ytm / f, -f * times - 2.0))
        / dirty_price
    )
    dv01 = mod_dur * dirty_price * 1e-4

    return {
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }
