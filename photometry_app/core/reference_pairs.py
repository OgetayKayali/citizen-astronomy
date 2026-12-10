"""Rank comparison pairs using only reference-star time series."""
from itertools import combinations

import numpy as np


PAIR_METHODS = {
    "catalog": "Catalog and signal-to-noise",
    "pair_scatter": "Lowest pair scatter",
    "field_scatter": "Closest to field transparency",
}


def rank_reference_pairs(samples, method):
    """Return ordered pairs from training magnitudes aligned by exposure.

    Requiring complete training coverage makes all candidate scores comparable.
    Only the 24 brightest complete candidates are scored in very large fields.
    """
    if method not in ("pair_scatter", "field_scatter"):
        return []
    complete = []
    for source, values in samples.items():
        values = np.asarray(values, dtype=float)
        if len(values) >= 10 and np.isfinite(values).all():
            complete.append((float(np.median(values)), source, values))
    complete.sort(key=lambda entry: entry[:2])
    complete = complete[:24]
    if len(complete) < (4 if method == "field_scatter" else 2):
        return []
    mag = np.stack([v - center for center, _, v in complete])
    scores = []
    for i, j in combinations(range(len(mag)), 2):
        if method == "pair_scatter":
            residual = mag[i] - mag[j]
        else:
            others = np.ones(len(mag), dtype=bool)
            others[[i, j]] = False
            residual = (mag[i]+mag[j])/2 - np.median(mag[others], axis=0)
        score = np.median(np.abs(residual - np.median(residual)))
        pair = tuple(sorted((complete[i][1], complete[j][1])))
        scores.append((score, pair))
    return [pair for _, pair in sorted(scores)]
