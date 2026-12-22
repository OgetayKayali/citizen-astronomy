"""Photometric veto for integer period aliases. No reference ephemeris is used."""
from __future__ import annotations

import numpy as np

from .eb_periods import MAX_PERIOD, MIN_PERIOD, _alternation_sigma
from .eb_trends import _scatter


def _predict(y, bins, offset, block):
    """Fit the local slope within each phase bin using other blocks only."""
    group = np.unique(np.column_stack((block, bins)), axis=0, return_inverse=True)[1].ravel()
    count = np.bincount(bins)[bins] - np.bincount(group)[group]

    def mean(values):
        total = np.bincount(bins, values)[bins] - np.bincount(group, values)[group]
        return total/np.maximum(1, count)

    center, flux = mean(offset), mean(y)
    var = mean(offset**2) - center**2
    cov = mean(offset*y) - center*flux
    slope = np.divide(cov, var, out=np.zeros_like(y), where=(var > .01) & (count >= 4))
    return np.where(count >= 2, flux + slope*(offset-center), np.nan)


def _compare(dt, y, shorter, factor, width, noise):
    # Both folds use exactly the same time bins, omitted cycles and test points.
    longer = shorter * factor
    if np.ptp(dt) < 2.5 * longer:
        return None
    bins = max(16, min(240, len(y)//(factor*5), round(4*shorter/width)))
    phase = dt * bins / shorter
    absolute = np.floor(phase + .5).astype(int)
    block = (absolute + bins//2) // (bins*factor)
    short = _predict(y, absolute % bins, phase-absolute, block)
    long = _predict(y, absolute % (bins*factor), phase-absolute, block)
    ok = np.isfinite(short) & np.isfinite(long)
    if ok.sum() < .7*len(y):
        return None
    # Require coverage during both the deepest events and the baseline.
    deep = y < np.percentile(y, 5)
    if deep.sum() and ok[deep].mean() < .65:
        return None

    def loss(model):
        z = (y[ok] - model[ok])/noise
        return np.sqrt(1 + z*z) - 1

    a, b = loss(short), loss(long)
    groups = np.unique(block[ok], return_inverse=True)[1]
    short_loss = np.bincount(groups, a)
    long_loss = np.bincount(groups, b)
    enough = np.bincount(groups) >= .4*bins*factor
    if enough.sum() < 3:
        return None
    return dict(short_days=float(shorter), long_days=float(longer),
                coverage=float(ok.mean()), cycles=int(enough.sum()),
                long_win_fraction=float((long_loss[enough] < short_loss[enough]).mean()),
                long_gain=float(1 - b.sum()/max(a.sum(), 1e-10)))


def calibrate_alias(check, *, max_win_fraction=.25, min_gain=.20, min_wins=.80):
    """Apply the repeat-evidence policy to a new check or an archived v4 report.

    A lack of evidence for alternating minima is not positive evidence
    for a different orbit. Preserve uncertainty as a review hold.
    """
    decision = check.get("original_decision", check["decision"])
    result = dict(check, original_decision=decision, decision=decision, policy="repeat_v2")
    if decision != "reject":
        return result
    reason = check.get("reason")

    def strong(test):
        return (test["long_gain"] >= min_gain and test["long_win_fraction"] >= min_wins
                and test["cycles"] >= 5)

    if reason in ("ambiguous_repeat", "duplicate_minima"):
        half = check["comparisons"].get("divide_2")
        result["decision"] = "review"
        if (half and check["alternative_days"] is not None
                and abs(check["alternative_days"]/half["short_days"] - 1) <= .01):
            competing = any(test["long_gain"] > .12 and test["long_win_fraction"] >= .75
                            for key, test in check["comparisons"].items() if key.startswith("multiply_"))
            if strong(half) and not competing:
                result["decision"] = "pass"
            elif (half["long_gain"] < 0 and half["long_win_fraction"] <= max_win_fraction
                  and check.get("alternation_sigma") is not None and check["alternation_sigma"] < 3):
                result["decision"] = "reject"
    elif reason == "longer_pattern":
        if not any(strong(test) for key, test in check["comparisons"].items() if key.startswith("multiply_")):
            result["decision"] = "review"
    elif reason in ("unverified_second_minimum", "conflicting_depth_order"):
        result["decision"] = "review"
    return result


def calibrated_candidate(hit, **thresholds):
    """Apply the same policy to stored and live candidates without removing other holds."""
    check = calibrate_alias(hit["alias_check"], **thresholds)
    flags = [f for f in hit["flags"] if f not in ("period_alias", "alias_review", "alias_check_insufficient")]
    status = check.setdefault("original_status", hit["status"])
    if status == "ambiguous_half_period" and status not in flags:
        flags.append(status)
    if (status == "ambiguous_half_period" and check["decision"] == "pass"
            and check["original_decision"] == "reject" and hit["secondary"]):
        status = "paired"
        flags = [f for f in flags if f != "ambiguous_half_period"]
    if check["decision"] != "pass":
        flags.append({"reject": "period_alias", "review": "alias_review",
                      "insufficient": "alias_check_insufficient"}[check["decision"]])
    if check["decision"] == "reject":
        verdict = "rejected_alias"
    elif hit["localization"]["status"] == "neighbor":
        verdict = "rejected_neighbor"
    else:
        verdict = "review" if flags else "shortlisted"
    return dict(hit, alias_check=check, status=status, flags=flags, shortlist=not flags, verdict=verdict)


def check_aliases(time, flux, fit):
    """Reject unsupported multiples and repeats with a stronger alternating pattern.

    A rejection suppresses the reported period. A competing period is diagnostic
    and must be independently fitted before use as an orbital ephemeris.
    """
    p = fit["period_days"]
    first, second = fit["primary"], fit["secondary"]
    result = dict(decision="insufficient", reason="coverage", alternative_days=None, comparisons={})

    def reject(reason, alternative):
        result.update(decision="reject", reason=reason, alternative_days=float(alternative))
        return result

    if not second:
        if fit["status"] == "ambiguous_half_period" and fit.get("alternate_period_days"):
            return reject("ambiguous_repeat", fit["alternate_period_days"])
        result["reason"] = "single_train"
        return result
    ok = np.isfinite(time) & np.isfinite(flux)
    t, y = time[ok], flux[ok].astype(float)
    if len(t) < 80 or np.ptp(y) <= 0:
        return result
    dt = t - first["t0_bjd"]
    width = min(first["duration_hours"], second["duration_hours"]) / 24
    noise = max(1e-6, 2*_scatter(np.diff(y)), .1*np.ptp(np.percentile(y, [1, 99])))
    near_half = abs(fit["secondary_phase"]-.5) * p <= max(.2*width, np.median(np.diff(t)))
    alternation = _alternation_sigma(t, y, fit) if near_half else None
    result["alternation_sigma"] = alternation
    tests = result["comparisons"]
    for factor in (2, 3):
        for key, short in ((f"divide_{factor}", p/factor), (f"multiply_{factor}", p)):
            if short < MIN_PERIOD or short*factor > MAX_PERIOD + 1e-8:
                continue
            comparison = _compare(dt, y, short, factor, width, noise)
            if comparison:
                tests[key] = comparison

    if fit["status"] == "ambiguous_half_period":
        return reject("ambiguous_repeat", fit.get("alternate_period_days", p/2))
    for factor in (2, 3):
        longer = tests.get(f"multiply_{factor}")
        if longer and longer["long_gain"] > .12 and longer["long_win_fraction"] >= .75:
            return reject("longer_pattern", p*factor)
    half = tests.get("divide_2")
    if near_half and half:
        if half["long_gain"] < .04 and (alternation is None or alternation < 3):
            return reject("duplicate_minima", p/2)
        # A difference in fitted peak depths can come from unequal fitted
        # widths. Require the ordering to survive independent flank estimates.
        a, b = first.get("protected"), second.get("protected")
        if a and b and min(a["events"], b["events"]) >= 3 and all(
                a[k] <= b[k] for k in ("depth_ppm", "corrected_depth_ppm")):
            return reject("conflicting_depth_order", p/2)
    if (tests.get("multiply_2") and second.get("local_depth_ppm") is not None
            and second["local_depth_ppm"] <= 0 and second["depth_ppm"] < .05*first["depth_ppm"]):
        return reject("unverified_second_minimum", 2*p)
    third = tests.get("divide_3")
    phase3 = fit["secondary_phase"] * 3
    if third and third["long_gain"] < .02 and abs(phase3 - round(phase3)) < .05:
        return reject("tripled_repeat", p/3)
    if tests:
        result.update(decision="pass", reason=None)
    return result
