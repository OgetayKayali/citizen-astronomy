"""Fit a single known transit. Times are BJD_TDB, exposures are seconds."""
from __future__ import annotations

import batman
import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar


def _model(params, times, seconds, limb):
    orbit = batman.TransitParams()
    orbit.t0, orbit.per, orbit.rp = 0., params["period_days"], params["rp_over_rs"]
    orbit.a, orbit.inc = params["sma_over_rs"], params["inclination"]
    orbit.ecc, orbit.w = params["eccentricity"], params["periastron"]
    orbit.limb_dark, orbit.u = "quadratic", limb
    # Midpoint quadrature for each exposure, including mixed exposure lengths.
    count = 11
    offsets = (np.arange(count) + .5) / count - .5
    samples = times[:, None] + (seconds[:, None] / 86400) * offsets
    model = batman.TransitModel(orbit, samples.ravel())

    def evaluate(center, radius):
        orbit.t0, orbit.rp = center, radius
        return model.light_curve(orbit).reshape(-1, count).mean(axis=1)
    return evaluate


def fit_transit(t, flux, error, seconds, airmass, params, limb, check_cancel=lambda: None):
    """Return the predicted event and only publish a fit supported by both edges."""
    period, epoch = params["period_days"], params["t0_bjd_tdb"]
    duration = params["duration_hours"] / 24
    if not (period > duration > 0 and 0 < params["rp_over_rs"] < .99 and params["sma_over_rs"] > 1
            and 0 < params["inclination"] < 180 and 0 <= params["eccentricity"] < 1):
        raise ValueError("The published orbit does not contain a usable transit shape.")
    cycle = round((np.median(t) - epoch) / period)
    predicted = float(epoch + cycle * period)
    x = t - predicted
    rp = params["rp_over_rs"]
    model = _model(params, x, seconds, limb)
    expected = model(0, rp)
    grid = np.linspace(x.min(), x.max(), 520)
    smooth = _model(params, grid, np.full_like(grid, np.median(seconds)), limb)
    # Normalize the ensemble flux for numerical conditioning. Solve the true
    # baseline jointly with the transit at every step, including in the profiles.
    scale = np.median(flux)
    y, sigma = flux / scale, error / scale
    design = np.ones((len(t), 1))
    baseline_name = "constant"
    if np.isfinite(airmass).all() and np.ptp(airmass) > 0.01:
        design = np.column_stack((design, airmass - np.mean(airmass)))
        baseline_name = "airmass"

    def baseline(shape):
        weighted = design * (shape / sigma)[:, None]
        coefficients = np.linalg.lstsq(weighted, y / sigma, rcond=None)[0]
        return design @ coefficients

    def residual(p):
        check_cancel()
        shape = model(*p)
        return (y - shape * baseline(shape)) / sigma

    no_transit = np.ones(len(t))
    flat = baseline(no_transit)
    if not np.isfinite(flat).all() or np.any(flat <= 0):
        raise ValueError("The comparison-star brightness varies too much to normalize these images.")
    expected_sigma = None
    if params.get("t0_unc") is not None and params.get("period_unc") is not None:
        expected_sigma = float(np.hypot(params["t0_unc"], cycle * params["period_unc"]) * 1440)
    result = dict(predicted_bjd=predicted, cycle=int(cycle), predicted_unc_min=expected_sigma,
                  phase=(x / period).tolist(), grid_phase=(grid / period).tolist(),
                  expected=expected.tolist(), expected_line=smooth(0, rp).tolist(), baseline=baseline_name,
                  normalized=(y / flat).tolist(), uncertainty=(sigma / flat).tolist(),
                  trend=(scale * flat).tolist(), fitted=False)

    def incomplete(message):
        return dict(result, message=message)

    if np.min(x) > duration / 2 or np.max(x) < -duration / 2:
        return incomplete("The predicted transit fell outside these images.")
    if expected_sigma is not None and expected_sigma / 1440 > period / 4:
        return incomplete("The published timing is too uncertain to identify the orbit.")
    if len(t) < 12 or sum(expected < 0.9999) < 4:
        return incomplete("Too few measurements cover the predicted dip.")
    if sum(x < -duration / 2) < 2 or sum(x > duration / 2) < 2:
        return incomplete("Partial coverage. More images before and after the dip are needed to measure it.")
    bound = min(duration * .6, period / 4)
    lower, upper = [-bound, .0001], [bound, min(.99, max(.3, 3 * rp))]
    fits = [least_squares(residual, [shift, rp], bounds=(lower, upper), x_scale=[duration, rp])
            for shift in (-.35 * bound, 0., .35 * bound)]
    best = min(fits, key=lambda f: f.cost)
    center, radius = best.x
    chi2 = 2 * best.cost
    null_chi2 = np.sum(((y - flat) / sigma) ** 2)
    noise_scale = max(1., chi2 / max(1, len(t) - design.shape[1] - 2))
    if not best.success or (null_chi2 - chi2) / noise_scale < 10 + 2 * np.log(len(t)):
        return incomplete("These images do not show a clear transit above the measurement noise.")
    shape = model(center, radius)
    trend = baseline(shape)
    if np.any(trend <= 0):
        return incomplete("The comparison-star brightness is too unstable for a reliable fit.")
    # A gap across ingress or egress can leave the time driven by a fixed geometry.
    shape_depth = 1 - shape.min()
    on_edge = (shape < 1 - .05 * shape_depth) & (shape > 1 - .95 * shape_depth)
    if not np.any(on_edge & (x < center)) or not np.any(on_edge & (x > center)):
        return incomplete("The images missed one or both edges of the dip, so its time is uncertain.")

    def interval(index):
        other = 1 - index
        def profile(value):
            def objective(free):
                trial = best.x.copy()
                trial[index], trial[other] = value, free
                return np.sum(residual(trial) ** 2)
            # Stay on the local timing minimum when profiling the radius.
            opt = minimize_scalar(objective, bounds=(lower[other], upper[other]), method="bounded",
                                  options={"xatol": 1e-9})
            return min(opt.fun, objective(best.x[other])) - chi2 - noise_scale
        ends = []
        for limit in (lower[index], upper[index]):
            origin = best.x[index]
            if profile(limit) <= 0 or profile(origin) >= 0:
                return None
            ends.append(float(abs(brentq(profile, min(origin, limit), max(origin, limit)) - origin)))
        return ends

    timing_errors, radius_errors = interval(0), interval(1)
    if timing_errors is None or radius_errors is None:
        return incomplete("The measurements leave the timing or depth uncertain.")
    normalized = y / trend
    residuals = normalized - shape
    autocorr = None
    if np.std(residuals[:-1]) > 0 and np.std(residuals[1:]) > 0:
        autocorr = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])
    depth = float(1 - _model(params, np.array([center]), np.zeros(1), limb)(center, radius)[0])
    message = "Transit measured."
    if autocorr is not None and abs(autocorr) > max(.3, 3/np.sqrt(len(t))):
        message += " Nearby measurements move together, so the quoted uncertainties may be too small."
    return dict(result, fitted=True, message=message, normalized=normalized.tolist(),
                uncertainty=(sigma / trend).tolist(), trend=(scale * trend).tolist(),
                fitted_line=smooth(center, radius).tolist(), model=shape.tolist(), residuals=residuals.tolist(),
                mid_bjd=float(predicted + center), mid_errors_days=timing_errors, radius=float(radius),
                radius_errors=radius_errors, depth=depth, oc_min=float(center * 1440),
                scatter_ppt=float(np.std(residuals) * 1000), autocorrelation=autocorr)
