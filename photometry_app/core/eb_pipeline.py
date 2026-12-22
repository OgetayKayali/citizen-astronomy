"""Local CAst binary survey. Reports are provisional measurements for human review."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .eb_aliases import calibrated_candidate, check_aliases
from .eb_joint import search_joint
from .eb_localization import localize
from .eb_periods import search_eclipses
from .eb_scene import stable_cadences
from .eb_trends import correct_tile, protected_depth
from .tess_pipeline import TilePhotometry, _difference_image_centroid, measure_tess_tile

PIPELINE_VERSION = "cast-tess-eb-v1"


def flag_shared_events(candidates: list[dict], times: np.ndarray) -> None:
    """Hold coincident dips for review, including blends and tile-wide systematics.

    Count each other TIC once, even if both of its eclipses overlap. Demand
    overlap in at least two cycles so one chance conjunction is insufficient.
    """
    masks = []
    for c in candidates:
        period = c["period_days"]
        mask = np.zeros(len(times), dtype=bool)
        for eclipse in (c["primary"], c["secondary"]):
            if eclipse:
                dt = times - eclipse["t0_bjd"]
                mask |= np.abs(dt - period * np.rint(dt / period)) <= eclipse["duration_hours"] / 48
        masks.append(mask)

    for i, c in enumerate(candidates):
        period = c["period_days"]
        dt = times - c["primary"]["t0_bjd"]
        cycles = np.rint(dt / period).astype(int)
        inside = np.abs(dt - period * cycles) <= c["primary"]["duration_hours"] / 48
        windows = [np.flatnonzero(inside & (cycles == n)) for n in np.unique(cycles[inside])]
        windows = [w for w in windows if len(w) >= 2]
        coincident = []
        for j, other in enumerate(candidates):
            if i == j:
                continue
            overlap = sum(np.count_nonzero(masks[j][w]) >= 0.5 * len(w) for w in windows)
            if overlap >= max(2, 0.6 * len(windows)):
                coincident.append(other["tic_id"])
        c["coincident_tics"] = sorted(coincident)
        if coincident:
            c["flags"].append("shared_eclipse_times")
            c["shortlist"] = False


def _local_depth(dt, period, duration, flux):
    """A slow slope can sit below the sector median without a local minimum."""
    depths = []
    for cycle in np.unique(np.rint(dt / period)):
        phase = (dt - cycle * period) / duration
        inside = np.abs(phase) <= 0.5
        left = (phase >= -1.5) & (phase < -0.65)
        right = (phase > 0.65) & (phase <= 1.5)
        if min(inside.sum(), left.sum(), right.sum()) >= 2:
            baseline = min(np.median(flux[left]), np.median(flux[right]))
            depths.append(baseline - np.median(flux[inside]))
    return float(np.median(depths) * 1e6) if len(depths) >= 2 else None


def _source_checks(tile: TilePhotometry, i: int, fit: dict, valid: np.ndarray, tight) -> list[str]:
    """Check each eclipse against the sky position and a wider aperture."""
    t = tile.time[valid]
    wide = tile.wide[i, valid]
    period = fit["period_days"]
    flags = []
    for name in ("primary", "secondary"):
        eclipse = fit[name]
        if eclipse is None:
            continue
        candidate = dict(eclipse, period_days=period, kind="periodic")
        arcsec, significance = _difference_image_centroid(
            t, tile.cleaned, tile.good_idx[valid], candidate, *tile.star_xy[i],
        )
        # The transit routine also returns (0, 0) for an unusable difference image.
        if arcsec == significance == 0:
            flags.append(name + "_centroid_unavailable")
            eclipse["centroid_arcsec"] = eclipse["centroid_sigma"] = None
        else:
            eclipse.update(centroid_arcsec=arcsec, centroid_sigma=significance)
            if arcsec > 12 and significance > 3.5:
                flags.append(name + "_off_target")
            elif arcsec > 12:
                flags.append(name + "_uncertain_position")

        dt = t - eclipse["t0_bjd"]
        distance = np.abs(dt - np.rint(dt / period) * period)
        duration = eclipse["duration_hours"] / 24
        local = _local_depth(dt, period, duration, tight)
        eclipse["local_depth_ppm"] = local
        if local is None or local <= 0:
            flags.append(name + "_local_minimum_unverified")
        inside = (distance <= 0.5 * duration) & np.isfinite(wide)
        outside = (distance > duration) & np.isfinite(wide)
        ratio = None
        if inside.sum() >= 4 and outside.sum() >= 10:
            narrow_depth = np.median(tight[outside]) - np.median(tight[inside])
            wide_depth = np.median(wide[outside]) - np.median(wide[inside])
            if narrow_depth > 0:
                ratio = float(wide_depth / narrow_depth)
        eclipse["wide_to_tight_depth"] = ratio
        if ratio is None or not 0.5 <= ratio <= 1.55:
            flags.append(name + "_aperture_check")
    return flags


def analyse_eb_tile(batch: dict, output: Path, *, source_url=None, session=None,
                    before_write=None, checkpoint=None, frame_workers=None,
                    period_search="box") -> dict:
    """Analyse an expanded TESS survey manifest, writing local evidence for every detection."""
    if period_search not in ("box", "combined", "joint", "vetted"):
        raise ValueError("Expected box, combined, joint or vetted period search")
    tile = measure_tess_tile(
        batch, planet_filters=False, source_url=source_url, session=session,
        before_write=before_write, checkpoint=checkpoint, frame_workers=frame_workers,
    )
    return search_tile(batch, tile, output, checkpoint=checkpoint, legacy=period_search == "box",
                       joint=period_search == "joint", vetted=period_search == "vetted")


def search_tile(batch: dict, tile: TilePhotometry, output: Path | None, *,
                correct_trends=True, checkpoint=None, legacy=False, joint=False, vetted=False) -> dict:
    """Search extracted photometry and optionally refit the underlying pixel data."""
    joint = joint or vetted
    if joint and legacy:
        raise ValueError("Choose one period search")
    original = tile
    if correct_trends:
        if checkpoint:
            checkpoint("Checking trends shared by comparison stars", 74)
        tile = correct_tile(tile, batch["stars"])
    targets = [(i, s) for i, s in enumerate(batch["stars"]) if s.get("own", True)]
    candidates = []
    skipped = []
    diagnostics = {}
    if joint:
        stable = stable_cadences(tile)
    for number, (i, star) in enumerate(targets):
        if checkpoint:
            checkpoint(f"Searching for eclipses ({number + 1}/{len(targets)})",
                       75 + 24 * number // len(targets))
        tic = int(star["tic_id"])
        diag = tile.diagnostics[i]
        y, err = tile.tight[i], tile.error[i]
        good = np.isfinite(tile.time) & np.isfinite(y) & np.isfinite(err) & (err > 0)
        usable = diag["ok"] and good.sum() >= 50 and diag["n_comp"] >= 2
        raw = original.tight[i]
        y, err = y[good], err[good]
        fit = search_eclipses(tile.time[good], y, err, legacy=legacy) if usable else None
        if joint:
            result, scene = search_joint(tile, batch["stars"], i, usable, fit, stable)
            diagnostics[str(tic)] = scene
            if result:
                fit, raw, good, y, err = result
                if fit["photometry"] == "differential":
                    raw = original.tight[i]
            elif fit:
                fit["photometry"] = "differential"
        if not usable and not (joint and scene["curves"]):
            skipped.append(tic)
            continue
        if not fit:
            continue
        flags = _source_checks(tile, i, fit, good, y)
        if joint and scene["unresolved"]:
            flags.append("unresolved_blend")
        if not usable:
            flags.append("no_differential_check")
        if fit.get("at_fit_bound"):
            flags.append("fit_at_bound")
        if fit.get("method") in ("box", "joint"):
            for name in ("primary", "secondary"):
                event = fit[name]
                if not event:
                    continue
                local = protected_depth(tile.time[good], raw[good], y,
                                        event, fit["period_days"])
                event["protected"] = local
                if local:
                    delta = abs(local["depth_ppm"] - local["corrected_depth_ppm"])
                    if delta > max(0.1 * abs(local["depth_ppm"]), 3 * local["change_error_ppm"]):
                        flags.append(name + "_trend_sensitive")
        if star["contam"] > 0.45:
            flags.append("crowded")
        if fit["status"] != "paired":
            flags.append(fit["status"])
        if vetted:
            fit["alias_check"] = check_aliases(tile.time[good], y, fit)
            fit["localization"] = localize(tile, batch["stars"], i, fit, good & stable)
        filename = f"tic_{tic}.npz"
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / filename, time_bjd=tile.time[good], flux=y,
                                raw_flux=raw[good], raw_wide_flux=original.wide[i, good],
                                error=err, wide_flux=tile.wide[i, good], cadence=tile.good_idx[good],
                                exposure_s=tile.exposure[good])
        candidates.append(dict(
            tic_id=tic, ra_deg=star["ra"], dec_deg=star["dec"], tmag=star["tmag"],
            n_comp=diag["n_comp"], evidence=filename if output is not None else None, flags=flags,
            tight_modes=diag.get("tight_modes", 0), wide_modes=diag.get("wide_modes", 0),
            shortlist=not flags, catalog_status="unchecked", **fit,
        ))

    flag_shared_events(candidates, tile.time)
    if vetted:
        for candidate in candidates:
            _apply_vetting(candidate)
    candidates.sort(key=lambda c: (not c["shortlist"], -c["primary"]["snr"], c["tic_id"]))
    return dict(
        engine=PIPELINE_VERSION, id=batch["id"], sector=batch["sector"], camera=batch["camera"],
        period_search="vetted_v4" if vetted else "joint_v3" if joint else "box_v1" if legacy else "box_harmonic_pdm_v2",
        **({"alias_policy": "repeat_v2",
            "aliases_rejected": sum(c["alias_check"]["decision"] == "reject" for c in candidates),
            "neighbor_sources": sum(c["localization"]["status"] == "neighbor" for c in candidates)}
           if vetted else {}),
        **({"scene_diagnostics": diagnostics,
            "unstable_cadences": tile.good_idx[~stable].tolist()} if joint else {}),
        ccd=batch["ccd"], tile_sha256=tile.tile_sha256, n_cadences_good=len(tile.time),
        targets_owned=len(targets), targets_searched=len(targets) - len(skipped),
        trend_correction="reference_modes_v1" if correct_trends else "off",
        corrected_tics=[s["tic_id"] for i, s in targets if tile.diagnostics[i].get("tight_modes")],
        skipped_tics=skipped, candidates=candidates,
        shortlisted=sum(1 for c in candidates if c["shortlist"]),
    )


def _apply_vetting(candidate):
    """Keep rejected hypotheses auditable and never promote an unverified alternate."""
    candidate["joint_shortlist"] = candidate["shortlist"]
    source = candidate["localization"]["status"]
    if source != "target":
        candidate["flags"].append("source_" + source)
    candidate.update(calibrated_candidate(candidate))
