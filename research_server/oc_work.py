"""Variable-Star O-C Survey manifests and science v5 report validation (stdlib only)."""
from __future__ import annotations

import json
import math
import re
from uuid import UUID

OC_ENGINE = "cast-oc-survey-v1"
OC_FOLLOWUP = "cast-oc-followup-v1"
OC_ENGINES = (OC_ENGINE, OC_FOLLOWUP)
OC_VERSION = 5
OC_HARDWARE = "CPU"
MAX_REPORT_BYTES = 900_000

OC_SURVEY_BATCH = re.compile(r"^oc_([a-z0-9]{2,16})_([0-9]{8})_b([0-9]{4,6})$")
OC_FUP_BATCH = re.compile(r"^ocfup_([a-z0-9]{2,16})_([0-9a-f]{32})$")
OC_TARGET_ID = re.compile(r"^[A-Za-z0-9_ .+-]{1,48}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")

OC_SURVEYS = ("aavso", "tess", "ztf", "asassn", "gaia", "ocgate", "exoclock", "mixed")
OC_VAR_CLASSES = (
    "EA", "EB", "EW", "HWVIR", "RRAB", "RRC", "HADS", "DSCT",
    "SXPHE", "DCEP", "MIRA", "SR", "CV", "EXOPLANET", "OTHER",
)
OC_EXTREMUM_KINDS = ("minimum", "maximum", "both")
OC_METHODS = (
    "legacy_quadratic",
    "kwee_van_woerden",
    "adaptive_poly",
    "mikulasek",
    "template_phase_shift",
    "asymmetric_pulsator",
    "hybrid_cast_v2",
)
OC_MODELS = (
    "linear",
    "quadratic",
    "cubic",
    "ltte_circular",
    "ltte_keplerian",
    "quadratic_plus_ltte",
    "apsidal_motion",
    "piecewise_jump",
)
OC_FLAGS = frozenset({
    "insufficient_cycle_coverage",
    "jitter_dominated",
    "loso_unstable",
    "single_point_leverage",
    "cycle_ambiguity",
    "high_red_noise",
    "method_disagreement",
    "sparse_baseline",
    "likely_applegate_vs_ltte",
    "apsidal_confirmed",
    "control_alert",
    "blazhko_or_spot_bias",
    "partial_phase_coverage",
})
BLOCKING_FLAGS = frozenset({
    "single_point_leverage",
    "cycle_ambiguity",
    "loso_unstable",
    "control_alert",
    "sparse_baseline",
})

OC_SCIENCE_KEYS = (
    "version",
    "engine",
    "assignment",
    "id",
    "survey",
    "data_sha256",
    "targets_owned",
    "targets_measured",
    "skipped_targets",
    "control_false_alarms",
    "candidates",
)
OC_CANDIDATE_KEYS = (
    "target_id",
    "n_extrema",
    "baseline_days",
    "time_basis",
    "method",
    "best_model",
    "delta_bic",
    "reduced_chi2",
    "jitter_days",
    "oc_rms_days",
    "max_abs_oc_days",
    "p_dot_s_per_yr",
    "p_dot_err_s_per_yr",
    "ltte_period_days",
    "ltte_amp_days",
    "ltte_ecc",
    "timings",
    "flags",
    "shortlist",
)
OC_GP_VERDICTS = (
    "COHERENT_OVER_GP",
    "AMBIGUOUS_LONG_PERIOD",
    "STOCHASTIC_DOMINATED",
    "LINEAR_CLEAN",
)
OC_DIAGNOSTIC_KEYS = (
    "gp_verdict",
    "delta_bic_over_gp",
    "gp_tau_yr",
    "gp_sigma_red_s",
    "band_offset_flagged",
    "eddington_plakidis_eps_s",
    "tdv_slope_s_yr",
    "tdv_snr",
    "mira_is_double_peaked",
    "mira_n_swaps",
    "mira_period_change_d_yr",
)
OC_FOLLOWUP_KEYS = (
    "target_id",
    "supported",
    "observed_oc_days",
    "predicted_oc_days",
    "z_score",
    "n_new_extrema",
)


def _finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid numeric value")
    return float(value)


def _number(value, low: float, high: float) -> float:
    val = _finite_number(value)
    if not low <= val <= high:
        raise ValueError("Numeric value out of range")
    return val


def _opt_number(value, low: float, high: float) -> float | None:
    if value is None:
        return None
    return _number(value, low, high)


def _whole(value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid integer value")
    return value


def _fields(obj, expected, label: str = "O-C payload") -> None:
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"Unexpected {label} fields")


def _target_id(value) -> str:
    if not isinstance(value, str) or not OC_TARGET_ID.fullmatch(value) or not value.strip():
        raise ValueError("Invalid O-C target identifier")
    return value


def is_oc_manifest(unit) -> bool:
    if not isinstance(unit, dict):
        return False
    if unit.get("kind") == "oc_followup":
        return True
    bid = unit.get("id")
    return isinstance(bid, str) and bool(OC_SURVEY_BATCH.fullmatch(bid) or OC_FUP_BATCH.fullmatch(bid))


def is_oc_followup(unit) -> bool:
    return isinstance(unit, dict) and unit.get("kind") == "oc_followup"


def _expand_targets(raw_targets, *, min_targets: int = 1, max_targets: int = 200) -> list[dict]:
    if not isinstance(raw_targets, list) or not min_targets <= len(raw_targets) <= max_targets:
        raise ValueError(f"Expected {min_targets} to {max_targets} O-C targets")
    seen: set[str] = set()
    out: list[dict] = []
    for row in raw_targets:
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError("Invalid compact O-C target tuple")
        tid_raw, ra, dec, t0_bjd, period_days, var_class, extremum_kind, own = row
        tid = _target_id(tid_raw)
        if tid in seen:
            raise ValueError("Duplicate target_id in O-C manifest")
        seen.add(tid)
        if not isinstance(var_class, str) or var_class not in OC_VAR_CLASSES:
            raise ValueError("Invalid O-C variable class")
        if not isinstance(extremum_kind, str) or extremum_kind not in OC_EXTREMUM_KINDS:
            raise ValueError("Invalid O-C extremum kind")
        own_i = _whole(own, 0, 1)
        out.append(dict(
            target_id=tid,
            ra_deg=_number(ra, 0.0, 360.0),
            dec_deg=_number(dec, -90.0, 90.0),
            t0_bjd=_number(t0_bjd, 2400000.0, 2500000.0),
            period_days=_number(period_days, 0.01, 3000.0),
            var_class=var_class,
            extremum_kind=extremum_kind,
            own=bool(own_i),
        ))
    if not any(t["own"] for t in out):
        raise ValueError("O-C unit must own at least one target")
    return out


def expand_oc(unit: dict) -> dict:
    """Validate and expand a compact O-C survey or follow-up manifest."""
    if not isinstance(unit, dict):
        raise ValueError("Invalid O-C batch")
    if is_oc_followup(unit):
        return expand_oc_followup(unit)
    _fields(unit, ("id", "survey", "window_start_jd", "window_end_jd", "targets"), "O-C batch")
    bid = unit["id"]
    if not isinstance(bid, str) or not OC_SURVEY_BATCH.fullmatch(bid):
        raise ValueError("Invalid O-C survey batch identifier")
    survey = unit["survey"]
    if not isinstance(survey, str) or survey not in OC_SURVEYS:
        raise ValueError("Invalid O-C survey source")
    win_start = _number(unit["window_start_jd"], 2400000.0, 2500000.0)
    win_end = _number(unit["window_end_jd"], 2400000.0, 2500000.0)
    if not win_end > win_start:
        raise ValueError("O-C window_end_jd must exceed window_start_jd")
    targets = _expand_targets(unit["targets"], min_targets=1, max_targets=200)
    return dict(
        id=bid,
        survey=survey,
        window_start_jd=win_start,
        window_end_jd=win_end,
        targets=targets,
    )


def expand_oc_followup(unit: dict) -> dict:
    """Validate and expand a compact O-C follow-up manifest."""
    required = (
        "id", "kind", "survey", "target_id", "ra", "dec", "t0_bjd", "period_days",
        "var_class", "extremum_kind", "prediction", "window_start_jd", "window_end_jd", "targets",
    )
    if not isinstance(unit, dict) or set(unit) != set(required) or unit.get("kind") != "oc_followup":
        raise ValueError("Invalid O-C follow-up unit")
    bid = unit["id"]
    if not isinstance(bid, str) or not OC_FUP_BATCH.fullmatch(bid):
        raise ValueError("Invalid O-C follow-up batch identifier")
    survey = unit["survey"]
    if not isinstance(survey, str) or survey not in OC_SURVEYS:
        raise ValueError("Invalid O-C follow-up survey source")
    tid = _target_id(unit["target_id"])
    ra = _number(unit["ra"], 0.0, 360.0)
    dec = _number(unit["dec"], -90.0, 90.0)
    t0_bjd = _number(unit["t0_bjd"], 2400000.0, 2500000.0)
    period_days = _number(unit["period_days"], 0.01, 3000.0)
    var_class = unit["var_class"]
    if not isinstance(var_class, str) or var_class not in OC_VAR_CLASSES:
        raise ValueError("Invalid O-C follow-up variable class")
    extremum_kind = unit["extremum_kind"]
    if not isinstance(extremum_kind, str) or extremum_kind not in OC_EXTREMUM_KINDS:
        raise ValueError("Invalid O-C follow-up extremum kind")
    win_start = _number(unit["window_start_jd"], 2400000.0, 2500000.0)
    win_end = _number(unit["window_end_jd"], 2400000.0, 2500000.0)
    if not win_end > win_start:
        raise ValueError("O-C follow-up window_end_jd must exceed window_start_jd")
    pred = unit["prediction"]
    if not isinstance(pred, list) or len(pred) != 5:
        raise ValueError("Invalid O-C follow-up prediction tuple")
    model_type, rate_or_amp, period3_days, expected_oc_days, oc_err_days = pred
    if not isinstance(model_type, str) or model_type not in OC_MODELS:
        raise ValueError("Invalid O-C prediction model type")
    prediction = dict(
        model_type=model_type,
        rate_or_amp=_number(rate_or_amp, -1e6, 1e6),
        period3_days=_number(period3_days, 0.0, 1e6),
        expected_oc_days=_number(expected_oc_days, -500.0, 500.0),
        oc_err_days=_number(oc_err_days, 0.0, 500.0),
    )
    targets = _expand_targets(unit["targets"], min_targets=1, max_targets=200)
    if not any(t["target_id"] == tid and t["own"] for t in targets):
        raise ValueError("Follow-up target_id must appear as an owned target in targets")
    return dict(
        id=bid,
        kind="oc_followup",
        survey=survey,
        target_id=tid,
        ra=ra,
        dec=dec,
        t0_bjd=t0_bjd,
        period_days=period_days,
        var_class=var_class,
        extremum_kind=extremum_kind,
        prediction=prediction,
        window_start_jd=win_start,
        window_end_jd=win_end,
        targets=targets,
    )


def compact_oc(batch: dict) -> dict:
    """Convert an expanded or compact O-C survey batch into validated compact wire form."""
    if not isinstance(batch, dict):
        raise ValueError("Invalid O-C batch")
    if is_oc_followup(batch):
        raise ValueError("O-C follow-up batches are created automatically by the server")
    targets_in = batch.get("targets")
    if not isinstance(targets_in, list):
        raise ValueError("Invalid O-C targets array")
    targets_compact = []
    for t in targets_in:
        if isinstance(t, list):
            targets_compact.append(list(t))
        elif isinstance(t, dict):
            try:
                ra = t["ra_deg"] if "ra_deg" in t else t["ra"]
                dec = t["dec_deg"] if "dec_deg" in t else t["dec"]
                own = t.get("own", True)
                if isinstance(own, bool):
                    own_val = int(own)
                else:
                    own_val = _whole(own, 0, 1)
                targets_compact.append([
                    str(t["target_id"]),
                    _finite_number(ra),
                    _finite_number(dec),
                    _finite_number(t["t0_bjd"]),
                    _finite_number(t["period_days"]),
                    str(t["var_class"]),
                    str(t["extremum_kind"]),
                    own_val,
                ])
            except KeyError as exc:
                raise ValueError(f"Missing target field {exc}") from None
        else:
            raise ValueError("Invalid O-C target entry")
    try:
        unit = dict(
            id=batch["id"],
            survey=batch["survey"],
            window_start_jd=_finite_number(batch["window_start_jd"]),
            window_end_jd=_finite_number(batch["window_end_jd"]),
            targets=targets_compact,
        )
    except KeyError as exc:
        raise ValueError(f"Missing O-C batch field {exc}") from None
    expand_oc(unit)
    return unit


def _oc_summary(science: dict, catalog: dict[str, dict]) -> dict:
    sample = []
    for cand in science["candidates"]:
        if cand["shortlist"]:
            target = catalog[cand["target_id"]]
            sample.append([
                target["ra_deg"],
                target["dec_deg"],
                cand["delta_bic"],
                cand["max_abs_oc_days"],
            ])
    return dict(
        tracks=len(science["candidates"]),
        unmatched=len(sample),
        coverage=science["targets_measured"],
        shuffled=science["control_false_alarms"],
        sample=sample[:10],
    )


def oc_report(result: dict, unit: dict, assignment, *, followup: bool | None = None) -> dict:
    """Build and strictly validate a science v5 O-C wire report from local worker output."""
    if not isinstance(result, dict) or not isinstance(unit, dict) or assignment is None:
        raise ValueError("Missing O-C result or lease")
    is_fup = is_oc_followup(unit) if followup is None else bool(followup)
    batch = expand_oc(unit)
    catalog = {t["target_id"]: t for t in batch["targets"]}
    owned_count = sum(1 for t in batch["targets"] if t["own"])
    engine = OC_FOLLOWUP if is_fup else OC_ENGINE

    candidates_out = []
    for raw in sorted(result.get("candidates", []), key=lambda c: str(c.get("target_id", ""))):
        flags = sorted(set(raw.get("flags", [])))
        best_model = raw["best_model"]
        delta_bic = _finite_number(raw["delta_bic"])
        shortlist = bool(
            best_model != "linear"
            and delta_bic >= 10.0
            and not (set(flags) & BLOCKING_FLAGS)
        )
        timings = [
            [int(pt[0]), _finite_number(pt[1]), _finite_number(pt[2]), _finite_number(pt[3])]
            for pt in raw.get("timings", [])
        ]
        cand_entry = dict(
            target_id=str(raw["target_id"]),
            n_extrema=int(raw["n_extrema"]),
            baseline_days=_finite_number(raw["baseline_days"]),
            time_basis=str(raw["time_basis"]),
            method=str(raw["method"]),
            best_model=str(best_model),
            delta_bic=delta_bic,
            reduced_chi2=_finite_number(raw["reduced_chi2"]),
            jitter_days=_finite_number(raw["jitter_days"]),
            oc_rms_days=_finite_number(raw["oc_rms_days"]),
            max_abs_oc_days=_finite_number(raw["max_abs_oc_days"]),
            p_dot_s_per_yr=None if raw.get("p_dot_s_per_yr") is None else _finite_number(raw["p_dot_s_per_yr"]),
            p_dot_err_s_per_yr=None if raw.get("p_dot_err_s_per_yr") is None else _finite_number(raw["p_dot_err_s_per_yr"]),
            ltte_period_days=None if raw.get("ltte_period_days") is None else _finite_number(raw["ltte_period_days"]),
            ltte_amp_days=None if raw.get("ltte_amp_days") is None else _finite_number(raw["ltte_amp_days"]),
            ltte_ecc=None if raw.get("ltte_ecc") is None else _finite_number(raw["ltte_ecc"]),
            timings=timings,
            flags=flags,
            shortlist=shortlist,
        )
        if "diagnostics" in raw and raw["diagnostics"] is not None:
            if not isinstance(raw["diagnostics"], dict):
                raise ValueError("Invalid O-C candidate diagnostics")
            cand_entry["diagnostics"] = dict(raw["diagnostics"])
        candidates_out.append(cand_entry)

    science = dict(
        version=OC_VERSION,
        engine=engine,
        assignment=str(UUID(str(assignment))),
        id=batch["id"],
        survey=batch["survey"],
        data_sha256=str(result["data_sha256"]),
        targets_owned=int(result.get("targets_owned", owned_count)),
        targets_measured=int(result["targets_measured"]),
        skipped_targets=sorted(str(t) for t in result.get("skipped_targets", [])),
        control_false_alarms=int(result.get("control_false_alarms", 0)),
        candidates=candidates_out,
    )
    report = dict(science=science, **_oc_summary(science, catalog))
    if is_fup:
        fup = result.get("followup")
        if not isinstance(fup, dict):
            raise ValueError("Missing O-C follow-up result")
        report["followup"] = dict(
            target_id=str(fup["target_id"]),
            supported=bool(fup["supported"]),
            observed_oc_days=_finite_number(fup["observed_oc_days"]),
            predicted_oc_days=_finite_number(fup["predicted_oc_days"]),
            z_score=_finite_number(fup["z_score"]),
            n_new_extrema=int(fup["n_new_extrema"]),
        )
    return validate_oc_report(report, unit, assignment, followup=is_fup)


def _check_oc_diagnostics(diag: dict) -> None:
    if not isinstance(diag, dict):
        raise ValueError("Invalid O-C candidate diagnostics")
    if "tracks" in diag:
        raise ValueError("O-C candidate diagnostics must not contain a 'tracks' key")
    if not set(diag).issubset(OC_DIAGNOSTIC_KEYS):
        raise ValueError("Unexpected O-C candidate diagnostics fields")
    if "gp_verdict" in diag and diag["gp_verdict"] is not None:
        if not isinstance(diag["gp_verdict"], str) or diag["gp_verdict"] not in OC_GP_VERDICTS:
            raise ValueError("Invalid O-C gp_verdict")
    if "delta_bic_over_gp" in diag:
        _opt_number(diag["delta_bic_over_gp"], -1e6, 1e9)
    if "gp_tau_yr" in diag:
        _opt_number(diag["gp_tau_yr"], 0.0, 1e5)
    if "gp_sigma_red_s" in diag:
        _opt_number(diag["gp_sigma_red_s"], 0.0, 1e9)
    if "band_offset_flagged" in diag and diag["band_offset_flagged"] is not None:
        if type(diag["band_offset_flagged"]) is not bool:
            raise ValueError("Invalid O-C band_offset_flagged")
    if "eddington_plakidis_eps_s" in diag:
        _opt_number(diag["eddington_plakidis_eps_s"], 0.0, 1e9)
    if "tdv_slope_s_yr" in diag:
        _opt_number(diag["tdv_slope_s_yr"], -1e9, 1e9)
    if "tdv_snr" in diag:
        _opt_number(diag["tdv_snr"], 0.0, 1e6)
    if "mira_is_double_peaked" in diag and diag["mira_is_double_peaked"] is not None:
        if type(diag["mira_is_double_peaked"]) is not bool:
            raise ValueError("Invalid O-C mira_is_double_peaked")
    if "mira_n_swaps" in diag and diag["mira_n_swaps"] is not None:
        _whole(diag["mira_n_swaps"], 0, 10_000)
    if "mira_period_change_d_yr" in diag:
        _opt_number(diag["mira_period_change_d_yr"], -1e5, 1e5)


def _check_oc_candidate(cand: dict, available: set[str]) -> None:
    if not isinstance(cand, dict):
        raise ValueError("Unexpected O-C candidate fields")
    keys = set(cand)
    req = set(OC_CANDIDATE_KEYS)
    if not req.issubset(keys) or not (keys - req).issubset({"diagnostics"}):
        raise ValueError("Unexpected O-C candidate fields")
    if "diagnostics" in cand:
        _check_oc_diagnostics(cand["diagnostics"])
    tid = _target_id(cand["target_id"])
    if tid not in available:
        raise ValueError("Repeated, skipped, or unowned O-C target_id")
    available.remove(tid)

    _whole(cand["n_extrema"], 3, 1_000_000)
    _number(cand["baseline_days"], 0.0, 200_000.0)
    if cand["time_basis"] != "BJD TDB":
        raise ValueError("O-C timings must use time_basis 'BJD TDB'")
    if not isinstance(cand["method"], str) or cand["method"] not in OC_METHODS:
        raise ValueError("Invalid O-C timing method")
    best_model = cand["best_model"]
    if not isinstance(best_model, str) or best_model not in OC_MODELS:
        raise ValueError("Invalid O-C best_model")

    delta_bic = _number(cand["delta_bic"], -1e6, 1e9)
    _number(cand["reduced_chi2"], 0.0, 1e6)
    _number(cand["jitter_days"], 0.0, 10.0)
    _number(cand["oc_rms_days"], 0.0, 500.0)
    _number(cand["max_abs_oc_days"], 0.0, 500.0)

    _opt_number(cand["p_dot_s_per_yr"], -1e9, 1e9)
    _opt_number(cand["p_dot_err_s_per_yr"], 0.0, 1e9)
    _opt_number(cand["ltte_period_days"], 0.0, 1e6)
    _opt_number(cand["ltte_amp_days"], 0.0, 500.0)
    ecc = cand["ltte_ecc"]
    if ecc is not None:
        ecc_val = _finite_number(ecc)
        if not 0.0 <= ecc_val < 1.0:
            raise ValueError("Invalid O-C LTTE eccentricity")

    timings = cand["timings"]
    if not isinstance(timings, list) or len(timings) > 256:
        raise ValueError("Invalid O-C timings array")
    for pt in timings:
        if not isinstance(pt, list) or len(pt) != 4:
            raise ValueError("Invalid O-C timing entry")
        _whole(pt[0], -10_000_000, 10_000_000)
        _number(pt[1], 2400000.0, 2500000.0)
        _number(pt[2], 0.0, 500.0)
        _number(pt[3], -500.0, 500.0)

    flags = cand["flags"]
    if (not isinstance(flags, list)
            or any(not isinstance(f, str) or f not in OC_FLAGS for f in flags)
            or flags != sorted(set(flags))):
        raise ValueError("Invalid O-C flags")

    if type(cand["shortlist"]) is not bool:
        raise ValueError("Invalid O-C shortlist flag")
    expected_shortlist = (
        best_model != "linear"
        and delta_bic >= 10.0
        and not (set(flags) & BLOCKING_FLAGS)
    )
    if cand["shortlist"] is not expected_shortlist:
        raise ValueError("Inconsistent O-C shortlist flag")


def validate_oc_report(data: dict, unit: dict, assignment, *, followup: bool | None = None) -> dict:
    """Bind an untrusted science v5 O-C payload to its lease and verify every invariant."""
    if not isinstance(unit, dict) or assignment is None:
        raise ValueError("Missing O-C survey lease")
    is_fup = is_oc_followup(unit) if followup is None else bool(followup)
    if is_fup != is_oc_followup(unit):
        raise ValueError("O-C follow-up manifest mismatch")
    batch = expand_oc(unit)
    try:
        expected_assignment = str(UUID(str(assignment)))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid O-C assignment UUID") from None

    expected_top = {"tracks", "unmatched", "coverage", "shuffled", "sample", "science"}
    if is_fup:
        expected_top.add("followup")
    _fields(data, expected_top, "O-C report")

    s = data["science"]
    if isinstance(s, dict) and "tracks" in s:
        raise ValueError("O-C science payload must not contain a 'tracks' key")
    _fields(s, OC_SCIENCE_KEYS, "O-C science")

    expected_engine = OC_FOLLOWUP if is_fup else OC_ENGINE
    _whole(s["version"], OC_VERSION, OC_VERSION)
    if (s["engine"] != expected_engine
            or not isinstance(s["assignment"], str)
            or s["assignment"] != expected_assignment
            or s["id"] != batch["id"]
            or s["survey"] != batch["survey"]
            or not isinstance(s["data_sha256"], str)
            or not SHA256.fullmatch(s["data_sha256"])):
        raise ValueError("Wrong O-C assignment, engine, batch, or photometry digest")

    catalog = {t["target_id"]: t for t in batch["targets"]}
    owned = {tid for tid, t in catalog.items() if t["own"]}
    available = set(owned)

    _whole(s["targets_owned"], len(owned), len(owned))
    measured = _whole(s["targets_measured"], 0, len(owned))
    skipped = s["skipped_targets"]
    if not isinstance(skipped, list) or len(skipped) != len(owned) - measured:
        raise ValueError("Inconsistent O-C target coverage")
    for tid in skipped:
        if not isinstance(tid, str) or tid not in available:
            raise ValueError("Invalid, duplicate, or unowned skipped O-C target")
        available.remove(tid)

    _whole(s["control_false_alarms"], 0, 500)

    cands = s["candidates"]
    if not isinstance(cands, list) or len(cands) > measured:
        raise ValueError("Invalid O-C candidate list")
    for cand in cands:
        _check_oc_candidate(cand, available)

    if is_fup:
        fup = data["followup"]
        _fields(fup, OC_FOLLOWUP_KEYS, "O-C follow-up")
        if fup["target_id"] != batch["target_id"]:
            raise ValueError("O-C follow-up target_id mismatch")
        if type(fup["supported"]) is not bool:
            raise ValueError("Invalid O-C follow-up supported flag")
        _number(fup["observed_oc_days"], -500.0, 500.0)
        _number(fup["predicted_oc_days"], -500.0, 500.0)
        _number(fup["z_score"], -1e6, 1e6)
        _whole(fup["n_new_extrema"], 0, 100_000)

    summary = _oc_summary(s, catalog)
    for key in ("coverage", "tracks", "unmatched", "shuffled"):
        _whole(data[key], summary[key], summary[key])
    sample = data["sample"]
    if (not isinstance(sample, list)
            or sample != summary["sample"]
            or any(not isinstance(row, list) or len(row) != 4
                   or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                   for row in sample)):
        raise ValueError("Invalid O-C review sample")

    if len(json.dumps(data, allow_nan=False).encode("utf-8")) > MAX_REPORT_BYTES:
        raise ValueError("O-C report too large")
    return data


def normalize_oc_result(result: dict, unit: dict, assignment, *, followup: bool | None = None) -> dict:
    """Normalize and strictly validate a worker O-C result into a science v5 wire report."""
    return oc_report(result, unit, assignment, followup=followup)


def summarize_oc_unit(science: dict, unit: dict) -> dict:
    """Compute top-level review summary counts and sample rows for a science v5 O-C payload."""
    batch = expand_oc(unit)
    catalog = {t["target_id"]: t for t in batch["targets"]}
    return _oc_summary(science, catalog)


def should_trigger_oc_followup(candidate: dict) -> bool:
    """Return True iff a validated O-C candidate passes the shortlist follow-up gate."""
    if not isinstance(candidate, dict):
        return False
    best_model = candidate.get("best_model")
    if not isinstance(best_model, str) or best_model not in OC_MODELS or best_model == "linear":
        return False
    try:
        delta_bic = _finite_number(candidate.get("delta_bic"))
    except ValueError:
        return False
    flags = candidate.get("flags", [])
    if not isinstance(flags, list) or any(not isinstance(f, str) or f not in OC_FLAGS for f in flags):
        return False
    if delta_bic < 10.0 or (set(flags) & BLOCKING_FLAGS):
        return False
    if "shortlist" in candidate and candidate["shortlist"] is not True:
        return False
    return True


def make_oc_followup_payload(
    candidate_id,
    target: dict,
    candidate: dict,
    *,
    survey: str,
    window_start_jd: float,
    window_end_jd: float,
    expected_oc_days: float = 0.0,
    oc_err_days: float = 0.01,
) -> dict:
    """Build and validate a compact cast-oc-followup-v1 manifest matching 021_oc_survey.sql."""
    if not should_trigger_oc_followup(candidate):
        raise ValueError("Candidate does not qualify for O-C follow-up")
    if not isinstance(survey, str) or survey not in OC_SURVEYS:
        raise ValueError("Invalid O-C follow-up survey source")
    cid_hex = UUID(str(candidate_id)).hex
    tid = _target_id(target["target_id"])
    if candidate.get("target_id") != tid:
        raise ValueError("Follow-up target_id mismatch between catalog target and candidate")
    ra = _number(target["ra_deg"] if "ra_deg" in target else target["ra"], 0.0, 360.0)
    dec = _number(target["dec_deg"] if "dec_deg" in target else target["dec"], -90.0, 90.0)
    t0_bjd = _number(target["t0_bjd"], 2400000.0, 2500000.0)
    period_days = _number(target["period_days"], 0.01, 3000.0)
    var_class = str(target["var_class"])
    extremum_kind = str(target["extremum_kind"])
    model_type = str(candidate["best_model"])
    if candidate.get("ltte_amp_days") is not None:
        rate_or_amp = _finite_number(candidate["ltte_amp_days"])
        period3_days = _finite_number(candidate.get("ltte_period_days") or 0.0)
    elif candidate.get("p_dot_s_per_yr") is not None:
        rate_or_amp = _finite_number(candidate["p_dot_s_per_yr"])
        period3_days = 0.0
    else:
        rate_or_amp = _finite_number(candidate.get("max_abs_oc_days", 0.0))
        period3_days = 0.0
    payload = dict(
        id=f"ocfup_{survey}_{cid_hex}",
        kind="oc_followup",
        survey=survey,
        target_id=tid,
        ra=ra,
        dec=dec,
        t0_bjd=t0_bjd,
        period_days=period_days,
        var_class=var_class,
        extremum_kind=extremum_kind,
        prediction=[
            model_type,
            rate_or_amp,
            period3_days,
            _finite_number(expected_oc_days),
            max(0.0, _finite_number(oc_err_days)),
        ],
        window_start_jd=_finite_number(window_start_jd),
        window_end_jd=_finite_number(window_end_jd),
        targets=[[tid, ra, dec, t0_bjd, period_days, var_class, extremum_kind, 1]],
    )
    expand_oc_followup(payload)
    return payload


def same_oc_target(a: dict, b: dict) -> bool:
    """Return True iff two independent O-C candidate measurements agree within tolerances."""
    for key in ("target_id", "time_basis", "method", "best_model", "flags", "shortlist", "n_extrema"):
        if a[key] != b[key]:
            return False
    if a["time_basis"] != "BJD TDB":
        return False
    if not math.isclose(a["baseline_days"], b["baseline_days"], rel_tol=1e-3, abs_tol=1e-3):
        return False
    if not math.isclose(a["delta_bic"], b["delta_bic"], rel_tol=0.05, abs_tol=1.0):
        return False
    if not math.isclose(a["reduced_chi2"], b["reduced_chi2"], rel_tol=0.05, abs_tol=0.1):
        return False
    for key in ("jitter_days", "oc_rms_days", "max_abs_oc_days"):
        if not math.isclose(a[key], b[key], rel_tol=0.05, abs_tol=1e-4):
            return False
    opt_tols = (
        ("p_dot_s_per_yr", 0.05, 1e-4),
        ("p_dot_err_s_per_yr", 0.10, 1e-4),
        ("ltte_period_days", 0.02, 0.1),
        ("ltte_amp_days", 0.05, 1e-4),
        ("ltte_ecc", 0.0, 0.03),
    )
    for key, rel_tol, abs_tol in opt_tols:
        va, vb = a[key], b[key]
        if (va is None) != (vb is None):
            return False
        if va is not None and not math.isclose(va, vb, rel_tol=rel_tol, abs_tol=abs_tol):
            return False
    ta = sorted(a["timings"], key=lambda row: (row[0], row[1]))
    tb = sorted(b["timings"], key=lambda row: (row[0], row[1]))
    if len(ta) != len(tb):
        return False
    for (ea, tja, erra, oca), (eb, tjb, errb, ocb) in zip(ta, tb):
        if ea != eb:
            return False
        tol = min(0.5, max(5e-4, 0.2 * min(erra, errb)))
        if abs(tja - tjb) > tol or abs(oca - ocb) > tol:
            return False
        if not math.isclose(erra, errb, rel_tol=0.10, abs_tol=5e-4):
            return False
    da, db = a.get("diagnostics"), b.get("diagnostics")
    if isinstance(da, dict) and isinstance(db, dict):
        for key in ("gp_verdict", "band_offset_flagged", "mira_is_double_peaked"):
            if da.get(key) != db.get(key):
                return False
        va, vb = da.get("delta_bic_over_gp"), db.get("delta_bic_over_gp")
        if (va is None) != (vb is None):
            return False
        if va is not None and not math.isclose(va, vb, rel_tol=0.10, abs_tol=2.0):
            return False
    return True


def compare_oc_results(runs, copies: int = 2, *, followup: bool = False) -> tuple[str, str]:
    """Compare independent Variable-Star O-C Survey (science v5) runs."""
    if not runs:
        return "waiting", "No remaining report"
    expected_engine = OC_FOLLOWUP if followup else OC_ENGINE
    for row in runs:
        rep = row["report"]
        s = rep.get("science") or {}
        if (s.get("version") != OC_VERSION or s.get("engine") != expected_engine
                or s.get("assignment") != str(row["id"])):
            return "held", "Missing O-C survey evidence for this assignment"
        if s.get("targets_measured", 0) < 1 or rep.get("coverage", 0) < 1:
            return "held", "No usable O-C targets measured in this batch"
        if s.get("control_false_alarms", 0) > 1 or rep.get("shuffled", 0) > 1:
            return "held", "Elevated null-permutation O-C control false alarms"
        if followup and not isinstance(rep.get("followup"), dict):
            return "held", "Missing O-C follow-up evidence"
    if copies == 1:
        return "single", "Single-run O-C follow-up" if followup else "Single-run O-C survey"
    if len(runs) == 1:
        return "provisional", "Awaiting a different member"
    if len(runs) != 2 or runs[0].get("account_id") == runs[1].get("account_id"):
        return "held", "Expected two independent members"
    ra, rb = runs[0]["report"], runs[1]["report"]
    a, b = ra["science"], rb["science"]
    if a["data_sha256"] != b["data_sha256"]:
        return "disputed", "Input photometry SHA-256 digests differ"
    if (a["targets_owned"] != b["targets_owned"]
            or a["targets_measured"] != b["targets_measured"]
            or set(a["skipped_targets"]) != set(b["skipped_targets"])):
        return "disputed", "O-C target coverage or skipped targets differ"
    if a["control_false_alarms"] != b["control_false_alarms"]:
        return "disputed", "O-C null-control false alarm counts differ"
    left = {c["target_id"]: c for c in a["candidates"]}
    right = {c["target_id"]: c for c in b["candidates"]}
    if left.keys() != right.keys():
        return "disputed", "Different O-C target candidates reported"
    for tid in sorted(left):
        if not same_oc_target(left[tid], right[tid]):
            return "disputed", f"O-C measurements, model or vetting differ for target {tid}"
    if followup:
        fa, fb = ra["followup"], rb["followup"]
        if (fa["target_id"] != fb["target_id"]
                or fa["supported"] != fb["supported"]
                or fa["n_new_extrema"] != fb["n_new_extrema"]
                or not math.isclose(fa["observed_oc_days"], fb["observed_oc_days"], rel_tol=0.05, abs_tol=5e-4)
                or not math.isclose(fa["predicted_oc_days"], fb["predicted_oc_days"], rel_tol=0.05, abs_tol=5e-4)):
            return "disputed", "O-C follow-up verdicts or measurements disagree"
    return "reproduced", f"Both members agree on photometry digest, coverage and {len(left)} O-C targets"


