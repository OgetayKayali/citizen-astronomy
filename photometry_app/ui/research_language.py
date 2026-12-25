"""Explain what a batch actually did without treating a track as a discovery."""
from datetime import datetime


_SOLAR_LABELS = {
    "soho_c2": "SOHO LASCO C2",
    "soho_c3": "SOHO LASCO C3",
    "goes19_ccor1": "GOES-19 CCOR-1",
    "goes19_ccor1_l3": "GOES-19 CCOR-1 L3",
    "punch_nfi": "NASA PUNCH NFI",
    "punch_ctm": "NASA PUNCH WFI+NFI CTM",
    "punch_cam": "NASA PUNCH WFI+NFI CAM",
    "stereo_a_cor2": "STEREO-A COR2",
    "stereo_b_cor2": "STEREO-B COR2",
    "stereo_a_hi1": "STEREO-A HI1",
    "stereo_b_hi1": "STEREO-B HI1",
    "stereo_a_hi2": "STEREO-A HI2",
    "stereo_b_hi2": "STEREO-B HI2",
    "psp_wispr": "Parker Solar Probe WISPR",
    "solo_solohi": "Solar Orbiter SoloHI",
}


def observations(key):
    parts = key.split("_")
    if parts[0] in ("sol", "solfup") and len(parts) >= 3:
        for code, label in _SOLAR_LABELS.items():
            prefix = f"{parts[0]}_{code}_"
            if key.startswith(prefix):
                rest = key[len(prefix):].split("_")
                if parts[0] == "solfup":
                    return f"Solar follow-up · {label}"
                try:
                    day = datetime.strptime(rest[0], "%Y%m%d")
                    hhmm = rest[1] if len(rest) > 1 and len(rest[1]) == 4 else ""
                    stamp = f"{day:%B} {day.day}, {day.year}" + (f" {hhmm[:2]}:{hhmm[2:]} UTC" if hhmm else "")
                    return f"Solar comet & asteroid search · {label} · {stamp}"
                except ValueError:
                    return f"Solar comet & asteroid search · {label}"
    if parts[0] == "tess" and len(parts) == 6 and parts[1].startswith("s"):
        return f"TESS Sector {int(parts[1][1:])} · Camera {parts[2][1:]} CCD {parts[3][1:]} · Tile ({int(parts[4][1:])}, {int(parts[5][1:])})"
    if parts[0] == "tessfup" and len(parts) >= 4 and parts[1].startswith("s") and parts[2].startswith("tic"):
        return f"TESS multi-sector follow-up · TIC {parts[2][3:]} · Sector {int(parts[1][1:])}"
    if parts[0] == "decam" and len(parts) >= 4:
        return f"NEA search · Dark Energy Camera chip {parts[-1].upper()} (exposures {parts[1]}–{parts[2]})"
    if parts[0] == "neafup" and len(parts) >= 4:
        try:
            day = datetime.strptime(parts[2], "%Y%m%d")
        except ValueError:
            return key
        source = "Dark Energy Camera" if parts[1] == "W84" else "ZTF"
        return f"NEA follow-up · {source} images from {day:%B} {day.day}, {day.year}"
    followup = parts[0] == "recover"
    if len(parts) < 3 or not (followup or parts[0] == "ztf"):
        return key
    try:
        day = datetime.strptime(parts[2 if followup else 1], "%Y%m%d")
    except ValueError:
        return key
    source = "Dark Energy Camera" if followup and parts[1] == "W84" else "ZTF"
    task = "Follow-up" if followup else "Asteroid search"
    return f"{task} · {source} images from {day:%B} {day.day}, {day.year}"


_STAGES = {
    "Starting local analysis": "Getting ready to compare telescope images",
    "Preparing analysis": "Preparing the search on this computer",
    "Reading calibrated solar FITS frames": "Reading solar coronagraph and heliospheric FITS frames",
    "Reading follow-up solar FITS frames": "Reading cross-observatory solar follow-up frames",
    "Subtracting solar corona background": "Subtracting the solar corona glow",
    "Removing drifting background starfield": "Removing drifting background stars",
    "Normalizing radial coronal noise": "Normalizing noise across the solar field",
    "Running multi-velocity blind shift-and-stack": "Scanning all speeds and directions for comets and asteroids",
    "Running time-shuffled false-alarm control": "Checking false alarms with shuffled timestamps",
    "Screening planets, Sungrazers and catalogs": "Checking planets, known Sungrazer comets and catalogs",
    "Testing predicted cross-observatory path": "Checking the predicted path in a second solar observatory",
    "Checking SkyBoT coverage": "Looking up known objects in this patch of sky",
    "Aligning images": "Lining up the stars across images",
    "Aligning follow-up images": "Lining up the follow-up images",
    "Testing predicted NEA trajectory": "Checking the predicted near-Earth asteroid path against background sky",
    "Checking track shape and SkyBoT": "Checking candidate trails and comparing with known objects",
    "Reading TESS cube metadata": "Reading the TESS image index",
    "Cleaning background and tracking spacecraft jitter": "Correcting background light and spacecraft motion",
    "Extracting multi-aperture star photometry": "Measuring star brightness",
    "Running differential photometry and SysRem detrending": "Comparing nearby stars",
    "Searching for repeating transits, single dips, and inverted controls": "Searching for transits",
    "Cleaning follow-up TESS cutout": "Cleaning multi-sector TESS follow-up cutout",
    "Measuring differential light curve in follow-up sector": "Measuring differential light curve in the follow-up sector",
    "Testing predicted transit ephemeris and phase controls": "Checking predicted transit times and phase-shifted controls",
    "Detecting sources": "Looking for points of light that changed",
    "Linking candidate tracks": "Tracing possible paths across the images",
    "Running shuffled control": "Checking for false matches by mixing up the image order",
    "Screening tracks": "Comparing possible paths with known objects",
    "Checking motion in independent exposure sets": "Checking where we expect the object to appear again",
    "Saving local evidence": "Saving measurements on this computer",
    "Checking report": "Checking the measurements before sending them",
    "Submitting results": "Sending the results for validation",
}


def stage_text(stage):
    return _STAGES.get(stage, stage)


def log_step(stage):
    """Group repeated image, detector-row and speed-band checkpoints."""
    for prefix, message in (
        ("Downloading image", "Downloading telescope images"),
        ("Downloading TESS", "Downloading the TESS pixel tile"),
        ("Scanning speed band", "Searching for fast-moving asteroids"),
        ("Running time-shuffled", "Checking for false matches"),
        ("Searching for eclipses", "Searching light curves for eclipses"),
        ("Searching for repeating", "Searching light curves for transits"),
        ("Detecting sources", "Searching for asteroids in the images"),
        ("Saving local evidence", "Saving measurements on this computer"),
        ("Preparing TESS report", "Preparing the report for review"),
    ):
        if stage.startswith(prefix):
            return message
    return stage_text(stage)


def local_result(report, batch):
    """Describe validated local signals separately from reviewed My research findings."""
    science = report.get("science", {})
    version = science.get("version")
    count = report.get("unmatched", 0)
    coverage = report.get("coverage", 0)
    shuffled = report.get("shuffled", 0)
    if version == 6:
        obs = science.get("observatory", "")
        inst_code = science.get("instrument", "")
        where = f" in {obs} ({inst_code})" if obs else ""
        if science.get("common_valid_frac", 0) < 0.08:
            return f"Insufficient usable solar field{where}. Measurements need review."
        if shuffled > 2 or count > 48:
            return f"Solar search complete{where}. Control checks need review."
        if "followup" in report:
            if report["followup"].get("supported"):
                return f"Independent cross-observatory signal detected{where}. Review needed."
            return f"Checked predicted solar trajectory{where}. No supporting signal."
        if count:
            return f"Possible comet or asteroid candidate{where} ({count} unmatched). Review needed."
        return f"Your computer scanned {len(science.get('hashes', [])):,} solar frames{where}. No unmatched candidates flagged."
    if version in (3, 4):
        sector = science.get("sector")
        location = f" in TESS Sector {sector}" if sector else ""
        if not coverage:
            return "No usable stars in this tile. Measurements need review."
        if version == 3 and (shuffled > 3 or count > 32):
            return f"Measured {coverage:,} stars{location}. The control checks need review."
        if "followup" in report:
            if report["followup"].get("supported"):
                return f"Another dip matches the predicted transit{location}. Review needed."
            return f"Checked the predicted transit{location}. No supporting signal."
        for candidate in science.get("candidates", []):
            if version == 4 and candidate.get("shortlist"):
                return f"Possible eclipsing binary · TIC {candidate['tic_id']}{location}. Review needed."
            if version == 3 and candidate.get("quality"):
                return f"Possible exoplanet transit · TIC {candidate['tic_id']}{location}. Review needed."
        return f"Your computer checked {coverage:,} star{'s' if coverage != 1 else ''}{location}. No signal passed local checks."
    tracks = science.get("tracks", [])
    if not coverage or any(t.get("status") == "unverified" for t in tracks):
        return "Image analysis complete. Catalog checks need review."
    if version == 2:
        reg = science.get("registration", {})
        if (shuffled > 5 or count > 128 or reg.get("common_valid_frac", 0) < .13
                or reg.get("max_holdout_median_px", 2) > 1):
            return "Moving-object search complete. Quality checks need review."
    elif version == 1 and ("split" not in report and coverage != len(science.get("hashes", []))
                           or count > 64):
        return "Moving-object search complete. Catalog checks need review."
    if count and any(t.get("status") == "unmatched" and t.get("quality", True) for t in tracks):
        return f"Possible asteroid candidate · {observations(batch)}. No initial catalog match."
    if count:
        return "Possible motion needs review."
    return f"Your computer checked {coverage:,} image{'s' if coverage != 1 else ''}. No new candidates flagged."


def _tess_report(item):
    # Older servers sent only the batch key.
    return ((item.get("engine_version") or "").startswith("cast-tess-")
            or item.get("batch_key", "").startswith(("tess_", "tessfup_")))


def research_finding(item):
    """Only present server-vetted leads. Counts alone include artifacts."""
    if item.get("verdict") == "rejected" or item.get("analysis") not in ("single", "reproduced"):
        return None
    finding = item.get("finding")
    if finding == "followup":
        if _tess_report(item):
            return ("Your computer found another dip in starlight",
                    "The signal appeared in another set of TESS observations. Its cause still needs checking.")
        return ("Your computer helped trace a moving object",
                "Follow-up images support the predicted path. The team can now check the orbit.")
    if _tess_report(item):
        if finding == "transit_repeat":
            return ("Your search helped link dips in starlight",
                    "TESS recorded dips in more than one observing sector. More checks are needed to tell what caused them.")
        if finding == "transit":
            return ("Your computer spotted a possible transit",
                    "A star dimmed in the TESS images you analyzed. The team still needs to check what caused the dip.")
    elif finding == "asteroid":
        return ("Your computer helped identify an asteroid candidate",
                "Images from different nights show a similar path. Catalog checks found no match. "
                "More observations will help identify the object.")
    elif finding == "motion":
        return ("Your computer spotted a possible moving object",
                "The signal has no catalog match so far. Observations from another night would help check the path.")
    return None


def report_summary(item):
    count, unknown = item["tracks"], item["unmatched"]
    if item.get("engine_version") in ("cast-solar-survey-v1", "cast-solar-followup-v1"):
        if not count:
            return "Scanned solar observatory frames. No moving candidates flagged."
        if unknown:
            return f"Scanned solar observatory frames. Flagged {unknown:,} unmatched candidate{'s' if unknown != 1 else ''} for review."
        return f"Scanned solar observatory frames. Matched {count:,} known or previously reported object{'s' if count != 1 else ''}."
    if item.get("engine_version") == "cast-tess-eb-v1":
        stars = item.get("coverage", 0)
        if not stars:
            return "No usable stars in this tile. Coverage needs review."
        if not count:
            return f"Searched {stars:,} star{'s' if stars != 1 else ''} for eclipses. No candidates found."
        return (f"Searched {stars:,} star{'s' if stars != 1 else ''} for eclipses. "
                f"Flagged {unknown:,} of {count:,} possible binaries for review.")
    if _tess_report(item):
        stars = item.get("coverage")
        measured = (f"Your computer measured the brightness of {stars:,} star{'s' if stars != 1 else ''}. "
                    if stars else "")
        if not count:
            return measured + "No transit signals were detected."
        return measured + (f"Initial checks flagged {unknown:,} of {count:,} possible "
                           f"dip{'s' if count != 1 else ''} for further study.")
    if not count:
        return "No moving paths were detected in these images."
    found = f"Found {count:,} possible path{'s' if count != 1 else ''} across the images."
    if unknown:
        return found + f" {unknown:,} had no clear match in the initial catalog check."
    if item.get("analysis") in ("held","failed","queued","disputed"):
        return found + " The results still need checking."
    return found + " None were flagged as unmatched."
