"""Explain what a batch actually did without treating a track as a discovery."""
from datetime import datetime


def observations(key):
    parts = key.split("_")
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
    "Checking SkyBoT coverage": "Looking up known objects in this patch of sky",
    "Aligning images": "Lining up the stars across images",
    "Aligning follow-up images": "Lining up the follow-up images",
    "Testing predicted NEA trajectory": "Checking the predicted near-Earth asteroid path against background sky",
    "Checking track shape and SkyBoT": "Checking candidate trails and comparing with known objects",
    "Reading TESS cube metadata": "Reading NASA TESS sector cube metadata",
    "Cleaning background and tracking spacecraft jitter": "Cleaning TESS sky background and tracking spacecraft jitter",
    "Extracting multi-aperture star photometry": "Measuring brightness of stars across the TESS tile",
    "Running differential photometry and SysRem detrending": "Running differential photometry against quiet comparison stars",
    "Searching for repeating transits, single dips, and inverted controls": "Searching for repeating transits, single dips, and null controls",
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


def report_summary(item):
    count, unknown = item["tracks"], item["unmatched"]
    if not count:
        return "No moving paths were detected in these images."
    found = f"Found {count:,} possible path{'s' if count != 1 else ''} across the images."
    if unknown:
        return found + f" {unknown:,} had no clear match in the initial catalog check."
    if item.get("analysis") in ("held","failed","queued","disputed"):
        return found + " The results still need checking."
    return found + " None were flagged as unmatched."
