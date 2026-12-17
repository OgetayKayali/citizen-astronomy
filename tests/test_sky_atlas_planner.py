from __future__ import annotations

from datetime import UTC, datetime, timedelta
import math
from time import perf_counter

import erfa
import pytest

from photometry_app.core.sky_atlas import SkyAtlasObject, load_sky_atlas_objects
from photometry_app.core.sky_atlas_object_filters import SKY_ATLAS_OBJECT_GROUP_BY_KEY
from photometry_app.core.sky_atlas_planner import (
    DEFAULT_PLANNER_DSO_SUBTYPES,
    PlannedTarget,
    PlannerNightWindow,
    SkyAtlasPlannerCriteria,
    compute_planner_night_window,
    estimate_target_angular_size_arcmin,
    plan_tonight_targets,
)
from photometry_app.ui.sky_atlas_deep_sky_images import (
    DESI_NGC_ARCHIVE_FILENAME,
    DeepSkyImage,
)


def _direct_spherical_altitude_deg(
    ra_deg: float,
    dec_deg: float,
    lat_deg: float,
    lon_deg: float,
    moment_utc: datetime,
) -> float:
    """Independent spherical astronomy check using ERFA GMST + hour angle."""
    u1, u2 = erfa.dtf2d(
        "UTC",
        moment_utc.year,
        moment_utc.month,
        moment_utc.day,
        moment_utc.hour,
        moment_utc.minute,
        moment_utc.second + moment_utc.microsecond * 1.0e-6,
    )
    t1, t2 = erfa.utctai(u1, u2)
    tt1, tt2 = erfa.taitt(t1, t2)
    gmst = float(erfa.gmst06(u1, u2, tt1, tt2))
    lst_rad = gmst + math.radians(lon_deg)
    ha_rad = lst_rad - math.radians(ra_deg)
    lat_rad = math.radians(lat_deg)
    dec_rad = math.radians(dec_deg)
    sin_alt = (
        math.sin(lat_rad) * math.sin(dec_rad)
        + math.cos(lat_rad) * math.cos(dec_rad) * math.cos(ha_rad)
    )
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))


def _make_dso(
    name: str,
    object_type: str,
    ra_deg: float,
    dec_deg: float,
    magnitude: float | None = 7.0,
    catalog: str = "NGC",
    aliases: tuple[str, ...] = (),
) -> SkyAtlasObject:
    return SkyAtlasObject(
        name=name,
        object_type=object_type,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        magnitude=magnitude,
        catalog=catalog,
        aliases=aliases,
    )


# ---------------------------------------------------------------------------
# Night window, twilight regimes, and Moon phase / illumination tests
# ---------------------------------------------------------------------------

def test_night_window_before_and_after_local_noon_resolve_same_night() -> None:
    # America/New_York in winter is UTC-5:
    # 2025-12-15 21:00 EST == 2025-12-16 02:00 UTC (evening of Dec 15)
    # 2025-12-16 02:30 EST == 2025-12-16 07:30 UTC (early morning of Dec 16 -> same night!)
    # 2025-12-16 12:30 EST == 2025-12-16 17:30 UTC (afternoon of Dec 16 -> next night!)
    evening = compute_planner_night_window(
        40.71, -74.01, 10.0, datetime(2025, 12, 16, 2, 0, tzinfo=UTC), timezone_name="America/New_York"
    )
    after_midnight = compute_planner_night_window(
        40.71, -74.01, 10.0, datetime(2025, 12, 16, 7, 30, tzinfo=UTC), timezone_name="America/New_York"
    )
    next_afternoon = compute_planner_night_window(
        40.71, -74.01, 10.0, datetime(2025, 12, 16, 17, 30, tzinfo=UTC), timezone_name="America/New_York"
    )

    assert evening.night_start_utc == datetime(2025, 12, 15, 17, 0, tzinfo=UTC)
    assert evening.night_end_utc == datetime(2025, 12, 16, 17, 0, tzinfo=UTC)
    assert after_midnight.night_start_utc == evening.night_start_utc
    assert after_midnight.night_end_utc == evening.night_end_utc
    assert next_afternoon.night_start_utc == datetime(2025, 12, 16, 17, 0, tzinfo=UTC)
    assert next_afternoon.night_end_utc == datetime(2025, 12, 17, 17, 0, tzinfo=UTC)

    assert evening.twilight_mode == "astronomical"
    assert 9.5 <= evening.dark_hours <= 12.5
    assert evening.dark_start_utc is not None
    assert evening.dark_end_utc is not None
    assert evening.night_start_utc < evening.dark_start_utc < evening.dark_end_utc < evening.night_end_utc
    assert len(evening.sample_times_utc) == 97
    assert len(evening.sun_altitudes_deg) == 97
    assert len(evening.moon_altitudes_deg) == 97
    assert len(evening.dark_mask) == 97


def test_night_window_high_latitude_summer_twilight_fallbacks() -> None:
    # June 21 solstice at progressively higher northern latitudes:
    # 55°N (Copenhagen): nautical twilight (Sun reaches ~-11.6° -> civil or nautical; 53°N reaches ~-13.6° -> nautical)
    nautical = compute_planner_night_window(
        53.0, 10.0, 0.0, datetime(2025, 6, 21, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert nautical.twilight_mode == "nautical"
    assert nautical.dark_hours > 1.0
    assert any(nautical.dark_mask)

    # 59°N (Stockholm): Sun dips to ~-7.6° -> civil twilight fallback
    civil = compute_planner_night_window(
        59.0, 18.0, 0.0, datetime(2025, 6, 21, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert civil.twilight_mode == "civil"
    assert civil.dark_hours > 0.5

    # 78°N (Svalbard): Midnight sun (Sun stays well above horizon all 24h) -> daylight fallback
    midnight_sun = compute_planner_night_window(
        78.22, 15.63, 20.0, datetime(2025, 6, 21, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert midnight_sun.twilight_mode == "daylight"
    assert min(midnight_sun.sun_altitudes_deg) > 5.0
    assert midnight_sun.dark_start_utc is not None
    assert midnight_sun.dark_end_utc is not None
    assert 5.0 <= midnight_sun.dark_hours <= 6.5
    assert sum(midnight_sun.dark_mask) >= 20


def test_night_window_moon_illumination_and_phase_names() -> None:
    # Known 2025 lunar phases (UTC):
    # Full Moon: 2025-01-13 22:27 UTC
    # Last Quarter: 2025-01-21 20:31 UTC
    # New Moon: 2025-01-29 12:36 UTC
    # First Quarter: 2025-02-05 08:02 UTC
    full_win = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 1, 13, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert full_win.moon_illumination >= 0.97
    assert full_win.moon_phase_name == "Full Moon"
    assert full_win.moon_max_altitude_deg > 40.0

    last_q_win = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 1, 21, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert 0.42 <= last_q_win.moon_illumination <= 0.58
    assert last_q_win.moon_phase_name == "Last Quarter"

    new_win = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 1, 29, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert new_win.moon_illumination <= 0.03
    assert new_win.moon_phase_name == "New Moon"
    assert new_win.moon_max_altitude_deg < -10.0

    first_q_win = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 2, 5, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert 0.42 <= first_q_win.moon_illumination <= 0.62
    assert first_q_win.moon_phase_name == "First Quarter"

    # Intermediate crescent/gibbous phases
    waxing_crescent = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 2, 2, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert waxing_crescent.moon_phase_name == "Waxing Crescent"

    waxing_gibbous = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 2, 9, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert waxing_gibbous.moon_phase_name == "Waxing Gibbous"

    waning_gibbous = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 1, 17, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert waning_gibbous.moon_phase_name == "Waning Gibbous"

    waning_crescent = compute_planner_night_window(
        40.0, 0.0, 0.0, datetime(2025, 1, 25, 22, 0, tzinfo=UTC), timezone_name="UTC"
    )
    assert waning_crescent.moon_phase_name == "Waning Crescent"


# ---------------------------------------------------------------------------
# Vectorized altitude, transit accuracy, and seasonal / hemispheric visibility
# ---------------------------------------------------------------------------

def test_vectorized_altitude_and_transit_accuracy_winter_and_summer() -> None:
    m42 = _make_dso("M42 Orion Nebula", "Emission Nebula", 83.8221, -5.3911, 4.0, "Messier", ("M42", "NGC 1976"))
    m8 = _make_dso("M8 Lagoon Nebula", "Emission Nebula", 270.925, -24.38, 6.0, "Messier", ("M8", "NGC 6523"))
    tuc47 = _make_dso("47 Tucanae", "Globular Cluster", 6.024, -72.081, 4.1, "NGC", ("NGC 104",))
    carina = _make_dso("Carina Nebula", "Emission Nebula", 161.265, -59.684, 1.0, "NGC", ("NGC 3372",))

    # December winter night from +41°N, 0°E: Orion culminates high around midnight;
    # Lagoon is near the Sun (daytime), 47 Tuc & Carina never rise above horizon!
    winter_obs = datetime(2025, 12, 15, 22, 0, tzinfo=UTC)
    _win_w, winter_targets = plan_tonight_targets(
        (m42, m8, tuc47, carina),
        latitude_deg=41.0,
        longitude_deg=0.0,
        observation_time_utc=winter_obs,
        timezone_name="UTC",
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=20.0, min_dark_window_hours=0.5),
    )
    winter_names = [t.sky_object.name for t in winter_targets]
    assert winter_names == ["M42 Orion Nebula"]

    m42_plan = winter_targets[0]
    expected_peak = 90.0 - abs(41.0 - (-5.3911))  # 43.6089°
    assert abs(m42_plan.peak_altitude_deg - expected_peak) < 0.25
    assert m42_plan.transit_time_utc is not None
    # Verify direct spherical altitude at transit_time_utc and observation_time_utc
    direct_at_transit = _direct_spherical_altitude_deg(
        m42.ra_deg, m42.dec_deg, 41.0, 0.0, m42_plan.transit_time_utc
    )
    assert abs(m42_plan.peak_altitude_deg - direct_at_transit) < 0.35
    direct_now = _direct_spherical_altitude_deg(m42.ra_deg, m42.dec_deg, 41.0, 0.0, winter_obs)
    assert abs(m42_plan.current_altitude_deg - direct_now) < 0.35
    assert len(m42_plan.dark_altitude_curve) == 32
    assert all(-90.0 <= alt <= 90.0 for alt in m42_plan.dark_altitude_curve)

    # June summer night from +30°N, 0°E: Lagoon (Sagittarius) culminates around midnight at ~35.6°;
    # Orion is behind the Sun; 47 Tucanae is never above horizon!
    summer_obs = datetime(2025, 6, 21, 23, 0, tzinfo=UTC)
    _win_s, summer_targets = plan_tonight_targets(
        (m42, m8, tuc47, carina),
        latitude_deg=30.0,
        longitude_deg=0.0,
        observation_time_utc=summer_obs,
        timezone_name="UTC",
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=20.0, min_dark_window_hours=0.5),
    )
    summer_names = [t.sky_object.name for t in summer_targets]
    assert summer_names == ["M8 Lagoon Nebula"]
    m8_plan = summer_targets[0]
    expected_m8_peak = 90.0 - abs(30.0 - (-24.38))  # 35.62°
    assert abs(m8_plan.peak_altitude_deg - expected_m8_peak) < 0.25
    assert m8_plan.transit_time_utc is not None
    direct_m8_transit = _direct_spherical_altitude_deg(
        m8.ra_deg, m8.dec_deg, 30.0, 0.0, m8_plan.transit_time_utc
    )
    assert abs(m8_plan.peak_altitude_deg - direct_m8_transit) < 0.35


# ---------------------------------------------------------------------------
# Angular size estimation tests
# ---------------------------------------------------------------------------

def test_estimate_target_angular_size_curated_and_asset_fallbacks() -> None:
    m31 = _make_dso("Andromeda Galaxy", "Galaxy", 10.6847, 41.2692, 3.44, "Messier", ("M31", "NGC 224"))
    assert estimate_target_angular_size_arcmin(m31) == pytest.approx(178.0)

    m57 = _make_dso("Ring Nebula", "Planetary Nebula", 283.396, 33.029, 8.8, "Messier", ("M57", "NGC 6720"))
    assert estimate_target_angular_size_arcmin(m57) == pytest.approx(1.4)

    heart = _make_dso("IC 1805", "Emission Nebula", 38.175, 61.45, 6.5, "IC")
    assert estimate_target_angular_size_arcmin(heart) == pytest.approx(150.0)

    horsehead = _make_dso("Horsehead Nebula", "Dark Nebula", 85.2458, -2.4583, None, "Barnard", ("Barnard 33", "B33"))
    assert estimate_target_angular_size_arcmin(horsehead) == pytest.approx(8.0)

    # Uncurated NGC galaxy with a 10' x 10' DESI cutout -> 0.46 * 10 = 4.6'
    unlisted = _make_dso("NGC 9999", "Galaxy", 180.0, 0.0, 12.2, "NGC")
    assert estimate_target_angular_size_arcmin(unlisted) is None

    half_deg = (10.0 / 60.0) * 0.5  # 10 arcmin box on equator
    corners = (
        (180.0 - half_deg, +half_deg),
        (180.0 + half_deg, +half_deg),
        (180.0 + half_deg, -half_deg),
        (180.0 - half_deg, -half_deg),
    )
    desi_asset = DeepSkyImage("ngc9999.jpg", corners, archive=DESI_NGC_ARCHIVE_FILENAME)
    assert estimate_target_angular_size_arcmin(unlisted, desi_asset) == pytest.approx(4.6, abs=0.05)

    curated_asset = DeepSkyImage("ngc9999_curated.jpg", corners, archive=None)
    assert estimate_target_angular_size_arcmin(unlisted, curated_asset) == pytest.approx(8.0, abs=0.05)


# ---------------------------------------------------------------------------
# Deduplication and exclusion tests
# ---------------------------------------------------------------------------

def test_deduplication_collapses_m31_and_ngc224_preserving_photo_and_title() -> None:
    m31 = _make_dso(
        "M31 Andromeda Galaxy", "Galaxy", 10.6847, 41.2692, magnitude=3.44,
        catalog="Messier", aliases=("M31", "NGC 224"),
    )
    ngc224 = _make_dso(
        "NGC 224", "Galaxy", 10.6850, 41.2690, magnitude=3.40,
        catalog="NGC", aliases=("NGC 224",),
    )
    # Also test pure spatial dedup (<2.5 arcmin, same group, no shared alias)
    m31_spatial_dup = _make_dso(
        "UGC 454", "Galaxy", 10.6950, 41.2750, magnitude=3.50,
        catalog="Local", aliases=(),
    )
    # Distinct nearby galaxy (>2.5 arcmin away: M32 is ~24 arcmin south of M31) must remain separate!
    m32 = _make_dso(
        "M32", "Elliptical Galaxy", 10.6742, 40.8652, magnitude=8.1,
        catalog="Messier", aliases=("M32", "NGC 221"),
    )
    # Non-DSO entries that must be excluded by default
    star = SkyAtlasObject("Vega", "Star", 10.5, 41.0, 0.03, "Bright Star")
    planet = SkyAtlasObject("Jupiter", "Planet", 10.5, 41.0, -2.5, "Solar System")
    unverified = SkyAtlasObject("NGC 9998", "?", 10.5, 41.0, None, "NGC")

    fake_asset = DeepSkyImage(
        "ngc224.jpg",
        ((10.0, 42.0), (11.0, 42.0), (11.0, 40.5), (10.0, 40.5)),
        archive=DESI_NGC_ARCHIVE_FILENAME,
    )
    # Photo lookup matches ONLY NGC 224, verifying deduplication transfers has_photo=True to M31!
    def _only_ngc224_imaged(obj: SkyAtlasObject) -> DeepSkyImage | None:
        return fake_asset if obj.name == "NGC 224" else None

    obs = datetime(2025, 10, 15, 22, 0, tzinfo=UTC)
    _win, targets = plan_tonight_targets(
        (ngc224, m31_spatial_dup, m31, m32, star, planet, unverified),
        latitude_deg=41.0,
        longitude_deg=0.0,
        observation_time_utc=obs,
        timezone_name="UTC",
        imaged_lookup=_only_ngc224_imaged,
    )
    names = [t.sky_object.name for t in targets]
    assert names == ["M31 Andromeda Galaxy", "M32"]

    m31_target = targets[0]
    assert m31_target.has_photo is True
    assert m31_target.sky_object.magnitude == pytest.approx(3.40)


# ---------------------------------------------------------------------------
# Criteria filtering & all 6 sort_mode tests
# ---------------------------------------------------------------------------

def test_criteria_filters_and_all_six_sort_modes() -> None:
    # Autumn night (Oct 15 2025, New-ish / Waning Crescent Moon late) at +41°N, 0°E
    # Place 5 synthetic targets with well-controlled properties so every filter & sort is crisp
    t_gal_big = _make_dso("M31", "Spiral Galaxy", 10.68, 41.27, magnitude=3.4, catalog="Messier", aliases=("M31",))  # 178'
    t_gal_mid = _make_dso("M33", "Spiral Galaxy", 23.46, 30.66, magnitude=5.7, catalog="Messier", aliases=("M33",))  # 70.8'
    t_neb_pn = _make_dso("M27", "Planetary Nebula", 299.90, 22.72, magnitude=7.4, catalog="Messier", aliases=("M27",))  # 8.0'
    t_clu_open = _make_dso("M45", "Open Cluster", 56.75, 24.12, magnitude=1.6, catalog="Messier", aliases=("M45",))  # 110'
    t_neb_small = _make_dso("M57", "Planetary Nebula", 283.40, 33.03, magnitude=8.8, catalog="Messier", aliases=("M57",))  # 1.4'
    t_star = SkyAtlasObject("Aldebaran", "Star", 68.98, 16.51, 0.85, "Bright Star")
    all_objs = (t_gal_big, t_gal_mid, t_neb_pn, t_clu_open, t_neb_small, t_star)

    obs = datetime(2025, 10, 15, 22, 0, tzinfo=UTC)
    imaged_names = {"M31", "M27"}
    dummy_img = DeepSkyImage("x.jpg", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    lookup = lambda obj: dummy_img if obj.name in imaged_names else None

    # 1. Subtype filters: galaxies only, nebulae only, clusters only
    gal_subtypes = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)
    neb_subtypes = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["nebulae"].subtype_keys)
    clu_subtypes = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["clusters"].subtype_keys)

    _, gals = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(enabled_subtypes=gal_subtypes), imaged_lookup=lookup,
    )
    assert {t.sky_object.name for t in gals} == {"M31", "M33"}
    assert all(t.group_key == "galaxies" for t in gals)

    _, nebs = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(enabled_subtypes=neb_subtypes), imaged_lookup=lookup,
    )
    assert {t.sky_object.name for t in nebs} == {"M27", "M57"}
    assert all(t.group_key == "nebulae" for t in nebs)

    _, clus = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(enabled_subtypes=clu_subtypes), imaged_lookup=lookup,
    )
    assert {t.sky_object.name for t in clus} == {"M45"}

    # 2. include_stars=True brings Aldebaran in
    _, with_stars = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(include_stars=True), imaged_lookup=lookup,
    )
    assert "Aldebaran" in {t.sky_object.name for t in with_stars}

    # 3. imaged_only=True
    _, imaged = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(imaged_only=True), imaged_lookup=lookup,
    )
    assert {t.sky_object.name for t in imaged} == {"M31", "M27"}
    assert all(t.has_photo for t in imaged)

    # 4. min_altitude_deg and min_dark_window_hours filtering
    _, high_only = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=82.0, min_dark_window_hours=0.5),
        imaged_lookup=lookup,
    )
    # Only M31 (dec +41.27° -> peak 89.7° at lat +41°) reaches >= 82°!
    assert [t.sky_object.name for t in high_only] == ["M31"]

    _, long_window = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=30.0, min_dark_window_hours=8.0),
        imaged_lookup=lookup,
    )
    assert all(t.observable_hours >= 8.0 for t in long_window)
    assert "M57" not in {t.sky_object.name for t in long_window}  # sets in evening

    # 5. fov_fit_only=True with 120' x 80' FOV:
    #    M31 (178/120=1.48 -> Tight / Mosaic)
    #    M33 (70.8/120=0.59 -> Ideal fit)
    #    M45 (110/120=0.92 -> Good fit)
    #    M27 (8.0/120=0.067 -> Wide field)
    #    M57 (1.4/120=0.012 -> Wide field)
    _, fov_all = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(fov_width_arcmin=120.0, fov_height_arcmin=80.0),
        imaged_lookup=lookup,
    )
    labels_by_name = {t.sky_object.name: t.fov_fit_label for t in fov_all}
    assert labels_by_name["M33"] == "Ideal fit"
    assert labels_by_name["M45"] == "Good fit"
    assert labels_by_name["M31"] == "Tight / Mosaic"
    assert labels_by_name["M27"] == "Wide field"
    assert labels_by_name["M57"] == "Wide field"

    _, fov_only = plan_tonight_targets(
        all_objs, latitude_deg=41.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(
            fov_width_arcmin=120.0, fov_height_arcmin=80.0, fov_fit_only=True
        ),
        imaged_lookup=lookup,
    )
    assert {t.sky_object.name for t in fov_only} == {"M33", "M45"}

    # 6. All 6 sort_mode orders
    for mode in ("best", "peak_alt", "transit", "longest_window", "brightest", "fov_fit"):
        _, sorted_targets = plan_tonight_targets(
            all_objs,
            latitude_deg=41.0,
            longitude_deg=0.0,
            observation_time_utc=obs,
            criteria=SkyAtlasPlannerCriteria(
                fov_width_arcmin=120.0, fov_height_arcmin=80.0, sort_mode=mode
            ),
            imaged_lookup=lookup,
        )
        assert len(sorted_targets) == 5
        if mode == "best":
            assert [t.score for t in sorted_targets] == sorted((t.score for t in sorted_targets), reverse=True)
        elif mode == "peak_alt":
            assert [t.peak_altitude_deg for t in sorted_targets] == sorted(
                (t.peak_altitude_deg for t in sorted_targets), reverse=True
            )
            assert sorted_targets[0].sky_object.name == "M31"
        elif mode == "transit":
            times = [t.transit_time_utc for t in sorted_targets]
            assert all(ts is not None for ts in times)
            assert times == sorted(times)
        elif mode == "longest_window":
            assert [t.observable_hours for t in sorted_targets] == sorted(
                (t.observable_hours for t in sorted_targets), reverse=True
            )
        elif mode == "brightest":
            mags = [t.sky_object.magnitude for t in sorted_targets]
            assert mags == sorted(mags)
            assert sorted_targets[0].sky_object.name == "M45"
        elif mode == "fov_fit":
            assert sorted_targets[0].sky_object.name == "M33"  # Ideal fit (0.59)
            assert sorted_targets[1].sky_object.name == "M45"  # Good fit (0.92)


def test_min_moon_separation_enforced_only_when_bright_moon_is_up() -> None:
    # Full Moon on 2025-01-13 22:27 UTC is in Gemini/Cancer around RA ~116°, Dec +25°
    near_moon = _make_dso("M44", "Open Cluster", 130.1, 19.67, magnitude=3.1, catalog="Messier", aliases=("M44",))
    far_from_moon = _make_dso("M31", "Spiral Galaxy", 10.68, 41.27, magnitude=3.4, catalog="Messier", aliases=("M31",))

    full_obs = datetime(2025, 1, 13, 22, 0, tzinfo=UTC)
    full_win, full_targets = plan_tonight_targets(
        (near_moon, far_from_moon),
        latitude_deg=41.0,
        longitude_deg=0.0,
        observation_time_utc=full_obs,
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=25.0, min_moon_separation_deg=45.0),
    )
    assert full_win.moon_illumination >= 0.95
    assert full_win.moon_max_altitude_deg > 40.0
    # M44 is ~15° from the Full Moon so it is excluded; M31 is >80° away so it survives!
    assert [t.sky_object.name for t in full_targets] == ["M31"]

    # Without separation filter, M44 has "High" Moon interference
    _, unfiltered_full = plan_tonight_targets(
        (near_moon,),
        latitude_deg=41.0,
        longitude_deg=0.0,
        observation_time_utc=full_obs,
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=25.0, min_moon_separation_deg=0.0),
    )
    assert len(unfiltered_full) == 1
    assert unfiltered_full[0].moon_separation_deg < 30.0
    assert unfiltered_full[0].moon_interference == "High"

    # New Moon on 2025-01-29: min_moon_separation_deg=170.0 must NOT filter out targets!
    new_obs = datetime(2025, 1, 29, 22, 0, tzinfo=UTC)
    new_win, new_targets = plan_tonight_targets(
        (near_moon, far_from_moon),
        latitude_deg=41.0,
        longitude_deg=0.0,
        observation_time_utc=new_obs,
        criteria=SkyAtlasPlannerCriteria(min_altitude_deg=25.0, min_moon_separation_deg=170.0),
    )
    assert new_win.moon_illumination < 0.05
    assert {t.sky_object.name for t in new_targets} == {"M44", "M31"}
    assert all(t.moon_interference == "Clear" for t in new_targets)


# ---------------------------------------------------------------------------
# Bortle class scoring sensitivity
# ---------------------------------------------------------------------------

def test_bortle_class_scoring_favors_bright_clusters_and_nebulae_over_faint_galaxies() -> None:
    # Place targets at identical RA/Dec (transiting high on a winter New Moon night) so
    # altitude, window duration, and Moon separation are 100% identical!
    ra_deg, dec_deg = 85.0, 35.0
    bright_cluster = _make_dso("NGC 9101", "Open Cluster", ra_deg, dec_deg, magnitude=5.2, catalog="NGC")
    bright_pn = _make_dso("NGC 9102", "Planetary Nebula", ra_deg + 0.5, dec_deg, magnitude=7.5, catalog="NGC")
    bright_emission = _make_dso("NGC 9103", "Emission Nebula", ra_deg + 1.0, dec_deg, magnitude=6.0, catalog="NGC")
    faint_galaxy = _make_dso("NGC 9104", "Spiral Galaxy", ra_deg + 1.5, dec_deg, magnitude=11.8, catalog="NGC")
    dark_nebula = _make_dso("Barnard 910", "Dark Nebula", ra_deg + 2.0, dec_deg, magnitude=11.5, catalog="Barnard")

    objs = (bright_cluster, bright_pn, bright_emission, faint_galaxy, dark_nebula)
    obs = datetime(2025, 12, 20, 22, 0, tzinfo=UTC)  # New Moon

    _, bortle2 = plan_tonight_targets(
        objs, latitude_deg=40.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(bortle_class=2),
        imaged_lookup=lambda _o: None,
    )
    _, bortle9 = plan_tonight_targets(
        objs, latitude_deg=40.0, longitude_deg=0.0, observation_time_utc=obs,
        criteria=SkyAtlasPlannerCriteria(bortle_class=9),
        imaged_lookup=lambda _o: None,
    )

    scores_b2 = {t.sky_object.name: t.score for t in bortle2}
    scores_b9 = {t.sky_object.name: t.score for t in bortle9}

    # Under Bortle 9, bright cluster / planetary nebula / emission nebula strongly outrank faint galaxy & dark nebula
    assert scores_b9["NGC 9101"] > scores_b9["NGC 9104"] + 15.0
    assert scores_b9["NGC 9102"] > scores_b9["NGC 9104"] + 10.0
    assert scores_b9["NGC 9103"] > scores_b9["NGC 9104"] + 10.0
    assert scores_b9["NGC 9101"] > scores_b9["Barnard 910"] + 15.0

    # Faint galaxy loses substantially more score going from Bortle 2 -> Bortle 9 than bright open cluster does
    galaxy_drop = scores_b2["NGC 9104"] - scores_b9["NGC 9104"]
    cluster_drop = scores_b2["NGC 9101"] - scores_b9["NGC 9101"]
    assert galaxy_drop > 6.0
    assert galaxy_drop > cluster_drop + 5.0


# ---------------------------------------------------------------------------
# Performance smoke test on full packaged Messier + NGC catalogs
# ---------------------------------------------------------------------------

def test_full_packaged_messier_and_ngc_catalog_performance_and_quality() -> None:
    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    assert len(objects) > 5000

    # Warm up subtype lookup table once (one-time gzip read at app startup), then time planner run
    obs = datetime(2025, 12, 15, 22, 0, tzinfo=UTC)
    plan_tonight_targets(
        objects[:50], latitude_deg=41.0, longitude_deg=-74.0,
        observation_time_utc=obs, timezone_name="America/New_York",
    )

    t0 = perf_counter()
    window, targets = plan_tonight_targets(
        objects,
        latitude_deg=41.0,
        longitude_deg=-74.0,
        elevation_m=50.0,
        observation_time_utc=obs,
        timezone_name="America/New_York",
        criteria=SkyAtlasPlannerCriteria(
            min_altitude_deg=30.0,
            min_dark_window_hours=1.0,
            bortle_class=4,
            limit=60,
        ),
    )
    elapsed = perf_counter() - t0

    assert elapsed < 0.5, f"Planner took {elapsed:.3f}s (expected < 0.5s)"
    assert isinstance(window, PlannerNightWindow)
    assert window.twilight_mode == "astronomical"
    assert len(targets) == 60
    assert all(isinstance(t, PlannedTarget) for t in targets)
    assert all(0.0 <= t.score <= 100.0 for t in targets)
    assert all(t.peak_altitude_deg >= 30.0 for t in targets)
    assert all(t.observable_hours >= 1.0 for t in targets)
    assert all(t.subtype_key in DEFAULT_PLANNER_DSO_SUBTYPES for t in targets)
    assert all(len(t.dark_altitude_curve) == 32 for t in targets)

    # Iconic winter showpieces (e.g., Orion, Pleiades, Andromeda, Double Cluster, Triangulum)
    # should appear in the top 60 without Messier/NGC duplicates (including M44 vs NGC 2632!)
    top_names = {t.sky_object.name for t in targets}
    assert any("Orion" in name or "M42" in name for name in top_names)
    assert any("Pleiades" in name or "M45" in name for name in top_names)
    assert not (any("Andromeda" in name for name in top_names) and "NGC 224" in top_names)
    assert not (any("Beehive" in name for name in top_names) and "NGC 2632" in top_names)


def test_southern_hemisphere_and_edge_cases() -> None:
    carina = _make_dso("Carina Nebula", "Emission Nebula", 161.265, -59.684, 1.0, "NGC", ("NGC 3372",))
    omega_cen = _make_dso("Omega Centauri", "Globular Cluster", 201.697, -47.48, 3.9, "NGC", ("NGC 5139",))
    m81 = _make_dso("Bode's Galaxy", "Spiral Galaxy", 148.888, 69.065, 6.9, "Messier", ("M81", "NGC 3031"))

    # Sydney (-33.9°S, +151.2°E) on a May autumn night: Carina & Omega Cen high, M81 never rises
    sydney_obs = datetime(2025, 5, 15, 11, 0, tzinfo=UTC)
    win_s, targets_s = plan_tonight_targets(
        (carina, omega_cen, m81),
        latitude_deg=-33.87,
        longitude_deg=151.21,
        observation_time_utc=sydney_obs,
        timezone_name="Australia/Sydney",
    )
    assert win_s.twilight_mode == "astronomical"
    assert {t.sky_object.name for t in targets_s} == {"Carina Nebula", "Omega Centauri"}
    assert all(t.peak_altitude_deg > 60.0 for t in targets_s)

    # Empty objects, limit=0, empty subtypes, naive datetime, and midnight-sun graceful fallback
    w_empty, t_empty = plan_tonight_targets(
        (), latitude_deg=40.0, longitude_deg=0.0, observation_time_utc=datetime(2025, 12, 15, 22, 0)
    )
    assert isinstance(w_empty, PlannerNightWindow)
    assert t_empty == ()

    _, t_zero = plan_tonight_targets(
        (m81,), latitude_deg=40.0, longitude_deg=0.0,
        observation_time_utc=datetime(2025, 12, 15, 22, 0, tzinfo=UTC),
        criteria=SkyAtlasPlannerCriteria(limit=0),
    )
    assert t_zero == ()

    _, t_no_types = plan_tonight_targets(
        (m81,), latitude_deg=40.0, longitude_deg=0.0,
        observation_time_utc=datetime(2025, 12, 15, 22, 0, tzinfo=UTC),
        criteria=SkyAtlasPlannerCriteria(enabled_subtypes=frozenset()),
    )
    assert t_no_types == ()

    # Midnight sun (Svalbard +78°N in June): still returns graceful response for circumpolar M81!
    win_arctic, targets_arctic = plan_tonight_targets(
        (m81,), latitude_deg=78.22, longitude_deg=15.63,
        observation_time_utc=datetime(2025, 6, 21, 22, 0, tzinfo=UTC),
        timezone_name="UTC",
    )
    assert win_arctic.twilight_mode == "daylight"
    assert len(targets_arctic) == 1
    assert targets_arctic[0].sky_object.name == "Bode's Galaxy"
    assert len(targets_arctic[0].dark_altitude_curve) == 32

