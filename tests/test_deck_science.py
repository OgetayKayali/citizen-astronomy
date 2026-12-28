from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from photometry_app.core.deck_reports import load_latest_deck_report, save_deck_report
from photometry_app.core.deck_science import (
    CHECK,
    FOLLOW_UP,
    UNLIKELY,
    DeckSearchReport,
    build_search_plan,
    run_deck_search,
    select_images,
)
from photometry_app.core.models import CatalogStar
from photometry_app.core.observation_deck import (
    index_deck_images,
    load_observation_deck_library,
    save_observation_deck_library,
    scan_observation_deck,
    set_observation_deck_exclusions,
    update_deck_images,
)
from photometry_app.core.settings import AppSettings
from photometry_app.core.solar_system import SolarSystemPrediction
from photometry_app.core.transient import search_transients_in_folder


RA, DEC, SCALE = 210.80, 54.35, 1.5
SIZE = 128
SUPERNOVA_XY = (84.0, 47.0)
_STARS = [(20, 25, 900), (100, 100, 1400), (64, 20, 700), (30, 96, 1100), (108, 30, 800), (15, 60, 950), (60, 110, 1250), (112, 66, 1000)]


def write_frame(path: Path, when: datetime, *, sources=(), seed: int = 0, band: str = "L", ra: float = RA, edit=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = fits.Header()
    header["IMAGETYP"] = "Light"
    header["OBJECT"] = "M 101"
    header["INSTRUME"] = "TestCam"
    header["FILTER"] = band
    header["EXPTIME"] = 300.0
    header["DATE-OBS"] = when.replace(tzinfo=None).isoformat()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = ra, DEC
    header["CRPIX1"] = header["CRPIX2"] = SIZE / 2
    header["CD1_1"], header["CD1_2"] = -SCALE / 3600, 0.0
    header["CD2_1"], header["CD2_2"] = 0.0, SCALE / 3600
    if edit:
        edit(header)
    y, x = np.mgrid[:SIZE, :SIZE]
    data = np.random.default_rng(seed).normal(200, 5, (SIZE, SIZE))
    for sx, sy, peak in (*_STARS, *sources):
        data += peak * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * 1.3**2))
    fits.writeto(path, data.astype(np.float32), header)
    return path


def sky_at(x: float, y: float) -> tuple[float, float]:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA, DEC]
    wcs.wcs.crpix = [SIZE / 2, SIZE / 2]
    wcs.wcs.cd = [[-SCALE / 3600, 0], [0, SCALE / 3600]]
    ra, dec = wcs.pixel_to_world_values(x, y)
    return float(ra), float(dec)


class FakeCatalog:
    def __init__(self, variables=()) -> None:
        self.variables = list(variables)
        self.cones: list[tuple[float, float, float]] = []

    def query_gaia_stars_limited(self, field, maximum_magnitude, progress_callback=None):
        return [CatalogStar("gaia-dr3", str(i), f"Gaia {i}", *sky_at(x, y), 12.0, False) for i, (x, y, _peak) in enumerate(_STARS)]

    def query_variable_stars(self, ra, dec, radius):
        self.cones.append((ra, dec, radius))
        if isinstance(self.variables, Exception):
            raise self.variables
        return self.variables


class FakeAsteroids:
    def __init__(self, bodies=(), error: Exception | None = None) -> None:
        self.bodies, self.error, self.calls = list(bodies), error, []

    def query_predictions(self, field, when, **_options):
        self.calls.append(when)
        if self.error:
            raise self.error
        return self.bodies


class DeckScienceCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "Astro"
        # Before any settings load: tests must never see the developer's own settings.
        environment = patch.dict(os.environ, {
            "CITIZEN_PHOTOMETRY_OBSERVATION_DECK_PATH": str(self.base / "deck" / "deck.json"),
            "CITIZEN_PHOTOMETRY_CONFIG_PATH": str(self.base / "settings.json"),
            "CITIZEN_PHOTOMETRY_STATE_PATH": str(self.base / "state.json"),
            "CITIZEN_PHOTOMETRY_TRAINING_DB": str(self.base / "training.sqlite3"),
        })
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = AppSettings.from_root(self.base / "work")
        self.settings.wcs_sanity_check_enabled = False

    def nights(self, peaks, *, per_night: int = 2, folder: str = "M101", band: str = "L", ra: float = RA) -> None:
        start = datetime(2025, 3, 1, 23, 50, tzinfo=UTC)
        for night, peak in enumerate(peaks):
            for index in range(per_night):
                write_frame(
                    self.root / folder / "Lights" / f"{band}_{night}_{index}.fits",
                    start + timedelta(days=5 * night, minutes=15 * index),
                    sources=[(*SUPERNOVA_XY, peak)] if peak else [],
                    seed=1000 * night + index + (500 if band != "L" else 0),
                    band=band, ra=ra,
                )

    def plan(self, **options):
        return build_search_plan(scan_observation_deck(self.root).counted(), **options)

    def search(self, plan=None, *, catalog=None, asteroids=None, **options):
        plan = plan or self.plan()
        return run_deck_search(
            plan.series, self.settings, catalog_service=catalog or FakeCatalog(), asteroid_service=asteroids or FakeAsteroids(), **options
        )


class PlanTest(DeckScienceCase):
    def test_one_night_across_utc_midnight_is_not_two_nights(self) -> None:
        self.nights([0])

        library = scan_observation_deck(self.root)
        plan = build_search_plan(library.counted())

        self.assertEqual(len({image.observation_date for image in library.images}), 2)
        self.assertEqual(plan.series, ())
        self.assertIn("one night only", plan.skipped[0].reason)

    def test_groups_by_sky_position_not_by_folder(self) -> None:
        self.nights([0, 0], folder="M101")
        for path in sorted((self.root / "M101" / "Lights").glob("L_1_*")):
            target = self.root / "Pinwheel spring" / path.name
            target.parent.mkdir(exist_ok=True)
            path.rename(target)
        self.nights([0, 0], folder="M51", ra=RA - 8)

        plan = self.plan()

        self.assertEqual(sorted(item.folders for item in plan.series), [("M101", "Pinwheel spring"), ("M51",)])
        self.assertTrue(all(item.night_count == 2 for item in plan.series))

    def test_filters_are_compared_separately_and_frames_are_capped(self) -> None:
        self.nights([0] * 5, per_night=6)
        self.nights([0] * 2, band="R")

        plan = self.plan(frames_per_night=3, max_frames=10)

        self.assertEqual([(item.filter_name, item.night_count, len(item.frames)) for item in plan.series], [("L", 5, 10), ("R", 2, 4)])
        self.assertEqual(plan.series[0].available_frames, 30)
        self.assertEqual({path.name.split("_")[1] for path in plan.series[0].frames}, {"0", "1", "2", "3", "4"})

    def test_says_why_images_cannot_be_compared(self) -> None:
        start = datetime(2025, 3, 1, tzinfo=UTC)

        def bayer(header):
            header["BAYERPAT"] = "RGGB"

        def unsolved(header):
            for key in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
                del header[key]

        for night in range(2):
            write_frame(self.root / "Color" / f"{night}.fits", start + timedelta(days=night), band="OSC", edit=bayer)
            write_frame(self.root / "Unsolved" / f"{night}.fits", start + timedelta(days=night), edit=unsolved)

        reasons = {item.target: item.reason for item in self.plan().skipped}

        self.assertIn("Prepare OSC", reasons["Color"])
        self.assertIn("Plate-solve", reasons["Unsolved"])

    def test_excluded_images_and_filters_narrow_the_plan(self) -> None:
        self.nights([0, 0])
        library = scan_observation_deck(self.root)
        self.assertEqual(len(select_images(library, targets=["Messier 101"])), 4)
        self.assertEqual(select_images(library, targets=["M10"]), ())
        self.assertEqual(len(select_images(library, date_from=date(2025, 3, 5))), 2)
        self.assertEqual(select_images(library, filters=["Ha"]), ())
        second = [image.path for image in library.images if "L_1_" in image.path.name]
        library, _changed = set_observation_deck_exclusions(library, second, excluded=True)
        self.assertEqual(build_search_plan(library.counted()).series, ())

    def test_series_ids_are_stable_and_unknown_ones_are_refused(self) -> None:
        self.nights([0, 0])
        plan = self.plan()
        self.assertEqual(plan.series[0].series_id, self.plan().series[0].series_id)
        self.assertEqual(plan.select([plan.series[0].series_id]), plan.series)
        with self.assertRaises(KeyError):
            plan.select(["made-up"])

    def test_sky_fields_survive_saving_and_old_libraries_are_indexed_later(self) -> None:
        self.nights([0, 0])
        library = scan_observation_deck(self.root)
        path = save_observation_deck_library(library, self.base / "deck.json")
        self.assertEqual(load_observation_deck_library(path), library)

        import json
        payload = json.loads(path.read_text(encoding="utf-8"))
        for image in payload["images"]:
            for key in ("ra_deg", "dec_deg", "pixel_scale_arcsec", "observed_at", "is_mosaic", "sky_indexed"):
                del image[key]
        path.write_text(json.dumps(payload), encoding="utf-8")
        old = load_observation_deck_library(path)
        self.assertEqual(build_search_plan(old.counted()).series, ())
        self.assertEqual(update_deck_images(old, index_deck_images(old.images)), library)


class RunTest(DeckScienceCase):
    def test_finds_a_supernova_that_stays_for_several_nights(self) -> None:
        self.nights([0, 0, 400, 300])
        before = {path: path.read_bytes() for path in self.root.rglob("*.fits")}
        asteroids = FakeAsteroids()

        outcome = self.search(asteroids=asteroids, galaxy_lookup=lambda ra, dec: "M101, 1.0′ from its center")

        best = outcome.report.candidates[0]
        self.assertEqual((best.grade, best.behavior, best.bright_nights), (FOLLOW_UP, "appeared", 2), best)
        ra, dec = sky_at(*SUPERNOVA_XY)
        self.assertAlmostEqual(best.ra_deg, ra, places=3)
        self.assertAlmostEqual(best.dec_deg, dec, places=3)
        self.assertEqual(best.nearest_galaxy, "M101, 1.0′ from its center")
        self.assertEqual(sum(item.grade == FOLLOW_UP for item in outcome.report.candidates), 1)
        self.assertEqual(asteroids.calls, [])
        self.assertIn(best.series_id, outcome.results)
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*.fits")}, before)

    def test_quiet_field_reports_nothing_to_follow_up(self) -> None:
        self.nights([0, 0, 0])
        report = self.search().report
        self.assertEqual([item for item in report.candidates if item.grade != UNLIKELY], [])
        self.assertEqual((report.status, report.series[0].status, report.series[0].solved_frames), ("completed", "searched", 6))

    def test_known_variable_star_is_ruled_out(self) -> None:
        self.nights([0, 0, 400, 300])
        star = CatalogStar("vsx", "1", "V1 UMa", *sky_at(*SUPERNOVA_XY), 15.0, True)
        best = self.search(catalog=FakeCatalog([star])).report.candidates[0]
        self.assertEqual(best.grade, UNLIKELY)
        self.assertIn("V1 UMa", " ".join(best.reasons))

    def test_failed_catalog_check_never_gives_the_top_grade(self) -> None:
        self.nights([0, 0, 400, 300])
        catalog = FakeCatalog()
        catalog.variables = OSError("offline")
        report = self.search(catalog=catalog).report
        self.assertEqual(report.candidates[0].grade, CHECK)
        self.assertIn("could not be checked", " ".join(report.series[0].notes))

    def test_one_night_event_is_checked_against_asteroids(self) -> None:
        self.nights([0, 400, 0])
        ra, dec = sky_at(*SUPERNOVA_XY)
        body = SolarSystemPrediction("(4) Vesta", "asteroid", "MB", ra, dec + 5 / 3600, 8.0, None, None)

        known = self.search(asteroids=FakeAsteroids([body])).report.candidates[0]
        clear = self.search(asteroids=FakeAsteroids()).report.candidates[0]
        failed = self.search(asteroids=FakeAsteroids(error=OSError("offline"))).report

        self.assertEqual(known.grade, UNLIKELY)
        self.assertIn("Vesta", " ".join(known.reasons))
        self.assertEqual(clear.grade, CHECK)
        self.assertIn("could not be checked", " ".join(failed.candidates[0].reasons))
        self.assertIn("did not answer", " ".join(failed.notes))

    def test_repeated_brightening_is_not_a_supernova(self) -> None:
        self.nights([0, 400, 0, 400, 0])
        best = self.search().report.candidates[0]
        self.assertEqual((best.grade, best.behavior), (UNLIKELY, "varies"))

    def test_images_are_never_offered_for_upload(self) -> None:
        self.nights([0, 0])
        self.settings.astrometry_api_key = "secret"
        seen = []

        def engine(root, settings, **options):
            seen.append((settings.astrometry_api_key, options.get("astrometry_client_factory")))
            return search_transients_in_folder(root, settings, **options)

        self.search(engine=engine)
        self.assertEqual(seen, [("", None)])
        self.assertEqual(self.settings.astrometry_api_key, "secret")

    def test_one_failing_field_does_not_lose_the_others(self) -> None:
        self.nights([0, 0, 400, 300], folder="M101")
        self.nights([0, 0], folder="M51", ra=RA - 8)

        def engine(root, settings, **options):
            if "M51" in str(root):
                raise ValueError("broken file")
            return search_transients_in_folder(root, settings, **options)

        report = self.search(engine=engine).report
        self.assertEqual({item.target: item.status for item in report.series}, {"M101": "searched", "M51": "failed"})
        self.assertEqual(report.candidates[0].grade, FOLLOW_UP)

    def test_stopping_keeps_finished_fields_and_names_the_rest(self) -> None:
        self.nights([0, 0, 0], folder="M101")
        self.nights([0, 0], folder="M51", ra=RA - 8)
        finished = []

        def engine(root, settings, **options):
            finished.append(root)
            return search_transients_in_folder(root, settings, **{**options, "cancel_callback": lambda: False})

        report = self.search(engine=engine, cancelled=lambda: bool(finished)).report
        self.assertEqual((report.status, len(report.series), report.not_searched), ("stopped", 1, ["M51 L"]))

    def test_reports_round_trip(self) -> None:
        self.nights([0, 0, 400, 300])
        report = self.search().report
        folder = self.base / "reports"
        self.assertIsNone(load_latest_deck_report(folder))
        save_deck_report(report, folder)
        self.assertEqual(load_latest_deck_report(folder), report)
        self.assertIsInstance(load_latest_deck_report(folder), DeckSearchReport)


if __name__ == "__main__":
    unittest.main()
