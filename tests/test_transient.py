from __future__ import annotations

import csv
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from photometry_app.core.models import CatalogStar, PlateSolveResult, WcsStatus
from photometry_app.core.settings import AppSettings
from photometry_app.core.transient_export import export_transient_curves
from photometry_app.core.transient import (
    TransientSourceDetection, _contrasts, _gaia_offset_warning, _group_detections, search_transients_in_folder,
)
from photometry_app.core.wcs import extract_solved_field


class FakeCatalogService:
    def __init__(self, stars: list[CatalogStar]) -> None:
        self._stars = list(stars)
        self.full_field_calls: list[object] = []
        self.limited_field_calls: list[tuple[object, float]] = []

    def query_gaia_stars(self, solved_field, progress_callback=None) -> list[CatalogStar]:
        self.full_field_calls.append(solved_field)
        return list(self._stars)

    def query_gaia_stars_limited(self, solved_field, maximum_magnitude: float, progress_callback=None) -> list[CatalogStar]:
        self.limited_field_calls.append((solved_field, maximum_magnitude))
        return list(self._stars)


class FakeAstrometryClient:
    def __init__(self, solved_header: fits.Header) -> None:
        self.solved_header = solved_header
        self.calls: list[Path] = []

    def solve_file(self, fits_path: Path, cache_dir: Path, timeout_seconds: int = 300, hints: object = None) -> PlateSolveResult:
        self.calls.append(fits_path)
        cache_dir.mkdir(parents=True, exist_ok=True)
        solved_path = cache_dir / f"{fits_path.stem}_solved.fits"
        fits.PrimaryHDU(data=np.zeros((64, 64), dtype=np.float32), header=self.solved_header).writeto(solved_path, overwrite=True)
        return PlateSolveResult(
            source_path=fits_path,
            status=WcsStatus.SOLVED,
            solved_field=extract_solved_field(self.solved_header, 64, 64, solved_path),
            reasons=[],
        )


class TransientFinderTest(unittest.TestCase):
    def test_coordinate_warning_requires_a_coherent_shift_and_distinct_bright_stars(self):
        sky = SkyCoord(ra=(359.9998 + np.arange(16) / 100) % 360, dec=np.full(16, 60.), unit="deg")
        ref = SkyCoord(ra=sky.ra.deg + 6 / 3600, dec=sky.dec.deg, unit="deg")
        ids = np.arange(len(sky))
        distances = sky.separation(ref).arcsec
        snr = np.full(len(sky), 20.)
        self.assertAlmostEqual(_gaia_offset_warning(sky, ref, ids, distances, snr), 3., places=4)
        self.assertIsNone(_gaia_offset_warning(sky, ref, ids % 5, distances, snr))
        self.assertIsNone(_gaia_offset_warning(sky, ref, ids, distances, snr / 2))
        self.assertIsNone(_gaia_offset_warning(sky, sky, ids, distances * 0, snr))
        scatter = SkyCoord(ra=sky.ra.deg, dec=sky.dec.deg + np.linspace(-3, 4, len(sky))/3600, unit="deg")
        self.assertIsNone(_gaia_offset_warning(sky, scatter, ids, sky.separation(scatter).arcsec, snr))

    def test_search_retains_variable_uncataloged_source_and_suppresses_static_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            header = self._wcs_header(datetime(2026, 4, 27, 3, 0, tzinfo=UTC))
            known_ra, known_dec = self._sky_at_pixel(header, 20.0, 25.0)
            known_star = CatalogStar("gaia-dr3", "known", "Known Gaia", known_ra, known_dec, 12.0, False)
            for index in range(2):
                sources = [(20.0, 25.0, 850.0), (35.0, 38.0, 720.0)]
                if index == 1:
                    sources.append((41.0, 30.0, 900.0))
                data = self._image_with_sources(sources, seed=index)
                frame_header = header.copy()
                frame_header["DATE-OBS"] = (datetime(2026, 4, 27, 3, 0, tzinfo=UTC) + timedelta(minutes=index)).isoformat()
                fits.PrimaryHDU(data=data, header=frame_header).writeto(root_path / f"frame_{index + 1}.fits")
            settings = self._settings(root_path)
            catalog_service = FakeCatalogService([known_star])

            result = search_transients_in_folder(
                root_path,
                settings,
                catalog_service=catalog_service,
                min_frame_count=2,
                detection_sigma=8.0,
            )

            self.assertEqual(len(catalog_service.full_field_calls), 0)
            self.assertEqual(len(catalog_service.limited_field_calls), 1)
            self.assertEqual(catalog_service.limited_field_calls[0][1], 18.0)
            self.assertEqual(result.total_files, 2)
            self.assertEqual(result.solved_frame_count, 2)
            self.assertEqual(len(result.candidates), 1)
            candidate = result.candidates[0]
            self.assertEqual(candidate.frame_count, 1)
            self.assertEqual(candidate.detection_count, 1)
            self.assertEqual(len(candidate.blink_paths), 2)
            self.assertGreater(candidate.median_snr, 100.0)
            self.assertGreater(candidate.variability_snr, 10.0)
            transient_ra, transient_dec = self._sky_at_pixel(header, 41.0, 30.0)
            self.assertAlmostEqual(candidate.ra_deg, transient_ra, places=3)
            self.assertAlmostEqual(candidate.dec_deg, transient_dec, places=3)

    def test_search_uses_astrometry_fallback_for_unsolved_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            solved_header = self._wcs_header(datetime(2026, 4, 27, 4, 0, tzinfo=UTC))
            for index in range(2):
                header = fits.Header()
                header["DATE-OBS"] = (datetime(2026, 4, 27, 4, 0, tzinfo=UTC) + timedelta(minutes=index)).isoformat()
                header["EXPTIME"] = 60.0
                sources = [(36.0, 32.0, 700.0)] if index == 1 else []
                data = self._image_with_sources(sources, seed=index + 10)
                fits.PrimaryHDU(data=data, header=header).writeto(root_path / f"unsolved_{index + 1}.fits")
            settings = self._settings(root_path)
            settings.astrometry_api_key = "fake-key"
            fake_client = FakeAstrometryClient(solved_header)
            catalog_service = FakeCatalogService([])

            result = search_transients_in_folder(
                root_path,
                settings,
                catalog_service=catalog_service,
                astrometry_client_factory=lambda _api_key: fake_client,
                min_frame_count=2,
                detection_sigma=8.0,
            )

            self.assertEqual(len(catalog_service.full_field_calls), 0)
            self.assertEqual(len(catalog_service.limited_field_calls), 1)
            self.assertEqual(len(fake_client.calls), 2)
            self.assertEqual(result.solved_frame_count, 2)
            self.assertEqual(result.astrometry_solved_count, 2)
            self.assertEqual(len(result.candidates), 1)
            self.assertTrue(all(frame.solved_via_astrometry for frame in result.frame_results))

    def test_roi_margin_excludes_corner_artifact_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            header = self._wcs_header(datetime(2026, 4, 27, 5, 0, tzinfo=UTC))
            for index in range(2):
                sources = [(8.0, 8.0, 900.0)] if index == 1 else []
                data = self._image_with_sources(sources, seed=index + 20)
                frame_header = header.copy()
                frame_header["DATE-OBS"] = (datetime(2026, 4, 27, 5, 0, tzinfo=UTC) + timedelta(minutes=index)).isoformat()
                fits.PrimaryHDU(data=data, header=frame_header).writeto(root_path / f"corner_{index + 1}.fits")
            settings = self._settings(root_path)

            result = search_transients_in_folder(
                root_path,
                settings,
                catalog_service=FakeCatalogService([]),
                min_frame_count=2,
                detection_sigma=8.0,
                edge_margin_fraction=0.20,
            )

            self.assertEqual(len(result.candidates), 0)

    def _series(self, folder: Path, amplitudes, *, bands=None, exposures=None, edit=None, **options):
        start = datetime(2026, 4, 27, 3, 0, tzinfo=UTC)
        for i, amplitude in enumerate(amplitudes):
            header = self._wcs_header(start + timedelta(minutes=i))
            header["FWHM"] = (2.71, "PSF width in pixels")
            if bands is not None:
                header["FILTER"] = bands[i]
            if exposures is not None:
                header["EXPTIME"] = exposures[i]
            data = self._image_with_sources([(32, 32, amplitude)], seed=i+40)
            if edit:
                edit(i, data, header)
            fits.writeto(folder / f"{i}.fits", data, header)
        return search_transients_in_folder(folder, self._settings(folder),
                                           catalog_service=FakeCatalogService([]), **options)

    def test_forced_curve_keeps_nondetections_and_dimmer_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [4, 0, 0, 0], min_frame_count=4)
            self.assertEqual(len(result.candidates), 1)
            candidate = result.candidates[0]
            self.assertEqual(candidate.frame_count, 1)
            self.assertEqual(candidate.filter_name, "L")
            self.assertGreaterEqual(candidate.confirmation_snr, 3)
            self.assertEqual([m.source_path for m in candidate.measurements], list(candidate.blink_paths))
            self.assertEqual(len(candidate.measurements), 4)
            self.assertGreater(candidate.measurements[0].flux, 20)
            self.assertTrue(all(m.flux_uncertainty > 0 for m in candidate.measurements))
            self.assertTrue(all(m.snr < 5 for m in candidate.measurements[1:]))

    def test_export_includes_every_forced_epoch_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self._series(root, [0, 200, 0])
            result.frame_results[1].gaia_offset_arcsec = 3.21
            target = root / "measurements.csv"
            self.assertEqual(export_transient_curves(result, target), 3)
            with target.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["file"] for r in rows], ["0.fits", "1.fits", "2.fits"])
            self.assertEqual([r["peak_detected"] for r in rows], ["0", "1", "0"])
            self.assertEqual([r["gaia_offset_warning_arcsec"] for r in rows], ["", "3.21", ""])
            self.assertEqual(float(rows[1]["relative_flux"]), result.candidates[0].measurements[1].flux)
            self.assertEqual(float(rows[1]["fwhm_px"]), 2.71)
            self.assertTrue(rows[0]["date_obs_utc"].endswith("+00:00"))

    def test_high_detection_threshold_does_not_cap_flash_snr(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [0, 300], detection_sigma=50)
            self.assertEqual(len(result.candidates), 1)
            self.assertEqual(result.candidates[0].frame_count, 1)

    def test_no_comparison_across_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [20, 300, 20, 300], bands=["g", "r"]*2)
            self.assertFalse(result.candidates)
            self.assertIn("filters separately", result.report_text)
        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [0, 300, 20, 300], bands=["g", "r"]*2)
            self.assertEqual([c.filter_name for c in result.candidates], ["g"])
            self.assertEqual([p.name for p in result.candidates[0].blink_paths], ["0.fits", "2.fits"])

    def test_sparse_exposure_scaling_handles_unknown_and_count_rates(self):
        for flux, exposures, rate in [([40, 120], [10, 30], False),
                                      ([40, 40], [60, None], False),
                                      ([40, 40], [60, 5], True)]:
            with self.subTest(exposures=exposures), tempfile.TemporaryDirectory() as tmp:
                def edit(i, data, header):
                    if rate:
                        header["BUNIT"] = "ADU/s"

                result = self._series(Path(tmp), flux, exposures=exposures, edit=edit)
                self.assertFalse(result.candidates, result.report_text)
                self.assertAlmostEqual(result.frame_results[1].relative_scale, flux[1]/flux[0])

    def test_ensemble_corrects_transparency_without_hiding_a_real_change(self):
        def edit(i, data, header):
            yy, xx = np.indices(data.shape)
            for x, y in [(14, 14), (49, 14), (14, 49), (49, 49)]:
                data += (1 + i) * 100 * np.exp(-((xx-x)**2 + (yy-y)**2) / (2 * 1.15**2))

        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [0, 100, 150], edit=edit)
            self.assertEqual(len(result.candidates), 1)
            self.assertGreaterEqual(result.frame_results[2].comparison_count, 4)
            self.assertAlmostEqual(result.frame_results[2].relative_scale /
                                   result.frame_results[0].relative_scale, 3, delta=.05)

    def test_bad_pixels_saturation_and_impulses_are_not_flux_changes(self):
        for kind in ["nan", "column", "saturated", "impulse"]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                def edit(i, data, header):
                    if i != 1:
                        return
                    if kind == "nan":
                        data[32, 32] = np.nan
                    elif kind == "column":
                        data[:, 32] = 0
                    elif kind == "saturated":
                        header["SATURATE"] = 300
                        data[31:34, 31:34] = 350
                    else:
                        data[32, 32] += 2000
                        data[18, 18] += 4000

                result = self._series(Path(tmp), [30, 30, 30], edit=edit)
                self.assertFalse(result.candidates, result.report_text)
                self.assertFalse(any(n.startswith("Skipped") for n in result.notes))

    def test_minimum_counts_usable_frames_and_cancel_during_measurement(self):
        def edit(i, data, header):
            if i == 2:
                data[32, 32] = np.nan

        with tempfile.TemporaryDirectory() as tmp:
            result = self._series(Path(tmp), [0, 100, 0], edit=edit, min_frame_count=3)
            self.assertFalse(result.candidates)
        messages = []
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "cancelled"):
            self._series(Path(tmp), [0, 100, 0], progress_callback=messages.append,
                         cancel_callback=lambda: any("[Measure" in s for s in messages))

    def test_change_contrasts_have_sign_and_use_a_disjoint_reference(self):
        flux = np.array([[0., 20.], [0., np.nan], [10., 0.], [10., 0.]])
        scores = _contrasts(flux, np.ones_like(flux))
        self.assertAlmostEqual(scores[-1, 0], -10)
        self.assertAlmostEqual(scores[0, 1], 20/np.sqrt(1.5))
        self.assertEqual(scores[1, 1], 0)

    def test_grouping_wraps_ra_and_does_not_chain_a_trail(self):
        detections = [TransientSourceDetection(Path(str(i)), None, 0, 0, (359.9999+i/3600) % 360,
                                              0, 20-i, 1, 1) for i in range(4)]
        groups = _group_detections(detections, grouping_radius_arcsec=1.1)
        self.assertEqual([len(group.detections) for group in groups], [2, 2])
        self.assertLess(groups[0].center()[0], .001)

    def test_fk5_equinox_wcs_does_not_crash_gaia_offset_warning(self) -> None:
        header = self._wcs_header(datetime(2026, 4, 27, 3, 0, tzinfo=UTC))
        header["EQUINOX"] = 2000.0
        wcs = WCS(header)
        xs = np.linspace(10.0, 54.0, 16)
        ys = np.linspace(12.0, 52.0, 16)
        # Converting FK5(equinox=2000) -> ICRS retains an extra equinox attribute on SkyCoord.
        sky = wcs.pixel_to_world(xs, ys).icrs
        matched = SkyCoord(sky.ra.deg + 3.0 / 3600.0, sky.dec.deg, unit="deg", frame="icrs")
        offset = _gaia_offset_warning(
            sky,
            matched,
            np.arange(len(xs)),
            sky.separation(matched).arcsec,
            np.full(len(xs), 30.0),
        )
        self.assertIsNotNone(offset)
        assert offset is not None
        self.assertGreater(offset, 2.0)

    def test_detect_peaks_prefers_egain_over_gain(self) -> None:
        from photometry_app.core.transient_photometry import detect_peaks

        data = self._image_with_sources([(32.0, 32.0, 500.0)], seed=77)
        header = fits.Header()
        header["EGAIN"] = 0.8
        header["GAIN"] = 139.0
        profile, _ = detect_peaks(data, header=header, fallback_fwhm=3.0, threshold=5.0, margin=4, limit=100)
        self.assertAlmostEqual(profile.gain or 0.0, 0.8, places=6)

        header_only_egain = fits.Header()
        header_only_egain["EGAIN"] = 0.8
        profile_only_egain, _ = detect_peaks(data, header=header_only_egain, fallback_fwhm=3.0, threshold=5.0, margin=4, limit=100)
        self.assertAlmostEqual(profile_only_egain.gain or 0.0, 0.8, places=6)

    def test_transient_finder_rejects_rotated_embedded_wcs_via_sanity_and_resolves(self) -> None:
        from photometry_app.core.wcs import celestial_wcs

        width, height = 220, 220
        true_header = fits.Header()
        true_header["DATE-OBS"] = datetime(2026, 4, 27, 6, 0, tzinfo=UTC).isoformat()
        true_header["EXPTIME"] = 60.0
        true_header["FILTER"] = "R"
        true_header["CTYPE1"] = "RA---TAN"
        true_header["CTYPE2"] = "DEC--TAN"
        true_header["CRVAL1"] = 118.57
        true_header["CRVAL2"] = 22.17
        true_header["CRPIX1"] = 110.0
        true_header["CRPIX2"] = 110.0
        true_header["CDELT1"] = -1.0 / 3600.0
        true_header["CDELT2"] = 1.0 / 3600.0
        true_header["CROTA1"] = 0.0
        true_header["CROTA2"] = 0.0
        true_wcs = celestial_wcs(true_header)

        bad_header = true_header.copy()
        # Rotate embedded WCS by 8 deg so stars are severely misregistered against Gaia.
        bad_header["CROTA1"] = 8.0
        bad_header["CROTA2"] = 8.0

        rng = np.random.default_rng(20261226)
        star_xy = [
            (x, y)
            for x in range(55, 175, 28)
            for y in range(55, 175, 28)
        ]
        gaia_stars: list[CatalogStar] = []
        for idx, (sx, sy) in enumerate(star_xy):
            world = true_wcs.pixel_to_world(sx, sy)
            gaia_stars.append(
                CatalogStar("gaia-dr3", f"s-{idx}", f"Star {idx}", float(world.ra.deg), float(world.dec.deg), 12.0 + idx * 0.05, False)
            )

        class SanityCatalogService:
            def query_gaia_stars_limited(self, solved_field, maximum_magnitude, **_kwargs):
                return list(gaia_stars)

        class SizedFakeAstrometryClient:
            def __init__(self, solved_header: fits.Header) -> None:
                self.solved_header = solved_header
                self.calls: list[Path] = []

            def solve_file(self, fits_path: Path, cache_dir: Path, timeout_seconds: int = 300, hints: object = None, **_kwargs) -> PlateSolveResult:
                self.calls.append(fits_path)
                cache_dir.mkdir(parents=True, exist_ok=True)
                solved_path = cache_dir / f"{fits_path.stem}_solved.fits"
                fits.PrimaryHDU(data=np.zeros((height, width), dtype=np.float32), header=self.solved_header).writeto(solved_path, overwrite=True)
                return PlateSolveResult(
                    source_path=fits_path,
                    status=WcsStatus.SOLVED,
                    solved_field=extract_solved_field(self.solved_header, width, height, solved_path),
                    reasons=[],
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            yy, xx = np.indices((height, width))
            for frame_idx in range(2):
                image = rng.normal(150.0, 2.0, size=(height, width)).astype(np.float32)
                for sx, sy in star_xy:
                    image += 1200.0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4 ** 2))
                if frame_idx == 1:
                    image += 1500.0 * np.exp(-((xx - 110.0) ** 2 + (yy - 110.0) ** 2) / (2.0 * 1.4 ** 2))
                frame_header = bad_header.copy()
                frame_header["DATE-OBS"] = (datetime(2026, 4, 27, 6, 0, tzinfo=UTC) + timedelta(minutes=frame_idx)).isoformat()
                fits.PrimaryHDU(data=image, header=frame_header).writeto(root_path / f"rot_{frame_idx + 1}.fits")

            settings = self._settings(root_path)
            settings.astrometry_api_key = "fake-key"
            fake_client = SizedFakeAstrometryClient(true_header)
            result = search_transients_in_folder(
                root_path,
                settings,
                catalog_service=SanityCatalogService(),
                astrometry_client_factory=lambda _api_key: fake_client,
                min_frame_count=2,
                detection_sigma=8.0,
            )

            self.assertEqual(result.solved_frame_count, 2)
            self.assertEqual(len(fake_client.calls), 2, msg=result.report_text)
            self.assertTrue(all(frame.wcs_path != frame.source_path for frame in result.frame_results))
            self.assertEqual(len(result.candidates), 1, msg=result.report_text)

    def _settings(self, root_path: Path) -> AppSettings:
        settings = AppSettings.from_root(root_path)
        settings.cache_dir = root_path / "cache"
        return settings

    def _wcs_header(self, timestamp: datetime) -> fits.Header:
        header = fits.Header()
        header["DATE-OBS"] = timestamp.isoformat()
        header["EXPTIME"] = 60.0
        header["FILTER"] = "L"
        header["OBJECT"] = "Transient Field"
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRVAL1"] = 100.0
        header["CRVAL2"] = 20.0
        header["CRPIX1"] = 32.0
        header["CRPIX2"] = 32.0
        header["CD1_1"] = -1.0 / 3600.0
        header["CD1_2"] = 0.0
        header["CD2_1"] = 0.0
        header["CD2_2"] = 1.0 / 3600.0
        return header

    def _sky_at_pixel(self, header: fits.Header, x: float, y: float) -> tuple[float, float]:
        sky = WCS(header).pixel_to_world(x, y)
        return float(sky.ra.deg), float(sky.dec.deg)

    def _image_with_sources(self, sources: list[tuple[float, float, float]], *, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        image = rng.normal(100.0, 1.0, size=(64, 64)).astype(np.float32)
        yy, xx = np.indices(image.shape)
        for x, y, amplitude in sources:
            image += amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.15 ** 2))
        return image.astype(np.float32)


if __name__ == "__main__":
    unittest.main()
