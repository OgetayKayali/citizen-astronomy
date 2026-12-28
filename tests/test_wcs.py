from __future__ import annotations

import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests

from astropy.io import fits
from astropy.io.fits import Header

from photometry_app.core.local_wcs import (
    MetadataWcsSeed,
    _DetectedSource,
    _fit_gaia_wcs,
    _gaia_wcs_fallback_query_attempts,
    _query_gaia_stars_for_wcs_fallback,
    _select_focused_wcs_match_sources,
    _select_wcs_match_sources,
    _should_retry_gaia_wcs_catalog_query,
    infer_metadata_wcs_seed,
    recover_wcs_racing_available_solvers,
    solve_wcs_from_metadata_and_gaia,
)
from photometry_app.core.models import CatalogStar, FileScanResult, ObservationMetadata, PlateSolveResult, SolvedField, WcsStatus
from photometry_app.core.wcs import (
    AstrometryNetClient,
    AstrometrySolveHints,
    WcsSolveCancelled,
    _prepare_plate_solve_input,
    celestial_wcs,
    infer_astrometry_solve_hints,
    scale_wcs_pixel_grid,
    validate_wcs,
)


class AstrometryNetClientTest(unittest.TestCase):
    def test_infer_metadata_wcs_seed_uses_pointing_and_optical_scale(self) -> None:
        header = Header()
        header["RA"] = 60.3992502709086
        header["DEC"] = 36.1313818033603
        header["FOCALLEN"] = 457.66134
        header["XPIXSZ"] = (3.76, "Pixel size including binning, X-axis (um)")
        header["YPIXSZ"] = (3.76, "Pixel size including binning, Y-axis (um)")
        header["XBINNING"] = 2
        header["YBINNING"] = 2

        seed = infer_metadata_wcs_seed(header, 6248, 4176)

        self.assertIsNotNone(seed)
        assert seed is not None
        self.assertAlmostEqual(seed.center_ra_deg, 60.3992502709086)
        self.assertAlmostEqual(seed.center_dec_deg, 36.1313818033603)
        self.assertAlmostEqual(seed.pixel_scale_x_arcsec, 1.6946, places=3)
        self.assertAlmostEqual(seed.pixel_scale_y_arcsec, 1.6946, places=3)
        self.assertEqual((seed.width, seed.height), (6248, 4176))

    def test_infer_metadata_wcs_seed_does_not_double_apply_nina_binning(self) -> None:
        header = Header()
        header["RA"] = 97.6344880776984
        header["DEC"] = 29.6913781086925
        header["FOCALLEN"] = 2939.0
        header["XPIXSZ"] = (7.52, "[um] Pixel X axis size")
        header["YPIXSZ"] = (7.52, "[um] Pixel Y axis size")
        header["XBINNING"] = 2
        header["YBINNING"] = 2
        header["SWCREATE"] = "N.I.N.A. 3.2.0.9001 (x64)"

        seed = infer_metadata_wcs_seed(header, 4784, 3194)

        self.assertIsNotNone(seed)
        assert seed is not None
        expected_scale = 206.26480624709636 * 7.52 / 2939.0
        self.assertAlmostEqual(seed.pixel_scale_x_arcsec, expected_scale, places=4)
        self.assertAlmostEqual(seed.pixel_scale_y_arcsec, expected_scale, places=4)
        self.assertAlmostEqual(seed.field_radius_deg, 0.5416, places=3)

    def test_gaia_wcs_fallback_attempts_tighten_magnitude_then_shrink_radius(self) -> None:
        attempts = _gaia_wcs_fallback_query_attempts(1.5)

        self.assertEqual(
            [(round(mag, 1), round(radius, 3)) for mag, radius, _label in attempts],
            [(14.0, 0.35), (12.5, 0.35), (15.5, 0.35), (14.0, 0.245), (14.0, 0.175)],
        )

    def test_gaia_wcs_fallback_retries_empty_vizier_with_brighter_then_smaller_field(self) -> None:
        field = SolvedField(
            center_ra_deg=259.97513,
            center_dec_deg=-35.87114,
            radius_deg=1.5103,
            width=6000,
            height=4000,
            wcs_path=Path("dense_field.fit"),
        )
        service = Mock()
        empty_parse = RuntimeError(
            "Failed to parse VIZIER result! Exception: Expecting value: line 1 column 1 (char 0)"
        )
        stars = [
            CatalogStar(
                catalog="gaia-dr3",
                source_id="1",
                name="1",
                ra_deg=259.97,
                dec_deg=-35.87,
                magnitude=11.0,
                is_variable=False,
            )
        ]
        service.query_gaia_stars_limited.side_effect = [empty_parse, empty_parse, empty_parse, empty_parse, stars]
        progress: list[str] = []

        result = _query_gaia_stars_for_wcs_fallback(service, field, progress_callback=progress.append)

        self.assertEqual(result, stars)
        self.assertEqual(service.query_gaia_stars_limited.call_count, 5)
        first_call = service.query_gaia_stars_limited.call_args_list[0]
        self.assertEqual(first_call.kwargs["maximum_magnitude"], 14.0)
        self.assertEqual(first_call.kwargs["row_limit"], 2500)
        self.assertEqual(first_call.kwargs["progress_label"], "WCS recovery field")
        self.assertAlmostEqual(first_call.args[0].radius_deg, 0.35, places=4)
        last_call = service.query_gaia_stars_limited.call_args_list[-1]
        self.assertEqual(last_call.kwargs["maximum_magnitude"], 14.0)
        self.assertAlmostEqual(last_call.args[0].radius_deg, 0.35 * 0.5, places=4)
        self.assertTrue(any("G <= 12.5" in message for message in progress))
        self.assertTrue(any("50% of capped search radius" in message for message in progress))
        self.assertTrue(_should_retry_gaia_wcs_catalog_query(empty_parse))

    def test_metadata_seeded_gaia_fit_recovers_rotation_and_parity(self) -> None:
        rng = np.random.default_rng(12345)
        width = 2000
        height = 1500
        scale_arcsec = 1.7
        rotation_rad = np.deg2rad(37.0)
        cosine = float(np.cos(rotation_rad))
        sine = float(np.sin(rotation_rad))

        true_wcs = celestial_wcs(Header())
        true_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        true_wcs.wcs.cunit = ["deg", "deg"]
        true_wcs.wcs.crval = [60.0, 36.0]
        true_wcs.wcs.crpix = [(width + 1) / 2.0, (height + 1) / 2.0]
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        true_wcs.wcs.cd = (scale_arcsec / 3600.0) * rotation @ np.diag([-1.0, 1.0])

        matched_pixels = np.column_stack(
            (
                rng.uniform(100.0, width - 100.0, 36),
                rng.uniform(100.0, height - 100.0, 36),
            )
        )
        world = true_wcs.pixel_to_world(matched_pixels[:, 0], matched_pixels[:, 1])
        gaia_stars = [
            CatalogStar(
                catalog="gaia-dr3",
                source_id=f"gaia-{index}",
                name=f"gaia-{index}",
                ra_deg=float(world[index].ra.deg),
                dec_deg=float(world[index].dec.deg),
                magnitude=8.0 + index * 0.1,
                is_variable=False,
            )
            for index in range(len(matched_pixels))
        ]
        detected_sources = [
            _DetectedSource(
                x=float(pixel[0] + rng.normal(0.0, 0.08)),
                y=float(pixel[1] + rng.normal(0.0, 0.08)),
                peak=float(50000 - index * 500),
            )
            for index, pixel in enumerate(matched_pixels)
        ]
        detected_sources.extend(
            _DetectedSource(
                x=float(rng.uniform(0.0, width)),
                y=float(rng.uniform(0.0, height)),
                peak=float(5000 - index),
            )
            for index in range(12)
        )
        seed = MetadataWcsSeed(
            center_ra_deg=60.03,
            center_dec_deg=35.98,
            pixel_scale_x_arcsec=scale_arcsec,
            pixel_scale_y_arcsec=scale_arcsec,
            width=width,
            height=height,
        )

        fitted = _fit_gaia_wcs(detected_sources, gaia_stars, seed)

        self.assertIsNotNone(fitted)
        assert fitted is not None
        fitted_wcs, match_count, rms_pixels = fitted
        fitted_x, fitted_y = fitted_wcs.world_to_pixel(world)
        fit_error = np.hypot(fitted_x - matched_pixels[:, 0], fitted_y - matched_pixels[:, 1])
        self.assertGreaterEqual(match_count, 30)
        self.assertLess(rms_pixels, 0.3)
        self.assertLess(float(np.median(fit_error)), 0.3)

    def test_metadata_seeded_gaia_fit_rejects_unrelated_star_fields(self) -> None:
        rng = np.random.default_rng(9876)
        width = 1600
        height = 1200
        detected_sources = [
            _DetectedSource(
                x=float(rng.uniform(0.0, width)),
                y=float(rng.uniform(0.0, height)),
                peak=float(50000 - index * 100),
            )
            for index in range(80)
        ]
        gaia_stars = [
            CatalogStar(
                catalog="gaia-dr3",
                source_id=f"unrelated-{index}",
                name=f"unrelated-{index}",
                ra_deg=float(60.0 + rng.uniform(-0.35, 0.35)),
                dec_deg=float(36.0 + rng.uniform(-0.35, 0.35)),
                magnitude=8.0 + index * 0.05,
                is_variable=False,
            )
            for index in range(100)
        ]
        seed = MetadataWcsSeed(
            center_ra_deg=60.0,
            center_dec_deg=36.0,
            pixel_scale_x_arcsec=1.7,
            pixel_scale_y_arcsec=1.7,
            width=width,
            height=height,
        )

        fitted = _fit_gaia_wcs(detected_sources, gaia_stars, seed)

        self.assertIsNone(fitted)

    def test_select_wcs_match_sources_skips_saturated_peak_plateau_strip(self) -> None:
        width = 6000
        height = 4000
        saturated_peak = 62846.79614631459
        sources: list[_DetectedSource] = []
        # Exact ceiling pile-up plus near-ceiling peaks confined to the top strip.
        for index in range(800):
            sources.append(
                _DetectedSource(
                    x=float(50 + (index % 40) * 140),
                    y=float(20 + (index // 40) * 20),
                    peak=saturated_peak if index < 400 else saturated_peak - 50 - (index % 40),
                )
            )
        # Distinct bright unsaturated stars spanning the full frame.
        for index in range(120):
            sources.append(
                _DetectedSource(
                    x=float(100 + (index % 10) * 550),
                    y=float(200 + (index // 10) * 300),
                    peak=float(59000 - index * 10),
                )
            )

        selected = _select_wcs_match_sources(sources, width=width, height=height, limit=500)

        self.assertEqual(len(selected), 120)
        saturation_floor = saturated_peak * 0.985
        self.assertTrue(all(source.peak < saturation_floor for source in selected))
        selected_y = [source.y for source in selected]
        self.assertGreater(max(selected_y), height * 0.7)
        self.assertLess(min(selected_y), height * 0.2)

    def test_metadata_seeded_gaia_fit_survives_saturated_peak_plateau(self) -> None:
        rng = np.random.default_rng(2468)
        width = 1800
        height = 1400
        scale_arcsec = 1.5
        rotation_rad = np.deg2rad(27.0)
        cosine = float(np.cos(rotation_rad))
        sine = float(np.sin(rotation_rad))

        true_wcs = celestial_wcs(Header())
        true_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        true_wcs.wcs.cunit = ["deg", "deg"]
        true_wcs.wcs.crval = [80.0, 20.0]
        true_wcs.wcs.crpix = [(width + 1) / 2.0, (height + 1) / 2.0]
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        true_wcs.wcs.cd = (scale_arcsec / 3600.0) * rotation @ np.diag([-1.0, 1.0])

        matched_pixels = np.column_stack(
            (
                rng.uniform(120.0, width - 120.0, 40),
                rng.uniform(120.0, height - 120.0, 40),
            )
        )
        world = true_wcs.pixel_to_world(matched_pixels[:, 0], matched_pixels[:, 1])
        gaia_stars = [
            CatalogStar(
                catalog="gaia-dr3",
                source_id=f"gaia-{index}",
                name=f"gaia-{index}",
                ra_deg=float(world[index].ra.deg),
                dec_deg=float(world[index].dec.deg),
                magnitude=8.0 + index * 0.1,
                is_variable=False,
            )
            for index in range(len(matched_pixels))
        ]
        saturated_peak = 62846.79614631459
        detected_sources = [
            _DetectedSource(
                x=float(40 + (index % 50) * 20),
                y=float(15 + (index // 50) * 12),
                peak=saturated_peak if index < 300 else saturated_peak - 80 - (index % 25),
            )
            for index in range(600)
        ]
        detected_sources.extend(
            _DetectedSource(
                x=float(pixel[0] + rng.normal(0.0, 0.08)),
                y=float(pixel[1] + rng.normal(0.0, 0.08)),
                peak=float(59000 - index * 200),
            )
            for index, pixel in enumerate(matched_pixels)
        )
        selected = _select_wcs_match_sources(
            detected_sources,
            width=width,
            height=height,
            limit=500,
        )
        seed = MetadataWcsSeed(
            center_ra_deg=80.02,
            center_dec_deg=19.97,
            pixel_scale_x_arcsec=scale_arcsec,
            pixel_scale_y_arcsec=scale_arcsec,
            width=width,
            height=height,
        )

        fitted = _fit_gaia_wcs(selected, gaia_stars, seed)

        self.assertIsNotNone(fitted)
        assert fitted is not None
        _fitted_wcs, match_count, rms_pixels = fitted
        self.assertGreaterEqual(match_count, 30)
        self.assertLess(rms_pixels, 0.4)

    def test_rotated_wcs_scales_zero_based_positions_on_each_axis(self) -> None:
        for transform in ("CD", "PC"):
            with self.subTest(transform=transform):
                header = Header()
                header.update({"NAXIS": 2, "NAXIS1": 200, "NAXIS2": 120,
                               "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                               "CRPIX1": 53.25, "CRPIX2": 31.5, "CRVAL1": 10., "CRVAL2": 20.})
                if transform == "PC":
                    header.update({"CDELT1": .00027, "CDELT2": .00027})
                matrix = np.array([[-.8, .6], [.6, .8]]) * (.00027 if transform == "CD" else 1.)
                for i,j in np.ndindex(2,2):
                    header[f"{transform}{i+1}_{j+1}"] = matrix[i,j]
                source = celestial_wcs(header)
                scaled = scale_wcs_pixel_grid(source, source_width=200, source_height=120,
                                              target_width=400, target_height=60)
                x, y = np.array([0., 52.25, 171.]), np.array([0., 30.5, 106.])
                sky = source.pixel_to_world_values(x, y)
                np.testing.assert_allclose(scaled.world_to_pixel_values(*sky), [2*x, .5*y], atol=1e-6)
                self.assertEqual(scaled.pixel_shape, (400, 60))
                np.testing.assert_allclose(source.wcs.crpix, [53.25, 31.5])

    def test_scale_wcs_pixel_grid_doubles_image_coordinates(self) -> None:
        header = Header()
        header["NAXIS"] = 2
        header["NAXIS1"] = 1000
        header["NAXIS2"] = 800
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRVAL1"] = 10.0
        header["CRVAL2"] = 20.0
        header["CRPIX1"] = 500.0
        header["CRPIX2"] = 400.0
        header["CD1_1"] = -0.00027
        header["CD1_2"] = 0.0
        header["CD2_1"] = 0.0
        header["CD2_2"] = 0.00027

        source_wcs = celestial_wcs(header)
        target_wcs = scale_wcs_pixel_grid(
            source_wcs,
            source_width=1000,
            source_height=800,
            target_width=2000,
            target_height=1600,
        )

        ra_deg, dec_deg = 10.0, 20.0
        source_x, source_y = source_wcs.world_to_pixel_values(ra_deg, dec_deg)
        target_x, target_y = target_wcs.world_to_pixel_values(ra_deg, dec_deg)
        self.assertAlmostEqual(target_x, source_x * 2.0, places=3)
        self.assertAlmostEqual(target_y, source_y * 2.0, places=3)

    def test_validate_wcs_accepts_three_dimensional_sip_header_via_celestial_slice(self) -> None:
        header = Header()
        header["WCSAXES"] = 3
        header["NAXIS"] = 3
        header["NAXIS1"] = 1000
        header["NAXIS2"] = 800
        header["NAXIS3"] = 3
        header["CTYPE1"] = "RA---TAN-SIP"
        header["CTYPE2"] = "DEC--TAN-SIP"
        header["CTYPE3"] = "WAVE"
        header["CRVAL1"] = 10.0
        header["CRVAL2"] = 20.0
        header["CRVAL3"] = 1.0
        header["CRPIX1"] = 500.0
        header["CRPIX2"] = 400.0
        header["CRPIX3"] = 1.0
        header["CD1_1"] = -0.00027
        header["CD1_2"] = 0.0
        header["CD2_1"] = 0.0
        header["CD2_2"] = 0.00027
        header["CD3_3"] = 1.0
        header["A_ORDER"] = 2
        header["B_ORDER"] = 2
        header["A_0_2"] = 0.0
        header["A_1_1"] = 0.0
        header["A_2_0"] = 0.0
        header["B_0_2"] = 0.0
        header["B_1_1"] = 0.0
        header["B_2_0"] = 0.0

        valid, reasons = validate_wcs(header)

        self.assertTrue(valid)
        self.assertEqual(reasons, [])
        self.assertEqual(celestial_wcs(header).pixel_n_dim, 2)

    def test_validate_wcs_rejects_header_without_scale_or_transform_keywords(self) -> None:
        header = Header()
        header["NAXIS"] = 2
        header["NAXIS1"] = 2184
        header["NAXIS2"] = 1472
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = 1092
        header["CRPIX2"] = 736
        header["CRVAL1"] = 118.575331770819
        header["CRVAL2"] = 22.1707025508142
        header["RA"] = 118.575331770819
        header["DEC"] = 22.1707025508142
        header["SCALE"] = 0.878445
        header["PIXSCALE"] = 0.878445
        header["ANGLE"] = 179.13
        header["FOCALLEN"] = 1594
        header["XPIXSZ"] = 6.8
        header["YPIXSZ"] = 6.8

        valid, reasons = validate_wcs(header)

        self.assertFalse(valid)
        self.assertTrue(any("scale/transform" in reason.lower() for reason in reasons), msg=str(reasons))
        seed = infer_metadata_wcs_seed(header, 2184, 1472)
        self.assertIsNotNone(seed)
        assert seed is not None
        self.assertAlmostEqual(seed.pixel_scale_x_arcsec, 0.878445, places=5)

    def test_validate_wcs_rejects_implausible_default_scale_and_singular_matrix(self) -> None:
        dummy_scale = Header()
        dummy_scale["CTYPE1"] = "RA---TAN"
        dummy_scale["CTYPE2"] = "DEC--TAN"
        dummy_scale["CRPIX1"] = 1092
        dummy_scale["CRPIX2"] = 736
        dummy_scale["CRVAL1"] = 118.57
        dummy_scale["CRVAL2"] = 22.17
        dummy_scale["CDELT1"] = 1.0
        dummy_scale["CDELT2"] = 1.0

        valid_dummy, reasons_dummy = validate_wcs(dummy_scale)
        self.assertFalse(valid_dummy)
        self.assertTrue(any("plausible" in reason.lower() for reason in reasons_dummy), msg=str(reasons_dummy))

        singular = Header()
        singular["CTYPE1"] = "RA---TAN"
        singular["CTYPE2"] = "DEC--TAN"
        singular["CRPIX1"] = 500.0
        singular["CRPIX2"] = 500.0
        singular["CRVAL1"] = 10.0
        singular["CRVAL2"] = 20.0
        singular["CD1_1"] = -0.00024
        singular["CD1_2"] = 0.0
        singular["CD2_1"] = 0.0
        singular["CD2_2"] = 0.0

        valid_singular, _ = validate_wcs(singular)
        self.assertFalse(valid_singular)

    def test_validate_wcs_accepts_pc_matrix_with_unit_cdelt(self) -> None:
        header = Header()
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = 1092.0
        header["CRPIX2"] = 736.0
        header["CRVAL1"] = 118.57
        header["CRVAL2"] = 22.17
        header["PC1_1"] = 0.00024388
        header["PC1_2"] = -3.73e-06
        header["PC2_1"] = 3.57e-06
        header["PC2_2"] = 0.00024398
        header["CDELT1"] = 1.0
        header["CDELT2"] = 1.0

        valid, reasons = validate_wcs(header)
        self.assertTrue(valid, msg=str(reasons))
        self.assertEqual(reasons, [])

    def test_prepare_plate_solve_input_keeps_jpeg_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "field.jpg"
            source_path.write_bytes(b"jpeg")

            prepared_input = _prepare_plate_solve_input(source_path, Path(temp_dir))

        self.assertEqual(prepared_input.path, source_path)

    def test_login_retries_after_transient_disconnect(self) -> None:
        client = AstrometryNetClient("demo-key")
        first_session = Mock()
        second_session = Mock()
        success_response = Mock()
        success_response.raise_for_status.return_value = None
        success_response.json.return_value = {"status": "success", "session": "token-123"}
        first_session.post = Mock(side_effect=requests.ConnectionError("Connection aborted."))
        second_session.post = Mock(return_value=success_response)
        client._session = first_session

        def _swap_session(*, reset_login: bool = False) -> None:
            self.assertTrue(reset_login)
            client._session = second_session

        with (
            patch.object(client, "_reset_session", side_effect=_swap_session) as reset_mock,
            patch("photometry_app.core.wcs.time.sleep") as sleep_mock,
        ):
            client._login()

        self.assertEqual(client._login_token, "token-123")
        self.assertEqual(first_session.post.call_count, 1)
        self.assertEqual(second_session.post.call_count, 1)
        self.assertEqual(reset_mock.call_count, 1)
        sleep_mock.assert_called_once_with(1.0)

    def test_upload_retries_with_fresh_session_after_ssl_eof(self) -> None:
        client = AstrometryNetClient("demo-key")
        client._login_token = "session-123"
        first_session = Mock()
        second_session = Mock()
        success_response = Mock()
        success_response.raise_for_status.return_value = None
        success_response.json.return_value = {"status": "success", "subid": 42}
        first_session.post = Mock(side_effect=requests.exceptions.SSLError("EOF occurred in violation of protocol"))
        second_session.post = Mock(return_value=success_response)
        client._session = first_session

        def _swap_session(*, reset_login: bool = False) -> None:
            self.assertFalse(reset_login)
            client._session = second_session

        with tempfile.TemporaryDirectory() as temp_dir:
            fits_path = Path(temp_dir) / "field.fit"
            fits_path.write_bytes(b"fits")
            with (
                patch.object(client, "_reset_session", side_effect=_swap_session) as reset_mock,
                patch("photometry_app.core.wcs.time.sleep") as sleep_mock,
            ):
                submission_id = client._upload_file(fits_path)

        self.assertEqual(submission_id, 42)
        self.assertEqual(first_session.post.call_count, 1)
        self.assertEqual(second_session.post.call_count, 1)
        self.assertEqual(reset_mock.call_count, 1)
        sleep_mock.assert_called_once_with(1.0)

    def test_download_reports_retry_exhaustion_with_operation_name(self) -> None:
        client = AstrometryNetClient("demo-key")
        client._session.get = Mock(side_effect=requests.ConnectionError("Connection aborted."))

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "solved.fits"
            with (
                patch.object(client, "_reset_session") as reset_mock,
                patch("photometry_app.core.wcs.time.sleep") as sleep_mock,
                self.assertRaises(RuntimeError) as exc_info,
            ):
                client._download_solved_fits(12345, destination)

        self.assertIn("solved FITS download request failed after 3 attempts", str(exc_info.exception))
        self.assertEqual(client._session.get.call_count, 3)
        self.assertEqual(reset_mock.call_count, 2)
        self.assertEqual(sleep_mock.call_count, 2)

    def test_solve_file_ignores_cached_unsolved_result_and_rebuilds_solution(self) -> None:
        client = AstrometryNetClient("demo-key")

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / "sky-explorer-wcs"
            source_path = Path(temp_dir) / "field.jpg"
            source_path.write_bytes(b"jpeg")

            stale_result = PlateSolveResult(
                source_path=source_path,
                status=WcsStatus.UNSOLVED,
                solved_field=None,
                reasons=["Missing CTYPE1/CTYPE2 WCS keywords.", "Astropy could not parse WCS: legacy failure"],
            )

            def _write_solved_fits(_job_id: int, destination: Path) -> None:
                header = Header()
                header["CTYPE1"] = "RA---TAN"
                header["CTYPE2"] = "DEC--TAN"
                header["CRVAL1"] = 15.0
                header["CRVAL2"] = 30.0
                header["CRPIX1"] = 50.0
                header["CRPIX2"] = 40.0
                header["CD1_1"] = -0.00027
                header["CD1_2"] = 0.0
                header["CD2_1"] = 0.0
                header["CD2_2"] = 0.00027
                fits.PrimaryHDU(data=np.zeros((80, 100), dtype=np.float32), header=header).writeto(destination, overwrite=True)

            with (
                patch("photometry_app.core.wcs._load_cached_solution", return_value=stale_result),
                patch.object(client, "_login") as login_mock,
                patch.object(client, "_upload_file", return_value=123) as upload_mock,
                patch.object(client, "_wait_for_job", return_value=456) as wait_mock,
                patch.object(client, "_download_solved_fits", side_effect=_write_solved_fits) as download_mock,
            ):
                result = client.solve_file(source_path, cache_dir)

        self.assertEqual(result.status, WcsStatus.SOLVED)
        self.assertIsNotNone(result.solved_field)
        login_mock.assert_called_once_with()
        upload_mock.assert_called_once()
        wait_mock.assert_called_once_with(123, timeout_seconds=300, progress_callback=None, cancel_event=None)
        download_mock.assert_called_once()

    def test_infer_astrometry_solve_hints_keeps_staralignment_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "aligned.xisf"
            source_path.write_bytes(b"placeholder")
            source_path.with_suffix(".xdrz").write_text("sidecar", encoding="utf-8")
            header = Header()
            header["CTYPE1"] = "RA---TAN"
            header["CTYPE2"] = "DEC--TAN"
            header["CRVAL1"] = 83.822
            header["CRVAL2"] = -5.391
            header["CRPIX1"] = 16.0
            header["CRPIX2"] = 16.0
            header["CD1_1"] = -0.00028
            header["CD1_2"] = 0.0
            header["CD2_1"] = 0.0
            header["CD2_2"] = 0.00028

            self.assertFalse(validate_wcs(header, source_path)[0])
            hints = infer_astrometry_solve_hints(header, 32, 32, source_path)

        self.assertIsNotNone(hints)
        assert hints is not None
        self.assertAlmostEqual(hints.center_ra_deg, 83.822, places=3)
        self.assertAlmostEqual(hints.center_dec_deg, -5.391, places=3)
        self.assertGreaterEqual(float(hints.radius_deg or 0.0), 0.25)


class WcsRecoveryRaceTest(unittest.TestCase):
    def test_race_uses_first_successful_solver_and_cancels_the_other(self) -> None:
        source_path = Path("demo.fits")
        cache_dir = Path("cache")
        local_field = SolvedField(10.0, 20.0, 0.5, 100, 80, Path("local.fits"))
        nova_field = SolvedField(1.0, 2.0, 0.5, 100, 80, Path("nova.fits"))
        astrometry_started = threading.Event()
        astrometry_cancelled = threading.Event()
        progress: list[str] = []

        def local_solver(path, cache, **kwargs):
            astrometry_started.wait(timeout=1.0)
            return PlateSolveResult(source_path=path, status=WcsStatus.SOLVED, solved_field=local_field, reasons=[])

        class FakeClient:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def solve_file(self, path, cache, cancel_event=None, **kwargs):
                astrometry_started.set()
                if cancel_event is not None:
                    cancel_event.wait(timeout=2.0)
                    if cancel_event.is_set():
                        astrometry_cancelled.set()
                        raise WcsSolveCancelled()
                return PlateSolveResult(source_path=path, status=WcsStatus.SOLVED, solved_field=nova_field, reasons=[])

        result = recover_wcs_racing_available_solvers(
            source_path,
            cache_dir,
            api_key="demo",
            local_solver=local_solver,
            astrometry_client_cls=FakeClient,
            progress_callback=progress.append,
        )

        self.assertEqual(result.solved_field, local_field)
        self.assertIn("metadata-seeded Gaia matching", " ".join(result.reasons))
        self.assertTrue(astrometry_cancelled.wait(timeout=1.0))
        self.assertTrue(any("stopping astrometry.net" in message for message in progress))

    def test_race_keeps_astrometry_when_local_is_slower(self) -> None:
        source_path = Path("demo.fits")
        nova_field = SolvedField(1.0, 2.0, 0.5, 100, 80, Path("nova.fits"))
        local_field = SolvedField(10.0, 20.0, 0.5, 100, 80, Path("local.fits"))

        def slow_local(path, cache, cancel_event=None, **kwargs):
            if cancel_event is not None:
                cancel_event.wait(timeout=2.0)
            return PlateSolveResult(source_path=path, status=WcsStatus.SOLVED, solved_field=local_field, reasons=[])

        class FastClient:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def solve_file(self, path, cache, **kwargs):
                return PlateSolveResult(source_path=path, status=WcsStatus.SOLVED, solved_field=nova_field, reasons=[])

        result = recover_wcs_racing_available_solvers(
            source_path,
            Path("cache"),
            api_key="demo",
            local_solver=slow_local,
            astrometry_client_cls=FastClient,
        )

        self.assertEqual(result.solved_field, nova_field)
        self.assertIn("astrometry.net", " ".join(result.reasons).casefold())

    def test_wait_for_job_stops_when_cancelled(self) -> None:
        client = AstrometryNetClient("demo")
        cancel_event = threading.Event()
        cancel_event.set()
        with self.assertRaises(WcsSolveCancelled):
            client._wait_for_job(1, timeout_seconds=30, cancel_event=cancel_event)


class AlignedFrameReuseKeyTest(unittest.TestCase):
    def _file(self, name: str, date_obs: datetime | None) -> FileScanResult:
        return FileScanResult(
            path=Path(f"R And/{name}"),
            object_folder="R And",
            metadata=ObservationMetadata(date_obs, "V", 60.0, 2000, 1500, "R And"),
            wcs_status=WcsStatus.UNSOLVED,
        )

    def test_same_night_similar_pointing_shares_reuse_key(self) -> None:
        from types import SimpleNamespace

        from photometry_app.core.pipeline import _aligned_frame_reuse_key

        settings = SimpleNamespace(assume_aligned_images=False)
        night = datetime(2024, 11, 15, 2, 30, 0)
        hints_a = AstrometrySolveHints(center_ra_deg=23.40, center_dec_deg=38.50)
        hints_b = AstrometrySolveHints(center_ra_deg=23.42, center_dec_deg=38.51)
        key_a = _aligned_frame_reuse_key(self._file("a.fits", night), hints_a, settings)
        key_b = _aligned_frame_reuse_key(self._file("b.fits", night), hints_b, settings)

        self.assertIsNotNone(key_a)
        self.assertEqual(key_a, key_b)
        assert key_a is not None
        self.assertEqual(key_a[0], "night-pointing:R And:2024-11-15")

    def test_different_nights_do_not_share_reuse_key(self) -> None:
        from types import SimpleNamespace

        from photometry_app.core.pipeline import _aligned_frame_reuse_key

        settings = SimpleNamespace(assume_aligned_images=False)
        hints = AstrometrySolveHints(center_ra_deg=23.40, center_dec_deg=38.50)
        key_a = _aligned_frame_reuse_key(
            self._file("a.fits", datetime(2024, 11, 15, 2, 30, 0)),
            hints,
            settings,
        )
        key_b = _aligned_frame_reuse_key(
            self._file("b.fits", datetime(2024, 11, 16, 2, 30, 0)),
            hints,
            settings,
        )

        self.assertIsNotNone(key_a)
        self.assertIsNotNone(key_b)
        self.assertNotEqual(key_a, key_b)

    def test_large_pointing_offset_does_not_share_reuse_key(self) -> None:
        from types import SimpleNamespace

        from photometry_app.core.pipeline import _aligned_frame_reuse_key

        settings = SimpleNamespace(assume_aligned_images=False)
        night = datetime(2024, 11, 15, 2, 30, 0)
        key_a = _aligned_frame_reuse_key(
            self._file("a.fits", night),
            AstrometrySolveHints(center_ra_deg=23.40, center_dec_deg=38.50),
            settings,
        )
        key_b = _aligned_frame_reuse_key(
            self._file("b.fits", night),
            AstrometrySolveHints(center_ra_deg=23.55, center_dec_deg=38.50),
            settings,
        )

        self.assertIsNotNone(key_a)
        self.assertIsNotNone(key_b)
        self.assertNotEqual(key_a, key_b)

    def test_metadata_seeded_gaia_fit_solves_wide_field_from_central_cone(self) -> None:
        """Wide-field (6248x4176) fallback solves from a 0.35 deg central Gaia cone."""
        rng = np.random.default_rng(2026)
        width, height = 6248, 4176
        scale_arcsec = 3.117
        rotation_rad = np.deg2rad(37.0)
        cosine = float(np.cos(rotation_rad))
        sine = float(np.sin(rotation_rad))

        true_wcs = celestial_wcs(Header())
        true_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        true_wcs.wcs.cunit = ["deg", "deg"]
        true_wcs.wcs.crval = [92.26763, 24.34139]
        true_wcs.wcs.crpix = [(width + 1) / 2.0, (height + 1) / 2.0]
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        true_wcs.wcs.cd = (scale_arcsec / 3600.0) * rotation @ np.diag([-1.0, 1.0])

        cx, cy = width / 2.0, height / 2.0
        cone_radius_px = 0.35 * 3600.0 / scale_arcsec  # ~404 px
        core_count = 90
        r = cone_radius_px * 0.92 * np.sqrt(rng.uniform(0.0, 1.0, core_count))
        t = rng.uniform(0.0, 2.0 * np.pi, core_count)
        core_x = cx + r * np.cos(t)
        core_y = cy + r * np.sin(t)
        world = true_wcs.pixel_to_world(core_x, core_y)

        gaia_stars: list[CatalogStar] = []
        raw_crop_detections: list[_DetectedSource] = []
        for idx in range(core_count):
            gaia_stars.append(
                CatalogStar(
                    catalog="gaia-dr3",
                    source_id=f"core-{idx}",
                    name=f"core-{idx}",
                    ra_deg=float(world.ra.deg[idx]),
                    dec_deg=float(world.dec.deg[idx]),
                    magnitude=9.0 + idx * 0.05,
                    is_variable=False,
                )
            )
            raw_crop_detections.append(
                _DetectedSource(
                    x=float(core_x[idx] + rng.normal(0.0, 0.2)),
                    y=float(core_y[idx] + rng.normal(0.0, 0.2)),
                    peak=25000.0 - idx * 150.0,
                )
            )

        # Add 1,000 bright stars in the surrounding crop ring outside the 0.35 deg cone.
        ring_r = rng.uniform(cone_radius_px * 1.1, cone_radius_px * 2.4, 1000)
        ring_t = rng.uniform(0.0, 2.0 * np.pi, 1000)
        for idx in range(1000):
            raw_crop_detections.append(
                _DetectedSource(
                    x=float(cx + ring_r[idx] * np.cos(ring_t[idx])),
                    y=float(cy + ring_r[idx] * np.sin(ring_t[idx])),
                    peak=30000.0 - idx * 10.0,
                )
            )

        crop_half = int(np.ceil(cone_radius_px * 2.5))
        selected = _select_focused_wcs_match_sources(
            raw_crop_detections,
            width=width,
            height=height,
            crop_bounds=(
                max(0, width // 2 - crop_half),
                min(width, width // 2 + crop_half),
                max(0, height // 2 - crop_half),
                min(height, height // 2 + crop_half),
            ),
            focus_radius_px=cone_radius_px,
        )
        seed = MetadataWcsSeed(
            center_ra_deg=92.26763,
            center_dec_deg=24.34139,
            pixel_scale_x_arcsec=scale_arcsec,
            pixel_scale_y_arcsec=scale_arcsec,
            width=width,
            height=height,
        )
        fitted = _fit_gaia_wcs(selected, gaia_stars, seed)
        self.assertIsNotNone(fitted)
        assert fitted is not None
        fitted_wcs, match_count, rms_pixels = fitted
        self.assertGreaterEqual(match_count, 50)
        self.assertLess(rms_pixels, 1.0)
        fitted_center = fitted_wcs.pixel_to_world(cx, cy)
        self.assertLess(fitted_center.separation(seed.center).arcsec, 3.0)

    def test_gaia_wcs_fallback_quantizes_drifting_centers_for_cache_reuse(self) -> None:
        """Sub-arcsecond guiding drift between frames must hit the same recovery Gaia cache key."""
        service = Mock()
        service.query_gaia_stars_limited.return_value = [
            CatalogStar("gaia-dr3", "1", "1", 92.27, 24.34, 11.0, False)
        ]
        field_a = SolvedField(92.27078, 24.34251, 3.25, 6248, 4176, Path("a.fit"))
        field_b = SolvedField(92.27097, 24.34249, 3.25, 6248, 4176, Path("b.fit"))

        _query_gaia_stars_for_wcs_fallback(service, field_a)
        _query_gaia_stars_for_wcs_fallback(service, field_b)

        queried_a = service.query_gaia_stars_limited.call_args_list[0].args[0]
        queried_b = service.query_gaia_stars_limited.call_args_list[1].args[0]
        self.assertEqual(queried_a.center_ra_deg, queried_b.center_ra_deg)
        self.assertEqual(queried_a.center_dec_deg, queried_b.center_dec_deg)
        self.assertAlmostEqual(queried_a.radius_deg, 0.35, places=4)

    def test_solve_wcs_from_metadata_and_gaia_end_to_end_on_wide_field_fits(self) -> None:
        """End-to-end wide-field FITS recovery crops detection around the 0.35 deg Gaia cone and solves."""
        rng = np.random.default_rng(909)
        width, height = 2400, 1600
        scale_arcsec = 6.0  # 4.0 deg x 2.67 deg wide field -> 0.35 deg cone is 210 px radius
        rotation_rad = np.deg2rad(29.0)
        cosine = float(np.cos(rotation_rad))
        sine = float(np.sin(rotation_rad))

        true_wcs = celestial_wcs(Header())
        true_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        true_wcs.wcs.cunit = ["deg", "deg"]
        true_wcs.wcs.crval = [92.26763, 24.34139]
        true_wcs.wcs.crpix = [(width + 1) / 2.0, (height + 1) / 2.0]
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        true_wcs.wcs.cd = (scale_arcsec / 3600.0) * rotation @ np.diag([-1.0, 1.0])

        image = rng.normal(100.0, 5.0, (height, width)).astype(np.float32)
        cx, cy = width / 2.0, height / 2.0
        cone_radius_px = 0.35 * 3600.0 / scale_arcsec  # 210 px

        def paint_star(x_pos: float, y_pos: float, amplitude: float) -> None:
            ix = int(round(x_pos))
            iy = int(round(y_pos))
            if ix < 5 or ix >= width - 5 or iy < 5 or iy >= height - 5:
                return
            yy, xx = np.mgrid[iy - 4 : iy + 5, ix - 4 : ix + 5]
            psf = amplitude * np.exp(-0.5 * ((xx - x_pos) ** 2 + (yy - y_pos) ** 2) / (1.1 ** 2))
            image[iy - 4 : iy + 5, ix - 4 : ix + 5] += psf.astype(np.float32)

        # Paint 55 stars inside the central 0.35 deg cone (spaced >= 16 px apart).
        core_points: list[tuple[float, float]] = []
        while len(core_points) < 55:
            rr = cone_radius_px * 0.90 * float(np.sqrt(rng.uniform(0.0, 1.0)))
            tt = float(rng.uniform(0.0, 2.0 * np.pi))
            px, py = cx + rr * np.cos(tt), cy + rr * np.sin(tt)
            if all(np.hypot(px - ox, py - oy) >= 16.0 for ox, oy in core_points):
                core_points.append((px, py))

        gaia_stars: list[CatalogStar] = []
        for idx, (px, py) in enumerate(core_points):
            paint_star(px, py, 12000.0 - idx * 120.0)
            world = true_wcs.pixel_to_world(px, py)
            gaia_stars.append(
                CatalogStar(
                    catalog="gaia-dr3",
                    source_id=f"wf-{idx}",
                    name=f"wf-{idx}",
                    ra_deg=float(world.ra.deg),
                    dec_deg=float(world.dec.deg),
                    magnitude=9.0 + idx * 0.06,
                    is_variable=False,
                )
            )

        # Paint 600 brighter stars outside the central cone so naive full-frame thinning starves the center.
        for idx in range(600):
            px = float(rng.uniform(30.0, width - 30.0))
            py = float(rng.uniform(30.0, height - 30.0))
            if np.hypot(px - cx, py - cy) < cone_radius_px * 1.15:
                continue
            paint_star(px, py, 20000.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fits_path = root / "wide_m35.fit"
            header = Header()
            header["RA"] = 92.26763
            header["DEC"] = 24.34139
            header["PIXSCALE"] = scale_arcsec
            fits.PrimaryHDU(data=image, header=header).writeto(fits_path)

            service = Mock()
            service.query_gaia_stars_limited.return_value = gaia_stars
            result = solve_wcs_from_metadata_and_gaia(
                fits_path,
                root / "cache",
                catalog_service=service,
            )

            self.assertEqual(result.status, WcsStatus.SOLVED, msg=str(result.reasons))
            self.assertIsNotNone(result.solved_field)
            assert result.solved_field is not None
            self.assertAlmostEqual(result.solved_field.center_ra_deg, 92.26763, delta=0.01)
            self.assertAlmostEqual(result.solved_field.center_dec_deg, 24.34139, delta=0.01)

