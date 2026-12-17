from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
import requests

from photometry_app.core.catalogs import (
    CatalogService,
    fetch_catalog_target_details,
    fetch_catalog_targets_at_coordinate,
)
from photometry_app.core.comet_references import query_comet_references
from photometry_app.core.hr_spectral_types import _query_field as query_hr_spectral_field
from photometry_app.core.models import SolvedField
from photometry_app.core.service_mirrors import (
    SIMBAD_MIRRORS,
    VIZIER_MIRRORS,
    query_simbad_with_fallback,
    reset_service_mirrors,
    resolve_external_service_url,
    simbad_web_host,
    vizier_web_host,
)
from photometry_app.core import sky_atlas, sky_explorer, survey_images
from photometry_app.core.standard_magnitude import query_apass_field
from photometry_app.core.transformation_calibration import _query_simbad_field
from photometry_app.core.variable_ephemeris import _lookup_vsx_via_simbad, _query_vsx_vizier, _simbad_coordinate


def _http_error(status: int, message: str = "error") -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} {message}", response=response)


def _tan_wcs(ra_deg: float = 83.822, dec_deg: float = -5.391, width: int = 8, height: int = 6) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra_deg, dec_deg]
    wcs.wcs.crpix = [(width + 1) * 0.5, (height + 1) * 0.5]
    wcs.wcs.cdelt = [-0.01, 0.01]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.pixel_shape = (width, height)
    wcs.array_shape = (height, width)
    return wcs


class ServiceMirrorsFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        reset_service_mirrors()
        self.addCleanup(reset_service_mirrors)

    def test_simbad_sets_server_before_add_votable_fields_and_fails_over_to_harvard_and_idia(self) -> None:
        events: list[tuple[str, str]] = []

        class FakeSimbad:
            def __init__(self) -> None:
                self._server = "simbad.cds.unistra.fr"
                self.ROW_LIMIT = 0
                self.TIMEOUT = 0

            @property
            def server(self) -> str:
                return self._server

            @server.setter
            def server(self, value: str) -> None:
                self._server = value
                events.append(("set_server", value))

            def add_votable_fields(self, *fields: str) -> None:
                events.append(("add_fields", self._server))
                if self._server == "simbad.cds.unistra.fr":
                    raise RuntimeError("Unable to access the capabilities endpoint: 404 Not Found")

            def query_object(self, name: str):
                events.append(("query", self._server))
                if self._server == "simbad.harvard.edu":
                    raise requests.Timeout("Harvard timed out")
                return [{"main_id": name, "ra": 83.822, "dec": -5.391}]

        result, used_server = query_simbad_with_fallback(
            lambda simbad: simbad.query_object("M 42"),
            simbad_cls=FakeSimbad,
            votable_fields=("ids", "otype"),
            row_limit=1,
            timeout_seconds=10.0,
        )

        self.assertEqual(used_server, "simbad.idia.ac.za")
        self.assertEqual(result[0]["main_id"], "M 42")
        self.assertEqual(
            events,
            [
                ("set_server", "simbad.cds.unistra.fr"),
                ("add_fields", "simbad.cds.unistra.fr"),
                ("set_server", "simbad.harvard.edu"),
                ("add_fields", "simbad.harvard.edu"),
                ("query", "simbad.harvard.edu"),
                ("set_server", "simbad.idia.ac.za"),
                ("add_fields", "simbad.idia.ac.za"),
                ("query", "simbad.idia.ac.za"),
            ],
        )
        self.assertEqual(simbad_web_host(), "simbad.idia.ac.za")

    def test_sky_explorer_simbad_fails_over_to_harvard_when_strasbourg_capabilities_return_404(self) -> None:
        deep_table = Table(
            rows=[(83.822, -5.391, "M  42", "M  42|NGC 1976", "HII", 65.0, 60.0)],
            names=("ra", "dec", "main_id", "ids", "otype", "galdim_majaxis", "galdim_minaxis"),
        )
        solved_field = SolvedField(83.822, -5.391, 0.2, 1000, 800, Path("orion.fits"))
        field_center = SkyCoord(83.822 * u.deg, -5.391 * u.deg)
        wcs = SimpleNamespace(world_to_pixel_values=lambda ra_deg, dec_deg: (500.0, 400.0))
        attempted_servers: list[str] = []

        class FakeSimbad:
            def __init__(self) -> None:
                self.server = "simbad.cds.unistra.fr"
                self.TIMEOUT = None
                self.ROW_LIMIT = 0

            def add_votable_fields(self, *args) -> None:
                attempted_servers.append(self.server)
                if self.server == "simbad.cds.unistra.fr":
                    raise RuntimeError("Unable to access the capabilities endpoint: 404 Not Found")

            def query_region(self, *args, **kwargs):
                return deep_table

        warnings: list[str] = []
        with (
            patch("photometry_app.core.sky_explorer.Simbad", side_effect=FakeSimbad),
            patch("photometry_app.core.sky_explorer._query_hyperleda_galaxy_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_sharpless_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_barnard_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_vdb_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_hash_pn_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_ngc2000_objects", return_value=([], 0)),
        ):
            objects, _summaries = sky_explorer._query_simbad_objects(
                solved_field,
                wcs=wcs,
                field_center=field_center,
                selected_layers=("deep_sky",),
                warning_messages=warnings,
            )

        self.assertEqual(attempted_servers, ["simbad.cds.unistra.fr", "simbad.harvard.edu"])
        self.assertTrue(any("M 42" in item.name or "NGC 1976" in item.name for item in objects))
        self.assertEqual(warnings, [])

    def test_sky_explorer_falls_back_to_offline_catalog_and_warns_when_all_simbad_mirrors_fail(self) -> None:
        solved_field = SolvedField(83.822, -5.391, 0.5, 1000, 800, Path("orion.fits"))
        field_center = SkyCoord(83.822 * u.deg, -5.391 * u.deg)
        wcs = SimpleNamespace(world_to_pixel_values=lambda ra_deg, dec_deg: (500.0, 400.0))

        class DeadSimbad:
            def __init__(self) -> None:
                self.server = "simbad.cds.unistra.fr"

            def add_votable_fields(self, *args) -> None:
                raise requests.ConnectionError("offline")

        warnings: list[str] = []
        with (
            patch("photometry_app.core.sky_explorer.Simbad", side_effect=DeadSimbad),
            patch("photometry_app.core.sky_explorer._query_hyperleda_galaxy_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_sharpless_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_barnard_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_vdb_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_hash_pn_objects", return_value=([], 0)),
            patch("photometry_app.core.sky_explorer._query_ngc2000_objects", return_value=([], 0)),
        ):
            objects, _summaries = sky_explorer._query_simbad_objects(
                solved_field,
                wcs=wcs,
                field_center=field_center,
                selected_layers=("deep_sky",),
                warning_messages=warnings,
            )

        self.assertTrue(any(item.catalog == "offline-catalog" for item in objects))
        self.assertTrue(any("SIMBAD and its mirrors" in msg for msg in warnings))

    def test_sky_explorer_vizier_supplements_fail_over_to_harvard_mirror(self) -> None:
        ngc_table = Table(
            rows=[("1976", "Nb", "05 35 17", "-05 23 28", 4.0, 65.0, "Orion Nebula")],
            names=("Name", "Type", "RAB2000", "DEB2000", "mag", "size", "Desc"),
        )
        solved_field = SolvedField(83.822, -5.391, 0.5, 1000, 800, Path("orion.fits"))
        field_center = SkyCoord(83.822 * u.deg, -5.391 * u.deg)
        wcs = SimpleNamespace(world_to_pixel_values=lambda ra_deg, dec_deg: (500.0, 400.0))
        servers_seen: list[str] = []

        class FakeVizier:
            def __init__(self, *, vizier_server, columns, row_limit) -> None:
                self._server = vizier_server

            def query_region(self, *args, **kwargs):
                servers_seen.append(self._server)
                if self._server == "vizier.cds.unistra.fr":
                    raise _http_error(404)
                return [ngc_table]

        with patch("photometry_app.core.sky_explorer.Vizier", side_effect=FakeVizier):
            objects, count = sky_explorer._query_ngc2000_objects(
                solved_field,
                wcs=wcs,
                field_center=field_center,
            )

        self.assertEqual(servers_seen, ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"])
        self.assertEqual(count, 1)
        self.assertEqual(objects[0].name, "NGC 1976")

    def test_catalogs_deep_surveys_and_simbad_helpers_fail_over(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            service = CatalogService(Path(temp_dir))
            ps1_table = Table(
                rows=[("1001", 83.822, -5.391, 18.0, 17.5, 17.1, 17.5)],
                names=("objID", "RAJ2000", "DEJ2000", "gmag", "rmag", "imag", "rKmag"),
            )
            vizier_servers: list[str] = []

            class FakeVizier:
                def __init__(self, *, vizier_server, columns, row_limit, column_filters) -> None:
                    self._server = vizier_server

                def query_region(self, *args, **kwargs):
                    vizier_servers.append(self._server)
                    if self._server == "vizier.cds.unistra.fr":
                        return None  # HTML outage notice
                    return [ps1_table]

            with patch("photometry_app.core.catalogs.Vizier", side_effect=FakeVizier):
                stars = service._query_panstarrs_filtered(
                    SkyCoord(83.822 * u.deg, -5.391 * u.deg),
                    0.1 * u.deg,
                    min_magnitude=16.0,
                    max_magnitude=20.0,
                )

            self.assertEqual(vizier_servers, ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"])
            self.assertEqual(len(stars), 1)

        simbad_servers: list[str] = []

        class FakeSimbad:
            def __init__(self) -> None:
                self.server = "simbad.cds.unistra.fr"

            def add_votable_fields(self, *args) -> None:
                simbad_servers.append(self.server)
                if self.server == "simbad.cds.unistra.fr":
                    raise RuntimeError("capabilities endpoint: 404 Not Found")

            def query_region(self, *args, **kwargs):
                return [
                    {
                        "MAIN_ID": "HD 37742",
                        "IDS": "HD 37742",
                        "OTYPE": "*",
                        "SP_TYPE": "O9.5Ib",
                        "V": 1.74,
                        "ra": 83.822,
                        "dec": -5.391,
                    }
                ]

        with patch("photometry_app.core.catalogs.Simbad", side_effect=FakeSimbad):
            details = fetch_catalog_target_details(83.822, -5.391)
            targets = fetch_catalog_targets_at_coordinate(83.822, -5.391)

        self.assertIsNotNone(details)
        assert details is not None
        self.assertEqual(details.main_id, "HD 37742")
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].main_id, "HD 37742")
        # Second call goes straight to the sticky Harvard mirror without re-hitting Strasbourg.
        self.assertEqual(simbad_servers, ["simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.harvard.edu"])

    def test_gaia_falls_back_to_esa_tap_when_all_vizier_mirrors_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            service = CatalogService(Path(temp_dir))
            esa_response = Mock()
            esa_response.raise_for_status.return_value = None
            esa_response.json.return_value = {
                "metadata": [
                    {"name": "source_id"},
                    {"name": "ra"},
                    {"name": "dec"},
                    {"name": "phot_g_mean_mag"},
                    {"name": "bp_rp"},
                    {"name": "parallax"},
                    {"name": "parallax_error"},
                    {"name": "pmra"},
                    {"name": "pmdec"},
                ],
                "data": [[3017367151399567872, 83.822, -5.391, 11.2, 0.85, 2.5, 0.04, 1.2, -0.5]],
            }

            with (
                patch("photometry_app.core.catalogs.Vizier") as vizier,
                patch("photometry_app.core.service_mirrors.requests.get", return_value=esa_response) as esa_get,
            ):
                vizier.return_value.query_region.side_effect = requests.ConnectionError("all vizier down")
                stars = service._query_gaia_filtered(
                    SkyCoord(83.822 * u.deg, -5.391 * u.deg),
                    0.1 * u.deg,
                    maximum_magnitude=15.0,
                    row_limit=100,
                )

            self.assertEqual(len(stars), 1)
            self.assertEqual(stars[0].source_id, "3017367151399567872")
            self.assertEqual(stars[0].metadata["archive_source"], "ESA Gaia Archive")
            self.assertEqual(service._last_gaia_source, "ESA Gaia Archive")
            self.assertIn("gea.esac.esa.int", esa_get.call_args.args[0])

    def test_hr_spectral_types_tap_fails_over_from_strasbourg_to_harvard(self) -> None:
        bad_response = Mock()
        bad_response.raise_for_status.side_effect = _http_error(404)
        good_response = Mock()
        good_response.raise_for_status.return_value = None
        good_response.json.return_value = {
            "metadata": [{"name": col} for col in ("main_id", "ra", "dec", "sp_type", "sp_bibcode", "sp_qual", "ids")],
            "data": [["HD 61954", 115.0, -15.0, "B6Ib", "1988MSS", "C", "Gaia DR3 1"]],
        }
        urls: list[str] = []

        def fake_get(url: str, **kwargs):
            urls.append(url)
            return bad_response if "simbad.cds.unistra.fr" in url else good_response

        with patch("photometry_app.core.hr_spectral_types.requests.get", side_effect=fake_get):
            records = query_hr_spectral_field(115.0, -15.0, 0.5)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["main_id"], "HD 61954")
        self.assertEqual(
            urls,
            [
                "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
                "https://simbad.harvard.edu/simbad/sim-tap/sync",
            ],
        )

    def test_sky_atlas_deep_sky_downloads_fail_over_and_ngc_has_offline_fallback(self) -> None:
        vdb_table = Table(
            rows=[(1, 5.0, 10.0, 8.5)],
            names=("VdB", "RAJ2000", "DEJ2000", "Vmag"),
        )
        seen_servers: list[str] = []

        class FakeVizier:
            def __init__(self, *, vizier_server, columns, row_limit, timeout) -> None:
                self._server = vizier_server

            def get_catalogs(self, catalog: str):
                seen_servers.append(self._server)
                if self._server == "vizier.cds.unistra.fr":
                    raise _http_error(404)
                return [vdb_table]

        with patch("photometry_app.core.sky_atlas.Vizier", side_effect=FakeVizier):
            objects = sky_atlas._download_vdb_objects()

        self.assertEqual(seen_servers, ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"])
        self.assertEqual([item.name for item in objects], ["VdB 1"])

        reset_service_mirrors()
        with patch("photometry_app.core.sky_atlas.Vizier") as dead_vizier:
            dead_vizier.return_value.get_catalogs.side_effect = requests.ConnectionError("offline")
            ngc_objects = sky_atlas._download_ngc2000_objects("NGC")
        self.assertGreater(len(ngc_objects), 100)

    def test_survey_images_fails_over_to_alaskybis_and_nasa_skyview(self) -> None:
        query_wcs = _tan_wcs(83.822, -5.391, width=6, height=4)
        # Build a genuine FITS response centered on the same sky position for SkyView fallback.
        src_wcs = _tan_wcs(83.822, -5.391, width=16, height=16)
        src_pixels = np.full((16, 16), 42.0, dtype=np.float32)
        src_hdu = fits.PrimaryHDU(data=src_pixels, header=src_wcs.to_header(relax=True))
        from io import BytesIO

        buf = BytesIO()
        src_hdu.writeto(buf)
        fits_bytes = buf.getvalue()

        requested_urls: list[str] = []

        def fake_requests_get(url: str, **kwargs):
            requested_urls.append(url)
            if "alaskybis" in url:
                raise requests.ConnectTimeout("alaskybis offline")
            resp = Mock()
            resp.raise_for_status.return_value = None
            resp.content = fits_bytes
            return resp

        def fake_hips_query(*args, **kwargs):
            if kwargs.get("get_query_payload"):
                return {"hips": "CDS/P/DSS2/blue", "format": "fits"}
            raise requests.HTTPError("503 CDS down")

        with tempfile.TemporaryDirectory() as temp_dir:
            request = survey_images.SurveyImageRequest(
                survey_key="dss2_blue",
                wcs=query_wcs,
                width=6,
                height=4,
                target_rect=(0.0, 0.0, 6.0, 4.0),
                cache_dir=Path(temp_dir),
            )
            with (
                patch.object(survey_images.hips2fits, "query_with_wcs", side_effect=fake_hips_query),
                patch("photometry_app.core.survey_images.requests.get", side_effect=fake_requests_get),
            ):
                result = survey_images.retrieve_survey_image(request)

        self.assertEqual(result.image_data.shape, (4, 6))
        np.testing.assert_allclose(result.image_data, 42.0, rtol=1e-4)
        self.assertTrue(any("alaskybis.cds.unistra.fr" in url for url in requested_urls))
        self.assertTrue(any("skyview.gsfc.nasa.gov" in url for url in requested_urls))

    def test_variable_ephemeris_and_transformation_calibration_fail_over(self) -> None:
        simbad_servers: list[str] = []

        class FakeSimbad:
            def __init__(self) -> None:
                self.server = "simbad.cds.unistra.fr"

            def add_votable_fields(self, *args) -> None:
                return None

            def query_object(self, name: str):
                simbad_servers.append(self.server)
                if self.server == "simbad.cds.unistra.fr":
                    raise _http_error(404)
                return Table(rows=[(132.838, 11.801)], names=("ra", "dec"))

        with patch("photometry_app.core.variable_ephemeris.Simbad", side_effect=FakeSimbad):
            coord = _simbad_coordinate("M67", 10.0)
        self.assertIsNotNone(coord)
        self.assertEqual(simbad_servers, ["simbad.cds.unistra.fr", "simbad.harvard.edu"])

        reset_service_mirrors()
        simbad_servers.clear()
        with patch("astroquery.simbad.Simbad", side_effect=FakeSimbad):
            field = _query_simbad_field("M67")
        self.assertIsNotNone(field)
        self.assertEqual(simbad_servers, ["simbad.cds.unistra.fr", "simbad.harvard.edu"])

        vsx_table = Table(
            rows=[("SS Cyg", "123", 325.678, 43.586, "UGSS", 0.275, 2450000.0, 8.0, 12.0, None)],
            names=("Name", "OID", "RAJ2000", "DEJ2000", "Type", "Period", "Epoch", "max", "min", "Duration"),
        )
        vizier_servers: list[str] = []

        class FakeVizier:
            def __init__(self, *, vizier_server, columns, row_limit) -> None:
                self._server = vizier_server

            def query_constraints(self, **kwargs):
                vizier_servers.append(self._server)
                if self._server == "vizier.cds.unistra.fr":
                    raise _http_error(404)
                return [vsx_table]

            def query_region(self, *args, **kwargs):
                vizier_servers.append(self._server)
                return [vsx_table]

        with (
            patch("photometry_app.core.variable_ephemeris.Vizier", side_effect=FakeVizier),
            patch("photometry_app.core.variable_ephemeris._simbad_coordinate", return_value=SkyCoord(325.678 * u.deg, 43.586 * u.deg)),
        ):
            tables = _query_vsx_vizier(Name="SS Cyg", timeout_seconds=10.0, row_limit=10)
            star = _lookup_vsx_via_simbad("SS Cyg", 10.0)
        self.assertIsNotNone(tables)
        self.assertIsNotNone(star)
        self.assertEqual(vizier_servers, ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.cfa.harvard.edu"])

    def test_apass_and_comet_references_fail_over_on_none_or_http_error(self) -> None:
        apass_table = Table(
            rows=[(83.822, -5.391, 12.5, 0.02, 12.0, 0.01)],
            names=("RAJ2000", "DEJ2000", "Bmag", "e_Bmag", "Vmag", "e_Vmag"),
        )
        servers: list[str] = []

        class FakeVizier:
            def __init__(self, *, vizier_server, columns, row_limit, timeout=None, column_filters=None) -> None:
                self._server = vizier_server

            def query_region(self, *args, **kwargs):
                servers.append(self._server)
                if self._server == "vizier.cds.unistra.fr":
                    return None
                if self._server == "vizier.cfa.harvard.edu":
                    raise requests.Timeout("Harvard slow")
                return [apass_table]

        field = SolvedField(83.822, -5.391, 0.1, 100, 100, Path("field.fits"))
        with patch("photometry_app.core.standard_magnitude.Vizier", side_effect=FakeVizier):
            stars = query_apass_field(field, mag_limit=15.0)
        self.assertEqual(len(stars), 1)
        self.assertEqual(servers, ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za"])

        reset_service_mirrors()
        refcat_servers: list[str] = []
        refcat_table = Table(dict(RA_ICRS=[83.822], DE_ICRS=[-5.391], rmag=[13.0], e_rmag=[0.02], dupvar=[0]))

        class FakeRefcatVizier:
            def __init__(self, *, columns, row_limit, vizier_server, timeout) -> None:
                self._server = vizier_server

            def query_region(self, *args, **kwargs):
                refcat_servers.append(self._server)
                if self._server == "vizier.cfa.harvard.edu":
                    return None  # HTML outage -> TableParseError -> failover
                if self._server == "vizier.cds.unistra.fr":
                    raise _http_error(404)
                return [refcat_table]

        pair = SimpleNamespace(
            header_text=_tan_wcs(83.822, -5.391, width=20, height=20).to_header().tostring(),
            center_x=10.0,
            center_y=10.0,
            stars=np.zeros((20, 20), dtype=np.float32),
            pixel_scale=36.0,
            reference_path=Path("comet.fits"),
        )
        with (
            patch("photometry_app.core.comet_references.Vizier", side_effect=FakeRefcatVizier),
            patch("photometry_app.core.comet_references.apass_comparison_stars", return_value=["comp"]),
        ):
            name, comps = query_comet_references(pair, "PS1r")
        self.assertEqual(name, "ATLAS Refcat2")
        self.assertEqual(comps, ["comp"])
        self.assertEqual(refcat_servers, ["vizier.cfa.harvard.edu", "vizier.cds.unistra.fr", "vizier.idia.ac.za"])

    def test_external_service_url_rewrites_down_cds_links_to_working_mirror(self) -> None:
        probed: list[str] = []

        def fake_probe(url: str, **kwargs):
            probed.append(url)
            resp = Mock()
            resp.status_code = 404 if "cds.unistra.fr" in url else 200
            return resp

        simbad_url = resolve_external_service_url(
            "https://simbad.cds.unistra.fr/simbad/sim-id?Ident=M+42",
            http_get=fake_probe,
        )
        self.assertEqual(simbad_url, "https://simbad.harvard.edu/simbad/sim-id?Ident=M+42")
        # Cached after first probe: no second network probe needed.
        before_count = len(probed)
        simbad_url_2 = resolve_external_service_url(
            "https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=83.8+-5.4",
            http_get=fake_probe,
        )
        self.assertEqual(simbad_url_2, "https://simbad.harvard.edu/simbad/sim-coo?Coord=83.8+-5.4")
        self.assertEqual(len(probed), before_count)

        vizier_url = resolve_external_service_url(
            "https://vizier.cds.unistra.fr/viz-bin/VizieR-S?M+42",
            http_get=fake_probe,
        )
        self.assertEqual(vizier_url, "https://vizier.cfa.harvard.edu/viz-bin/VizieR-S?M+42")
        self.assertEqual(vizier_web_host(), "vizier.cfa.harvard.edu")

        SIMBAD_MIRRORS.reset()
        VIZIER_MIRRORS.reset()
        SIMBAD_MIRRORS.record_success("simbad.harvard.edu")
        portal_url = resolve_external_service_url(
            "https://portal.cds.unistra.fr/?target=83.822+-5.391",
            http_get=fake_probe,
        )
        self.assertIn("simbad.harvard.edu/simbad/sim-coo", portal_url)

    def test_deep_surveys_fall_back_to_official_archives_when_vizier_mirrors_lack_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            service = CatalogService(Path(temp_dir))

            # 1. Pan-STARRS stars & galaxies -> STScI MAST PS1 DR2 (including -999 sentinel handling)
            mast_payload = {
                "data": [
                    # Point source (rmag - rKmag = -0.02 < 0.05)
                    ["111", 132.838, 11.801, 18.2, 17.5, 17.1, -999.0, 17.52, 0.03, 0.02, 0.02, -999.0],
                    # Extended galaxy (rmag - rKmag = 0.40 >= 0.05)
                    ["222", 132.840, 11.805, 19.6, 18.9, 18.4, 18.1, 18.50, 0.05, 0.04, 0.04, 0.05],
                    # Sentinel missing rmag (-999) should be ignored
                    ["333", 132.841, 11.806, 18.0, -999.0, 17.5, 17.2, -999.0, 0.02, -999.0, 0.02, 0.02],
                ]
            }
            mast_response = Mock()
            mast_response.raise_for_status.return_value = None
            mast_response.json.return_value = mast_payload

            with (
                patch("photometry_app.core.catalogs.Vizier") as empty_vizier,
                patch("photometry_app.core.service_mirrors.requests.get", return_value=mast_response) as mast_get,
            ):
                empty_vizier.return_value.query_region.return_value = []
                ps1_stars = service._query_panstarrs_filtered(
                    SkyCoord(132.838 * u.deg, 11.801 * u.deg),
                    0.05 * u.deg,
                    min_magnitude=16.0,
                    max_magnitude=20.0,
                )
                ps1_galaxies = service._query_panstarrs_galaxies_filtered(
                    SkyCoord(132.838 * u.deg, 11.801 * u.deg),
                    0.05 * u.deg,
                    max_magnitude=20.0,
                )

            self.assertEqual([s.source_id for s in ps1_stars], ["111"])
            self.assertEqual([g.source_id for g in ps1_galaxies], ["222"])
            self.assertEqual(ps1_galaxies[0].object_type, "Galaxy")
            self.assertIn("catalogs.mast.stsci.edu", mast_get.call_args_list[0].args[0])
            # Galaxy call omits min_magnitude -> lower bound guard excludes -999 sentinel rows
            self.assertEqual(mast_get.call_args_list[1].kwargs["params"]["rMeanPSFMag.gte"], "-100.000")

            # 2. SkyMapper DR4 stars & galaxies -> ANU/NCI TAP
            sm_csv = (
                "object_id,raj2000,dej2000,g_psf,r_psf,i_psf,class_star\n"
                "sm-star,332.50,-47.18,18.4,17.8,17.5,0.96\n"
                "sm-gal,332.51,-47.19,19.3,18.6,18.1,0.12\n"
            )
            sm_response = Mock()
            sm_response.raise_for_status.return_value = None
            sm_response.text = sm_csv

            with (
                patch("photometry_app.core.catalogs.Vizier") as empty_vizier,
                patch("photometry_app.core.service_mirrors.requests.get", return_value=sm_response) as sm_get,
            ):
                empty_vizier.return_value.query_region.return_value = []
                sm_stars = service._query_skymapper_filtered(
                    SkyCoord(332.50 * u.deg, -47.18 * u.deg),
                    0.05 * u.deg,
                    min_magnitude=16.0,
                    max_magnitude=20.0,
                )
                sm_galaxies = service._query_skymapper_galaxies_filtered(
                    SkyCoord(332.50 * u.deg, -47.18 * u.deg),
                    0.05 * u.deg,
                    max_magnitude=20.0,
                )

            self.assertEqual([s.source_id for s in sm_stars], ["sm-star"])
            self.assertEqual([g.source_id for g in sm_galaxies], ["sm-gal"])
            self.assertIn("api.skymapper.nci.org.au", sm_get.call_args.args[0])

            # 3. DES DR1 stars & galaxies -> NOIRLab Astro Data Lab TAP (with exact cone filter)
            des_csv = (
                "coadd_object_id,ra,dec,mag_auto_g,mag_auto_r,mag_auto_i,class_star_r\n"
                "des-star,332.50,-47.18,19.0,18.4,18.1,0.95\n"
                "des-gal,332.51,-47.18,19.5,18.8,18.2,0.08\n"
                "des-outside,332.70,-47.30,18.5,18.0,17.7,0.95\n"
            )
            des_response = Mock()
            des_response.raise_for_status.return_value = None
            des_response.text = des_csv

            with (
                patch("photometry_app.core.catalogs.Vizier") as empty_vizier,
                patch("photometry_app.core.service_mirrors.requests.get", return_value=des_response) as des_get,
            ):
                empty_vizier.return_value.query_region.return_value = []
                des_stars = service._query_des_filtered(
                    SkyCoord(332.50 * u.deg, -47.18 * u.deg),
                    0.05 * u.deg,
                    min_magnitude=16.0,
                    max_magnitude=20.0,
                )
                des_galaxies = service._query_des_galaxies_filtered(
                    SkyCoord(332.50 * u.deg, -47.18 * u.deg),
                    0.05 * u.deg,
                    max_magnitude=20.0,
                )

            self.assertEqual([s.source_id for s in des_stars], ["des-star"])
            self.assertEqual([g.source_id for g in des_galaxies], ["des-gal"])
            self.assertIn("datalab.noirlab.edu", des_get.call_args.args[0])

    def test_comet_ps1_references_fall_back_to_mast_when_vizier_mirrors_lack_refcat2(self) -> None:
        mast_payload = {
            "data": [
                # Good PS1 star (rmag < 17, error > 0, point source)
                ["9001", 83.822, -5.391, 14.5, 13.8, 13.5, 13.3, 13.81, 0.02, 0.015, 0.02, 0.02],
                # Galaxy (rmag - rKmag = 0.25 >= 0.05) should be excluded
                ["9002", 83.824, -5.392, 15.0, 14.2, 13.9, 13.7, 13.95, 0.02, 0.02, 0.02, 0.02],
            ]
        }
        mast_response = Mock()
        mast_response.raise_for_status.return_value = None
        mast_response.json.return_value = mast_payload

        pair = SimpleNamespace(
            header_text=_tan_wcs(83.822, -5.391, width=20, height=20).to_header().tostring(),
            center_x=10.0,
            center_y=10.0,
            stars=np.zeros((20, 20), dtype=np.float32),
            pixel_scale=36.0,
            reference_path=Path("comet.fits"),
        )
        captured_catalog: list[object] = []

        def fake_apass_comp(catalog, _pair, band):
            captured_catalog.extend(catalog)
            return ["mast-comp"]

        with (
            patch("photometry_app.core.comet_references.Vizier") as empty_vizier,
            patch("photometry_app.core.service_mirrors.requests.get", return_value=mast_response),
            patch("photometry_app.core.comet_references.apass_comparison_stars", side_effect=fake_apass_comp),
        ):
            empty_vizier.return_value.query_region.return_value = []
            name, comps = query_comet_references(pair, "PS1r")

        self.assertEqual(name, "Pan-STARRS DR2 (MAST)")
        self.assertEqual(comps, ["mast-comp"])
        self.assertEqual([star.source_id for star in captured_catalog], ["PS1 9001"])


if __name__ == "__main__":
    unittest.main()
