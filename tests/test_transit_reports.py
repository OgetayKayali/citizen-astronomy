import csv
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WCS

from photometry_app.core.catalogs import CatalogService
from photometry_app.core.models import CatalogStar, FieldCatalog
from photometry_app.core.pipeline import PhotometryPipeline
from photometry_app.core.settings import AppSettings
from photometry_app.core.transit_catalog import DATA, field_transits, limb_coefficients
from photometry_app.core.transit_fit import _model, fit_transit
from photometry_app.core.transit_plot import transit_figure
from photometry_app.core.transit_report import _frame


@pytest.fixture
def planet():
    return next(p for p in json.loads((DATA / "exoclock_transits.json").read_text())["planets"]
                if p["name"] == "WASP-77Ab")


def test_coordinate_match_filter_and_archive_units(tmp_path, planet):
    from astropy.table import QTable
    nasa = QTable({"pl_name": ["WASP-77 A b"], "hostname": ["WASP-77 A"],
                   "ra": [37.155]*u.deg, "dec": [-7.06]*u.deg, "pl_trandep": [1.5]*u.percent})
    with patch("photometry_app.core.catalogs.NasaExoplanetArchive.query_region", return_value=nasa):
        items = CatalogService(tmp_path)._query_exoplanets(SkyCoord(37.155, -7.06, unit="deg"), .3*u.deg)
    assert items[0].metadata["transit_depth_ppm"] == 15000
    result = field_transits(FieldCatalog(37.155, -7.06, .2, exoplanets=items), tmp_path)
    assert len(result) == 1
    assert result[0].metadata["transit_parameters"]["name"] == planet["name"]
    assert limb_coefficients("R", 5500, 4.5) != limb_coefficients("Sloan r", 5500, 4.5)
    assert limb_coefficients("CV", 5500, 4.5) == limb_coefficients("Kepler", 5500, 4.5)


def test_nasa_ephemeris_keeps_period_and_epoch_from_same_publication(tmp_path):
    from astropy.table import QTable
    field = QTable({"pl_name":["test b"], "hostname":["test"], "ra":[2]*u.deg, "dec":[1]*u.deg,
                    "tran_flag":[1], "pl_trandur":[2.], "pl_ratror":[.1], "pl_ratdor":[8.],
                    "pl_orbincl":[88.], "pl_orbeccen":[0.], "st_teff":[5500.], "st_logg":[4.5]})
    epochs = QTable({"pl_name":["test b"]*3, "pl_tsystemref":["BJD-TDB","BJD_TDB","HJD"],
                     "pl_tranmid":[2458000.,2459000.,2460000.], "pl_orbper":[2.1,2.2,2.3],
                     "pl_refname":["first","second","other clock"]})
    with patch("photometry_app.core.catalogs.NasaExoplanetArchive.query_region", side_effect=[field,epochs]):
        planet, = CatalogService(tmp_path)._query_exoplanets(SkyCoord(2,1,unit="deg"), .1*u.deg)
    params = planet.metadata["transit_parameters"]
    assert (params["t0_bjd_tdb"], params["period_days"], params["ephem_parameters_ref"]) == (2459000., 2.2, "second")
    assert params["t0_unc"] is None


def test_fit_requires_a_measured_dip_and_coverage(planet):
    t = np.linspace(-.11, .11, 145)
    times = t + planet["t0_bjd_tdb"]
    seconds = np.resize([50., 105.], t.size)
    air = 1.3 + 6*t*t + .8*t
    limb = limb_coefficients("R", planet["teff"], planet["logg"])
    flux = _model(planet, t, seconds, limb)(.002, .115) * (1 + .08*(air-air.mean()))
    sigma = np.full_like(t, .0015)
    y = flux + np.random.default_rng(43).normal(0, sigma)
    result = fit_transit(times, y, sigma, seconds, air, planet, limb)
    assert result["fitted"], result["message"]
    assert abs(result["oc_min"] - .002*1440) < 3 * max(result["mid_errors_days"]) * 1440
    assert abs(result["radius"] - .115) < .002
    assert result["mid_errors_days"][0] > 0 and result["radius_errors"][1] > 0
    assert result["baseline"] == "airmass"
    for select, values in [(t < .01, y), (t == t, np.ones(len(t)))]:
        result = fit_transit(times[select], values[select], sigma[select], seconds[select], air[select], planet, limb)
        assert not result["fitted"]
        assert "mid_bjd" not in result


def test_fit_interval_coverage(planet):
    t = np.linspace(-.1, .1, 110)
    seconds = np.full(len(t), 105.)
    air = 1.35 + t
    limb = limb_coefficients("R", planet["teff"], planet["logg"])
    flux = _model(planet, t, seconds, limb)(.002, .115) * (1 + .07*(air-air.mean()))
    sigma = np.full_like(t, .0018)
    rng = np.random.default_rng(701)
    covered = np.zeros(2)
    for _ in range(48):
        result = fit_transit(t + planet["t0_bjd_tdb"], flux + rng.normal(0,sigma), sigma, seconds, air, planet, limb)
        assert result["fitted"]
        for i, (offset, bounds) in enumerate([(result["oc_min"]/1440-.002, result["mid_errors_days"]),
                                              (result["radius"]-.115, result["radius_errors"])]):
            covered[i] += -bounds[1] <= offset <= bounds[0]
    assert np.all((covered >= 22) & (covered <= 42)), covered


def test_missing_site_and_explicit_fits_clock(tmp_path):
    from types import SimpleNamespace
    header = fits.Header({"DATE-AVG":"2013-03-08T23:00:00", "TIMESYS":"UTC", "EXPTIME":90.})
    filename = tmp_path / "clock.fits"
    fits.writeto(filename, np.ones((5,5)), header)
    settings = replace(AppSettings.from_root(tmp_path), observation_timezone="America/New_York",
                       observing_site_longitude_deg=None, observing_site_latitude_deg=None)
    instant, _, site, air, key, source, _ = _frame(SimpleNamespace(file_path=filename,duration_seconds=90.), settings)
    assert instant.isot == "2013-03-08T23:00:00.000"
    assert key == "DATE-AVG" and "Earth center" in source and np.isnan(air)
    assert site.x.to_value(u.m) == 0


@pytest.mark.parametrize("limits,contacts", [
    ((-1.5, 1.5), ["start", "midpoint", "end"]),
    ((-1.5, -.6), ["start"]),
    ((1.2, 1.8), []),
])
def test_transit_plot_marks_only_observed_window(planet, limits, contacts):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    half_window = planet["duration_hours"] / (48 * planet["period_days"])
    phase = np.linspace(*limits, 30) * half_window
    flux = 1 - .02*np.exp(-(phase/half_window)**2)
    fit = dict(phase=phase, grid_phase=phase, normalized=flux, expected=flux, expected_line=flux,
               uncertainty=np.full_like(phase, .002), fitted=False, predicted_bjd=planet["t0_bjd_tdb"],
               message="Partial coverage.")
    record = dict(fit=fit, planet=planet, start_utc="2026-11-23T01:38:00", filter="R",
                  exposures=[60]*len(phase), span_hours=2)
    fig = transit_figure(record, "dark", None, x_axis="phase")
    FigureCanvasAgg(fig).draw()
    main, residual = fig.axes
    assert [label.get_text().splitlines()[0] for label in main.texts] == [
        f"Predicted {contact}" for contact in contacts]
    assert all(label.get_text().endswith(" UTC") for label in main.texts)
    assert bool(main.patches) == bool(contacts)
    assert np.allclose(main.get_xlim(), [phase[0]-.05*np.ptp(phase), phase[-1]+.05*np.ptp(phase)])
    assert main.yaxis.label.get_position()[0] == pytest.approx(residual.yaxis.label.get_position()[0])


def test_utc_axis_uses_exposure_times_across_midnight(planet):
    from matplotlib import dates as mdates
    phase = [-.05, -.01, .01, .05]
    clocks = ["2026-12-01T23:00:00", "2026-12-01T23:48:00",
              "2026-12-02T00:12:00", "2026-12-02T01:00:00"]
    dates = mdates.date2num(np.array(clocks, dtype="datetime64[s]"))
    fit = dict(phase=phase, grid_phase=[-.05, 0, .05], normalized=[1, .98, .98, 1],
               expected=[1, .98, .98, 1], expected_line=[1, .98, 1], uncertainty=[.002]*4,
               fitted=False, message="Partial coverage.")
    record = dict(planet=planet, fit=fit, midpoints_utc=clocks, start_utc=clocks[0], filter="R",
                  exposures=[60]*4, span_hours=2)
    utc = transit_figure(record, "dark", None)
    phase_fig = transit_figure(record, "dark", None, x_axis="phase")
    main, residual = utc.axes
    for ax, phase_ax in zip(utc.axes, phase_fig.axes):
        np.testing.assert_equal(ax.containers[0].lines[0].get_xdata(), dates)
        np.testing.assert_equal(ax.containers[0].lines[0].get_ydata(), phase_ax.containers[0].lines[0].get_ydata())
    assert residual.get_xlabel() == "Exposure midpoint (UTC)"
    assert "Predicted midpoint\n00:00 UTC" in [text.get_text() for text in main.texts]
    assert main.get_lines()[1].get_xdata()[1] == pytest.approx(np.mean(dates[1:3]), abs=1e-9, rel=0)
    assert any("02 Dec 2026" in text.get_text() for text in utc.texts)


def test_folder_to_report(tmp_path, planet):
    # The real folder, WCS, catalog association, aperture measurements, ensemble,
    # fitting and export all run. Only the external field-star service is replaced.
    source = tmp_path / "arbitrary-field"
    source.mkdir()
    target = SkyCoord(planet["ra_j2000"], planet["dec_j2000"], unit=(u.hourangle, u.deg))
    loc = EarthLocation.from_geodetic(-110., 32., 2200.)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN","DEC--TAN"]
    wcs.wcs.crval = [target.ra.deg, target.dec.deg]
    wcs.wcs.crpix = [66,66]
    wcs.wcs.cdelt = [-.0005,.0005]
    refs = []
    coords = [(30,30),(96,96),(30,96),(96,30)]
    for i, pos in enumerate(coords):
        sky = wcs.pixel_to_world(*pos)
        refs.append(CatalogStar("gaia-dr3", f"ref{i}", f"ref{i}", sky.ra.deg, sky.dec.deg, 10.4+i*.1, False))
    catalog = FieldCatalog(target.ra.deg,target.dec.deg,.07,gaia_stars=refs)
    offset = np.linspace(-.093,.093,61)
    seconds = np.full(len(offset),90.)
    times = Time(planet["t0_bjd_tdb"] + offset, format="jd", scale="tdb", location=loc)
    limb = limb_coefficients("R", planet["teff"], planet["logg"])
    flux = _model(planet, offset, seconds, limb)(.001,.12)
    yy, xx = np.indices((132,132))
    def star(x,y):
        return np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.45**2))
    base = 200 + sum((9000 + i*500)*star(*pos) for i,pos in enumerate(coords))
    rng = np.random.default_rng(7)
    with iers.conf.set_temp("auto_download", False):
        utc = (times - times.light_travel_time(target)).utc
        for i, instant in enumerate(utc):
            header = wcs.to_header()
            header.update({"IMAGETYP":"Light","FILTER":"R","EXPTIME":90.,"SITELONG":-110.,
                           "SITELAT":32.,"SITEELEV":2200.,"AIRMASS":1.3,"OBJECT":"unnamed",
                           "DATE-OBS":(instant-45*u.s).isot+'Z'})
            if i % 2 == 0:
                header["DATE-AVG"] = instant.isot+'Z'
            im = base + 12000*flux[i]*star(65,65) + rng.normal(0,4,base.shape)
            fits.writeto(source/f"frame-{i:03}.fits", im.astype("float32"), header)
        settings = replace(AppSettings.from_root(source), cache_dir=tmp_path/"cache", observation_timezone="UTC",
                           wcs_sanity_check_enabled=False, theme="custom",
                           manual_photometry_configs={}, selected_catalog_source_ids={},
                           custom_theme_colors={"plot_bg":"#123456","plot_fit":"#fcb244"})
        pipeline = PhotometryPipeline()
        with patch.object(CatalogService, "query_field_catalog", return_value=catalog):
            report = pipeline.process_object(source, source.name, settings_override=settings)
    assert len(report.transit_reports) == 1, report.notes
    result = report.transit_reports[0]
    assert "star dimmed" in result["message"], result
    path = Path(result["image"])
    record = json.loads(path.with_name("Fit.json").read_text())
    assert abs(record["fit"]["oc_min"]-1.44) < .3
    assert abs(record["fit"]["radius"]-.12) < .002
    assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    from PIL import Image
    assert Image.open(path).getpixel((0,0))[:3] == (18,52,86)
    with path.with_name("Measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(offset)
    assert abs(float(rows[0]["bjd_tdb"])-times[0].jd)*86400 < 1
    assert abs(float(rows[1]["bjd_tdb"])-times[1].jd)*86400 < 1
    assert all(r["comparison_stars"] and planet["name"] not in r["comparison_stars"] for r in rows)
    assert record["midpoints_utc"] == [r["midpoint_utc"] for r in rows]
    assert path.with_name("Transit-phase.png").is_file()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QTextBrowser
    from photometry_app.ui.transit_dialog import TransitPlotPanel, transit_source_roles
    app = QApplication.instance() or QApplication([])
    viewer = TransitPlotPanel()
    viewer.resize(900, 700)
    viewer.show()
    def display(band, source_keys=None):
        viewer.display(report, report.measurements, settings, tmp_path, band, source_keys)
        app.processEvents()
    try:
        # Display and axis switching must work without either exported picture.
        path.rename(path.with_suffix(".unused"))
        path.with_name("Transit-phase.png").rename(path.with_name("unused-phase.png"))
        display("R")
        assert viewer.worker is None
        assert viewer.canvas.isVisible(), viewer.status.text()
        main, residual = viewer.canvas.figure.axes
        np.testing.assert_allclose(main.containers[0].lines[0].get_ydata(orig=False), record["fit"]["normalized"])
        np.testing.assert_allclose(residual.containers[0].lines[0].get_ydata(orig=False), record["fit"]["residuals"])
        assert viewer.navigation.isVisible()
        viewer.navigation.push_current()
        original_limits = main.get_xlim()
        main.set_xlim(main.get_xlim()[0], np.mean(main.get_xlim()))
        viewer.navigation.push_current()
        display("R")
        assert residual.get_xlim() == main.get_xlim() != original_limits
        viewer.navigation.home()
        assert main.get_xlim() == original_limits
        assert "star dimmed" in viewer.status.text()
        assert viewer.status.isHidden()
        assert viewer.details_button.isVisible()
        assert viewer.axis_control.isVisible() and viewer.axis_selector.currentData() == "utc"
        utc_x = main.containers[0].lines[0].get_xdata()
        viewer.axis_selector.setCurrentIndex(1)
        np.testing.assert_allclose(viewer.canvas.figure.axes[0].containers[0].lines[0].get_xdata(), record["fit"]["phase"])
        assert viewer.worker is None
        viewer.axis_selector.setCurrentIndex(0)
        np.testing.assert_allclose(viewer.canvas.figure.axes[0].containers[0].lines[0].get_xdata(), utc_x)
        detail_text = []
        def read_details():
            dialog = app.activeModalWidget()
            detail_text.append(dialog.findChild(QTextBrowser).toPlainText())
            dialog.accept()
        QTimer.singleShot(0, read_details)
        viewer.details_button.click()
        assert all(label in detail_text[0] for label in ("Measured midpoint", "Predicted radius ratio", "Exposures"))
        host_key = result["host_key"]
        display("R", {host_key})
        assert viewer.canvas.isVisible()
        display("R", {"other:" + host_key.partition(":")[2]})
        assert not viewer.canvas.figure.axes and viewer.axis_control.isHidden() and viewer.open_folder.isHidden()
        assert "selected target" in viewer.status.text()
        # Saved reports before the source keys were added resolve through the field catalog.
        report.transit_reports = [{k:v for k,v in result.items() if k not in {"planet_key", "host_key", "fit_path"}}]
        roles = transit_source_roles(report)
        assert host_key in roles
        assert roles[result["planet_key"]] == "Exoplanet"
        assert "other:" + host_key.partition(":")[2] not in roles
        display("R", {host_key})
        assert viewer.canvas.isVisible()
        display("R", {"other:unrelated"})
        assert not viewer.canvas.figure.axes
        report.transit_reports = [result]
        display("B")
        assert not viewer.canvas.figure.axes
        assert viewer.axis_control.isHidden()
        assert viewer.details_button.isHidden() and viewer.status.isVisible()
        assert "No transit report" in viewer.status.text()
        display("")
        assert viewer.canvas.isVisible()
        host = next(p for p in report.field_catalog.exoplanets if p.metadata.get("measured_source_id"))
        row = next(r for r in report.measurements if r.source_id == host.metadata["measured_source_id"])
        row.excluded_from_analysis = True
        display("R")
        if viewer.worker is not None:
            assert viewer.worker.wait(30000)
            app.processEvents()
        assert viewer.worker is None and viewer.canvas.isVisible()
        assert report.transit_reports[0]["input_signature"] != result["input_signature"]
        with Path(report.transit_reports[0]["image"]).with_name("Measurements.csv").open() as f:
            exported = list(csv.DictReader(f))
            assert sum(not r["excluded_reason"] for r in exported) == len(offset) - 1
            assert [r["file"] for r in exported if r["excluded_reason"]] == [str(row.file_path)]
        viewer.clear()
        assert not viewer.canvas.figure.axes and not viewer.status.text()
    finally:
        viewer.shutdown()
        viewer.close()
